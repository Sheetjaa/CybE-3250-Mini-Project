"""Tests for complete world encoding, ragged batches, and all four CNNs."""

import copy
import importlib
import unittest

import torch

from multimodal import WorldEncoder, collate_world_batch
from world_metadata import WorldSchema, observation_metadata


def observation():
    return dict(car=dict(x=1.0, vx=0.0, model="FERRARI"),
                camera=dict(zoom=1.0), scene=dict(labels=dict(obstacle_left=False)),
                settings=dict(traffic=True), collisions=0,
                world=dict(bounds=dict(x_min=-100, x_max=100),
                           park=dict(path_width=12), roads=dict(width=88),
                           objects=[dict(id="traffic_0", type="traffic", x=10.0, active=True,
                                         bbox_pixels=None, lanes=["left"]),
                                    dict(id="tree_0", type="tree", x=9999.0, active=False,
                                         bbox_pixels=dict(x_min=0.0), lanes=[])],
                           city=dict(version=1, x_streets=[-100, 0, 100],
                                     roads=[dict(x=1, start=[0, 0], end=[0, 1])],
                                     blocks=[dict(district="park", width=40)],
                                     districts=[dict(name="residential")])))


class MetadataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Avoid large thread-pool overhead on these small CPU smoke batches.
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_full_world_roundtrip_and_no_action_leakage(self):
        row = observation()
        row.update(actions=dict(steering=1), keys_held=["d"], controller="bot",
                   image="frame.png", epoch_ms=100, record_frame=1)
        metadata = observation_metadata(row)
        self.assertEqual(metadata["world"], row["world"])
        self.assertFalse(set(metadata) & {"actions", "keys_held", "controller", "image", "epoch_ms"})
        schema = WorldSchema.fit([metadata])
        encoded = schema.encode(metadata)
        self.assertEqual(encoded, WorldSchema.from_dict(schema.to_dict()).encode(metadata))
        for section, count in [("context", 1), ("objects", 2), ("roads", 1), ("blocks", 1), ("districts", 1)]:
            self.assertEqual(len(encoded[section]["numeric"]), count)
        changed = copy.deepcopy(metadata)
        changed["world"]["objects"][1]["x"] = -9999
        self.assertNotEqual(schema.encode(changed)["objects"], encoded["objects"])
        changed = copy.deepcopy(metadata)
        changed["world"]["city"]["roads"][0]["x"] = 9999
        self.assertNotEqual(schema.encode(changed)["roads"], encoded["roads"])
        # Changing targets never changes model input.
        row["actions"] = dict(steering=-1)
        row["keys_held"] = ["a"]
        self.assertEqual(schema.encode(observation_metadata(row)), encoded)

    def test_missing_unknown_and_new_fields(self):
        metadata = observation()
        schema = WorldSchema.fit([metadata])
        changed = copy.deepcopy(metadata)
        changed["car"]["model"] = "UNSEEN_VALIDATION_CAR"
        before = schema.to_dict()
        encoded = schema.encode(changed)
        self.assertEqual(schema.to_dict(), before)  # No fitting on validation data.
        _, paths, vocabularies, _ = schema.layout("context")
        column = paths.index("/car/model")
        self.assertEqual(encoded["context"]["categorical"][0][column],
                         vocabularies["/car/model"][0] + 1)
        changed["car"].pop("vx")
        numeric_paths, _, _, _ = schema.layout("context")
        column = numeric_paths.index("/car/vx") * 2
        self.assertEqual(schema.encode(changed)["context"]["numeric"][0][column:column+2], [0, 0])
        self.assertEqual(schema.encode(metadata)["context"]["numeric"][0][column:column+2], [0, 1])
        changed["world"]["new_sensor"] = 1
        with self.assertRaisesRegex(ValueError, "New metadata fields"):
            schema.encode(changed)

    def test_all_entities_padding_order_and_empty_collections(self):
        torch.manual_seed(12)
        metadata = observation()
        schema = WorldSchema.fit([metadata])
        large = copy.deepcopy(metadata)
        large["world"]["objects"] *= 600  # No nearest-N or fixed object limit.
        empty = copy.deepcopy(metadata)
        empty["world"]["objects"] = []
        for name in ("roads", "blocks", "districts"):
            empty["world"]["city"][name] = []
        image = torch.zeros(3, 16, 16)
        def batch(items):
            return collate_world_batch([(image, schema.encode(item), 0) for item in items])[1]
        encoder = WorldEncoder(schema).eval()
        with torch.no_grad():
            single = encoder(batch([metadata]))
            together = batch([metadata, large, empty])
            self.assertEqual(together["objects"]["mask"].sum(dim=1).tolist(), [2, 1200, 0])
            outputs = encoder(together)
            self.assertTrue(torch.isfinite(outputs).all())
            torch.testing.assert_close(single[0], outputs[0])
            reverse = copy.deepcopy(metadata)
            reverse["world"]["objects"].reverse()
            torch.testing.assert_close(single, encoder(batch([reverse])))
            # Padding must never contribute, even if padded feature values change.
            together["objects"]["numeric"][0, 2:] = 1000
            torch.testing.assert_close(outputs, encoder(together))

    def test_all_four_models_forward_backward_and_metadata_influence(self):
        torch.manual_seed(42)
        metadata = observation()
        schema = WorldSchema.fit([metadata])
        changed = copy.deepcopy(metadata)
        changed["car"]["vx"] = 1000
        images, world, labels = collate_world_batch([
            (torch.randn(3, 224, 224), schema.encode(metadata), 0),
            (torch.randn(3, 224, 224), schema.encode(changed), 4),
        ])
        for name in ("resnet18", "efficientnet_b0", "mobilenetv3", "convnext_tiny"):
            with self.subTest(model=name):
                module = importlib.import_module(name)
                model = module.build_model(pretrained=False, metadata_schema=schema).eval()
                logits = model(images, world)
                self.assertEqual(tuple(logits.shape), (2, 6))
                self.assertTrue(torch.isfinite(logits).all())
                loss = torch.nn.functional.cross_entropy(logits, labels)
                loss.backward()
                for branch in (model.image_encoder, model.world_encoder, model.classifier):
                    gradients = [parameter.grad for parameter in branch.parameters() if parameter.grad is not None]
                    self.assertTrue(gradients)
                    self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
                    self.assertGreater(sum(gradient.abs().sum().item() for gradient in gradients), 0)
                with torch.no_grad():
                    baseline = {section: {key: value[:1] for key, value in tensors.items()}
                                for section, tensors in world.items()}
                    modified = {section: {key: value[1:2] for key, value in tensors.items()}
                                for section, tensors in world.items()}
                    self.assertFalse(torch.equal(model(images[:1], baseline), model(images[:1], modified)))
                del model


if __name__ == "__main__":
    unittest.main()
