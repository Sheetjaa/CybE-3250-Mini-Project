"""Drive using the trained image + world EfficientNet-B0 checkpoint."""
from dataclasses import replace
from pathlib import Path
import sys

from recorder import frame_image, world_with_pixel_boxes
from simulation import Action

PROJECT = Path(__file__).resolve().parents[1]


def latest_checkpoint():
    candidates = sorted((PROJECT / 'runs' / 'efficientnet_b0').glob('*/final.pt'))
    if not candidates:
        raise FileNotFoundError('No trained EfficientNet checkpoint in runs/efficientnet_b0/*/final.pt; '
                                'pass --checkpoint PATH or train CNN Models/efficientnet_b0.py first')
    return candidates[-1]


def decode_actions(probabilities, label_names, threshold):
    """Resolve conflicting model controls before applying them in the game."""
    pressed = {name for name, probability in zip(label_names, probabilities)
               if probability >= (threshold[name] if isinstance(threshold, dict) else threshold)}
    braking = 'brake' in pressed
    return Action(accelerate='accelerate' in pressed and not braking, brake_reverse=braking,
                  steering=int('right' in pressed) - int('left' in pressed))


class EfficientNetBot:
    requires_render = True
    speed_limit_scale = 0.75
    steering_scale = 0.70

    def __init__(self, checkpoint=None, device='auto', threshold=None, threads=4):
        import torch

        # Reuse training architecture, normalization and metadata encoding exactly.
        models_path = str(PROJECT / 'CNN Models')
        if models_path not in sys.path:
            sys.path.insert(0, models_path)
        from efficientnet_b0 import build_model, get_transform
        from world_metadata import WorldSchema

        self.checkpoint = Path(checkpoint) if checkpoint else latest_checkpoint()
        saved = torch.load(self.checkpoint, map_location='cpu', weights_only=True)
        if saved.get('model_name') != 'efficientnet_b0' or saved.get('target_type') != 'multilabel':
            raise ValueError('Expected a trained multimodal EfficientNet-B0 checkpoint from cnn_training.py')
        self.label_names = saved['label_names']
        if len(self.label_names) != 4 or set(self.label_names) != {'left', 'right', 'accelerate', 'brake'}:
            raise ValueError('Checkpoint must predict left, right, accelerate and brake independently')
        self.threshold = (saved.get('prediction_thresholds', saved.get('prediction_threshold', 0.5))
                          if threshold is None else threshold)
        thresholds = ([self.threshold[name] for name in self.label_names]
                      if isinstance(self.threshold, dict) else [self.threshold])
        if not all(0 < value < 1 for value in thresholds):
            raise ValueError('Prediction threshold must be between 0 and 1')
        if threshold is None:
            self.threshold = (dict(self.threshold) if isinstance(self.threshold, dict)
                              else dict.fromkeys(self.label_names, self.threshold))
            for name in ('left', 'right'):
                baseline = self.threshold[name]
                self.threshold[name] = max(baseline, min(0.95, round(baseline + 0.15, 4)))
            self.threshold['brake'] = 0.90
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else torch.device(device)
        torch.set_num_threads(threads)
        self.schema = WorldSchema.from_dict(saved['metadata_schema'])
        self.uses_pixel_boxes = any(path == '/bbox_pixels' or path.startswith('/bbox_pixels/')
                                    for path in self.schema.fields['objects'])
        self.model = build_model(pretrained=False, metadata_schema=self.schema)
        self.model.load_state_dict(saved['model_state'], strict=True)
        self.model.to(self.device).eval()
        self.transform = get_transform()
        self.probabilities = {}
        print(f'EfficientNet: {self.checkpoint}; device: {self.device}; threshold: {self.threshold}', flush=True)

    def act_frame(self, observation, surface):
        """Use the current scene before HUD overlays, paired with its world state."""
        if surface is None:
            raise ValueError('EfficientNetBot requires a rendered scene')
        return self.act_image(observation, frame_image(surface))

    def act_image(self, observation, image):
        """Run inference on an owned snapshot without accessing Pygame surfaces."""
        if self.uses_pixel_boxes:
            observation = dict(observation, world=world_with_pixel_boxes(observation['world'], image.size))
        action = self.predict_image(observation, image)
        return replace(action, steering=action.steering * self.steering_scale,
                       speed_limit_scale=self.speed_limit_scale)

    def predict_image(self, observation, image):
        """Shared runtime path for game frames and recorded-frame evaluation."""
        import torch
        from multimodal import collate_world_batch, move_metadata
        from world_metadata import observation_metadata

        metadata = self.schema.encode(observation_metadata(observation))
        images, metadata, _ = collate_world_batch([(self.transform(image.convert('RGB')), metadata, [0] * 4)])
        with torch.inference_mode():
            logits = self.model(images.to(self.device), move_metadata(metadata, self.device))
            probabilities = logits.sigmoid()[0].cpu().tolist()
        self.probabilities = dict(zip(self.label_names, probabilities))
        return decode_actions(probabilities, self.label_names, self.threshold)
