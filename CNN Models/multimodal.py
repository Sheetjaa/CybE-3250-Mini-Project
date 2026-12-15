"""Shared image + full-world metadata networks and batch collation."""

import torch
from torch import nn

from world_metadata import SECTIONS, WorldSchema


def collate_world_batch(samples):
    """Pad to this batch's entity counts, with masks; never truncate entities."""
    images, observations, labels = zip(*samples)
    metadata = {}
    for section in SECTIONS:
        rows = [observation[section] for observation in observations]
        counts = [len(row["numeric"]) for row in rows]
        length = max(1, max(counts))
        numeric = torch.zeros(len(rows), length, rows[0]["numeric_width"])
        categorical = torch.zeros(len(rows), length, rows[0]["categorical_width"], dtype=torch.long)
        mask = torch.zeros(len(rows), length, dtype=torch.bool)
        for index, (row, count) in enumerate(zip(rows, counts)):
            if count:
                numeric[index, :count] = torch.tensor(row["numeric"], dtype=torch.float32)
                categorical[index, :count] = torch.tensor(row["categorical"], dtype=torch.long)
                mask[index, :count] = True
        metadata[section] = dict(numeric=numeric, categorical=categorical, mask=mask)
    targets = torch.tensor(labels, dtype=torch.float32)
    if targets.ndim != 2 or targets.shape[1] != 4:
        raise ValueError("Expected four independent action targets per frame")
    return torch.stack(images), metadata, targets


def move_metadata(metadata, device):
    return {section: {name: value.to(device) for name, value in tensors.items()}
            for section, tensors in metadata.items()}


class SectionEncoder(nn.Module):
    def __init__(self, schema, section, hidden_size=64, embedding_size=8):
        super().__init__()
        numeric, categories, _, vocabulary_size = schema.layout(section)
        self.numeric_width = 2 * len(numeric)
        self.category_width = len(categories)
        self.embedding = nn.Embedding(vocabulary_size, embedding_size) if categories else None
        width = self.numeric_width + self.category_width * embedding_size
        self.network = nn.Sequential(nn.Linear(max(1, width), hidden_size), nn.ReLU(),
                                     nn.Linear(hidden_size, hidden_size), nn.ReLU())

    def forward(self, section):
        numeric, categorical, mask = (section[key] for key in ("numeric", "categorical", "mask"))
        if numeric.shape[-1] != self.numeric_width or categorical.shape[-1] != self.category_width:
            raise ValueError("Metadata dimensions do not match the model's schema")
        parts = [numeric]
        if self.embedding is not None:
            parts.append(self.embedding(categorical).flatten(start_dim=2))
        features = torch.cat(parts, dim=-1)
        if features.shape[-1] == 0:
            features = numeric.new_zeros(*numeric.shape[:2], 1)
        encoded = self.network(features)
        counts = mask.sum(dim=1, keepdim=True)
        mean = (encoded * mask.unsqueeze(-1)).sum(dim=1) / counts.clamp_min(1)
        maximum = encoded.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(dim=1)
        maximum = torch.where(counts > 0, maximum, torch.zeros_like(maximum))
        return torch.cat([mean, maximum, counts.to(encoded.dtype).log1p()], dim=1)


class WorldEncoder(nn.Module):
    def __init__(self, schema, output_size=128):
        super().__init__()
        self.sections = nn.ModuleDict({section: SectionEncoder(schema, section) for section in SECTIONS})
        self.projection = nn.Sequential(nn.Linear(len(SECTIONS) * 129, output_size), nn.ReLU())

    def forward(self, metadata):
        return self.projection(torch.cat([self.sections[name](metadata[name]) for name in SECTIONS], dim=1))


class ImageWorldClassifier(nn.Module):
    def __init__(self, image_encoder, image_features, metadata_schema, num_classes=4):
        super().__init__()
        if isinstance(metadata_schema, dict):
            metadata_schema = WorldSchema.from_dict(metadata_schema)
        if not isinstance(metadata_schema, WorldSchema):
            raise ValueError("Pass metadata_schema=WorldSchema.load('.../metadata_schema.json')")
        # Persist this alongside state_dict in training checkpoints and reuse it
        # for inference. Matching dimensions alone do not guarantee matching fields.
        self.metadata_schema = metadata_schema.to_dict()
        self.image_encoder = image_encoder
        self.world_encoder = WorldEncoder(metadata_schema)
        self.classifier = nn.Sequential(nn.Linear(image_features + 128, 256), nn.ReLU(),
                                        nn.Dropout(0.2), nn.Linear(256, num_classes))

    def forward(self, images, metadata):
        image_features = self.image_encoder(images)
        world_features = self.world_encoder(metadata)
        return self.classifier(torch.cat([image_features, world_features], dim=1))


def demo_metadata():
    """Small synthetic world used only by the four command-line smoke examples."""
    observation = dict(car=dict(vx=10.0, vy=0.0), world=dict(
        bounds=dict(x_min=-100, x_max=100),
        objects=[dict(type="traffic", x=20.0, y=5.0, active=True)],
        city=dict(roads=[], blocks=[], districts=[])))
    return WorldSchema.fit([observation]), observation
