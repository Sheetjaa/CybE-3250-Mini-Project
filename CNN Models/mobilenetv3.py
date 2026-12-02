"""Basic MobileNetV3-Large setup for six-class image + world metadata classification.

Run: python mobilenetv3.py
Run with pretrained weights: python mobilenetv3.py --pretrained
"""

import argparse

import torch
from torch import nn

from multimodal import ImageWorldClassifier, collate_world_batch, demo_metadata, move_metadata
from torchvision import transforms
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights


NUM_CLASSES = 6
IMAGE_SIZE = 224
LEARNING_RATE = 1e-4


def build_model(num_classes=NUM_CLASSES, pretrained=True, *, metadata_schema=None):
    """Combine this CNN's image features with the shared full-world encoder."""
    if metadata_schema is None:
        raise ValueError("Load metadata_schema.json and pass metadata_schema=schema")
    weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_large(weights=weights)
    in_features = model.classifier[0].in_features
    model.classifier = nn.Identity()
    return ImageWorldClassifier(model, in_features, metadata_schema, num_classes)


def get_transform():
    """Shared preprocessing for a fair comparison across all four models."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),  # Convert an RGB PIL image to a float CHW tensor.
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained", action="store_true",
                        help="Download/use pretrained ImageNet weights.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    schema, observation = demo_metadata()
    model = build_model(pretrained=args.pretrained, metadata_schema=schema).to(device)

    # Typical setup for training (no training loop included).
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Test with two dummy RGB images and synthetic world metadata.
    model.eval()
    images = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    _, metadata, labels = collate_world_batch([
        (images[0].cpu(), schema.encode(observation), 0),
        (images[1].cpu(), schema.encode(observation), 1),
    ])
    metadata = move_metadata(metadata, device)
    labels = labels.to(device)

    with torch.inference_mode():
        logits = model(images, metadata)
        loss = criterion(logits, labels)
        predictions = logits.argmax(dim=1)

    assert logits.shape == (2, NUM_CLASSES)
    print("Model: MobileNetV3-Large")
    print("Device:", device)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    print("Output shape:", logits.shape)
    print("Example loss:", loss.item())
    print("Predicted class indices:", predictions.tolist())

    # Before actual training, call model.train() and use your DataLoader.
    # CrossEntropyLoss expects raw logits and integer class indices.
    # Keep the class-to-index mapping consistent across all models.


if __name__ == "__main__":
    main()
