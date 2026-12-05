"""MobileNetV3-Large setup for independent action prediction from images + world metadata.

Click Run in your editor, or run: python mobilenetv3.py
Defaults: prepared data with the saved 2/3 training / 1/3 validation session split,
5 epochs, pretrained weights, live curves and confusion matrices. No preprocessing.
Shared defaults are in training_config.json. Use --help for overrides.
"""

from torch import nn

from multimodal import ImageWorldClassifier
from torchvision import transforms
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights


NUM_CLASSES = 4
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
    from cnn_training import main as train
    train("mobilenetv3")


if __name__ == "__main__":
    main()
