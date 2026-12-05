"""Compatibility entry point for EfficientNet-B0 training."""

from cnn_training import main as train_main, run_epoch


def main():
    train_main("efficientnet_b0")


if __name__ == "__main__":
    main()
