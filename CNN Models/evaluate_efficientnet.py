"""Evaluate recorded validation frames through the game's actual inference path."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import torch
from PIL import Image

from cnn_training import action_metrics
from driving_calibration import prediction_counts
from process_recordings import LABEL_NAMES, load_manifest
from training_setup import load_settings, prepared_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Freeway-Drift'))
from efficientnet_bot import EfficientNetBot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, help='default: latest EfficientNet run')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--limit', type=int, default=200, help='evenly spaced validation frames; 0 = all')
    parser.add_argument('--output', type=Path, help='optional JSON report destination')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('limit must be nonnegative')
    root = prepared_dataset(load_settings(), args.data)
    samples = load_manifest(root)['val']
    if not samples:
        parser.error('validation split is empty')
    if args.limit and len(samples) > args.limit:
        indices = torch.linspace(0, len(samples) - 1, args.limit).long().tolist()
        samples = [samples[index] for index in indices]
    bot = EfficientNetBot(args.checkpoint, device='cpu')
    probabilities, targets = [], []
    for index, sample in enumerate(samples, 1):
        with gzip.open(root / sample['metadata'], 'rt') as stream:
            observation = json.load(stream)
        with Image.open(root / sample['image']) as image:
            bot.predict_image(observation, image)
        probabilities.append([bot.probabilities[name] for name in LABEL_NAMES])
        targets.append(sample['labels'])
        if index % 50 == 0:
            print(f'Runtime evaluation: {index}/{len(samples)}', flush=True)
    thresholds = [bot.threshold[name] if isinstance(bot.threshold, dict) else bot.threshold for name in LABEL_NAMES]
    matrix, matches = prediction_counts(torch.tensor(probabilities), torch.tensor(targets), thresholds)
    report = dict(checkpoint=str(bot.checkpoint), thresholds=dict(zip(LABEL_NAMES, thresholds)),
                  note='Recorded validation frames; not a closed-loop driving test or independent test split',
                  metrics=action_metrics(matrix, matches, len(samples)))
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
