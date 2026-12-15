"""Train-only class balancing and held-out per-action threshold selection."""
import torch


def positive_weights(labels, maximum=20.0):
    labels = torch.as_tensor(labels, dtype=torch.float32)
    positives = labels.sum(dim=0)
    if (positives == 0).any() or (positives == len(labels)).any():
        raise ValueError('Training data must contain pressed and released examples for every action')
    return ((len(labels) - positives) / positives).clamp(min=1.0, max=maximum)


def calibrate_thresholds(probabilities, targets):
    """Maximize each action's F1 on validation; prefer 0.5 on ties.

    Unsupported validation actions retain 0.5. These are tuning metrics, not an
    independent test estimate of driving quality.
    """
    thresholds = []
    grid = sorted([round(i / 100, 2) for i in range(5, 96)], key=lambda x: (abs(x - .5), x))
    for index in range(targets.shape[1]):
        truth = targets[:, index].bool()
        best_threshold, best_f1 = .5, -1.0
        if truth.any() and (~truth).any():
            for threshold in grid:
                predicted = probabilities[:, index] >= threshold
                tp = (predicted & truth).sum().item()
                fp = (predicted & ~truth).sum().item()
                fn = (~predicted & truth).sum().item()
                score = 2 * tp / max(1, 2 * tp + fp + fn)
                if score > best_f1:
                    best_threshold, best_f1 = threshold, score
        thresholds.append(best_threshold)
    return thresholds


def prediction_counts(probabilities, targets, thresholds):
    predicted = probabilities >= torch.tensor(thresholds)
    truth = targets.bool()
    offsets = 4 * torch.arange(truth.shape[1])
    indices = 2 * truth.long() + predicted.long() + offsets
    confusion = torch.bincount(indices.flatten(), minlength=truth.shape[1] * 4).reshape(-1, 2, 2)
    return confusion, int((predicted == truth).all(dim=1).sum())
