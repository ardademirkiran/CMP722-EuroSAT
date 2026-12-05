import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from tqdm import tqdm
from dataset_loader import get_dataloaders
from model import EuroSATClassifier

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ROOT = Path('experiment_results')


def run_epoch(model, loader, criterion, optimizer=None):
    model.train(optimizer is not None)
    total = count = 0
    actual, predicted = [], []
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in tqdm(loader, leave=False):
            x, y = x.to(DEVICE), y.to(DEVICE)
            if optimizer is not None:
                optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total += loss.item() * len(y)
            count += len(y)
            actual.extend(y.cpu().tolist())
            predicted.extend(logits.argmax(1).cpu().tolist())
    accuracy = 100 * np.mean(np.array(actual) == np.array(predicted))
    return total/count, float(accuracy), actual, predicted


@torch.no_grad()
def experiment(method, percent, ssl_scope):
    folder = ROOT / f'{method}_{percent}_{ssl_scope}'
    checkpoint = folder / 'best.pth'
    train, val, test = get_dataloaders(percent / 100)
    model = EuroSATClassifier(pretrained=False).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    with (folder / 'history.csv').open() as f:
        best = max(float(row['val_accuracy']) for row in csv.DictReader(f))
    seconds_path = folder / 'training_seconds.txt'
    seconds = float(seconds_path.read_text()) if seconds_path.exists() else ''
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
    loss, accuracy, actual, predicted = run_epoch(model, test, criterion)
    names = test.dataset.dataset.classes
    labels = list(range(len(names)))
    macro = f1_score(actual, predicted, labels=labels, average='macro', zero_division=0)
    (folder / 'classification_report.txt').write_text(classification_report(actual, predicted, labels=labels, target_names=names, zero_division=0))
    np.savetxt(folder / 'confusion_matrix.csv', confusion_matrix(actual, predicted, labels=labels), delimiter=',', fmt='%d', header=','.join(names), comments='')
    return [method, percent, len(train.dataset), len(val.dataset), len(test.dataset), ssl_scope, best, accuracy, macro, loss, seconds]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--methods', nargs='+', choices=['scratch', 'imagenet', 'simclr'], default=['scratch', 'imagenet', 'simclr'])
    parser.add_argument('--percentages', nargs='+', type=int, choices=[25, 50, 75, 100], default=[25, 50, 75, 100])
    parser.add_argument('--ssl-scope', choices=['full', 'matched'], default='matched')
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    summary = ROOT / f'summary_{args.ssl_scope}.csv'
    rows = []
    with summary.open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'percentage', 'train_samples', 'val_samples', 'test_samples', 'ssl_scope', 'best_val_accuracy', 'test_accuracy', 'macro_f1', 'test_loss', 'seconds'])
        for method in args.methods:
            for percent in args.percentages:
                row = experiment(method, percent, args.ssl_scope)
                rows.append(row)
                writer.writerow(row)
                f.flush()

    for index, metric in [(7, 'test_accuracy'), (8, 'macro_f1')]:
        fig, ax = plt.subplots()
        for method in args.methods:
            points = sorted((r[1], r[index]) for r in rows if r[0] == method)
            ax.plot([p[0] for p in points], [p[1] for p in points], marker='o', label=method)
        ax.set_xlabel('Training dataset usage (%)')
        ax.set_ylabel(metric.replace('_', ' '))
        ax.set_xticks([25, 50, 75, 100])
        ax.legend()
        fig.tight_layout()
        fig.savefig(ROOT / f'{metric}_{args.ssl_scope}.png', dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    main()
