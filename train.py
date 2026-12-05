import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from dataset_loader import get_dataloaders, get_simclr_dataloader
from model import EuroSATClassifier
from simclr_model import SimCLR
from simclr_loss import nt_xent_loss

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ROOT = Path('experiment_results')


def seed_all():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


def pretrain(path, fraction):
    seed_all()
    loader = get_simclr_dataloader(fraction)
    model = SimCLR().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)
    with (path.parent / 'pretraining.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'loss', 'learning_rate'])
        for epoch in range(100):
            model.train()
            total = count = 0
            for (a, b), _ in tqdm(loader, desc=f'SimCLR {epoch+1}/100'):
                optimizer.zero_grad()
                z1, z2 = model(torch.cat([a, b]).to(DEVICE)).chunk(2)
                loss = nt_xent_loss(z1, z2, temperature=0.5)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(a)
                count += len(a)
            writer.writerow([epoch+1, total/count, optimizer.param_groups[0]['lr']])
            f.flush()
            scheduler.step()
    torch.save(model.backbone.state_dict(), path)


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


def experiment(method, percent, ssl_scope):
    folder = ROOT / f'{method}_{percent}_{ssl_scope}'
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    fraction = percent / 100
    if method == 'simclr':
        ssl_fraction = 1.0 if ssl_scope == 'full' else fraction
        pre_folder = ROOT / f'pretrain_{int(ssl_fraction*100)}'
        pre_folder.mkdir(parents=True, exist_ok=True)
        backbone = pre_folder / 'simclr_backbone.pth'
        if not backbone.exists():
            pretrain(backbone, ssl_fraction)
    seed_all()
    train, val, _ = get_dataloaders(fraction)
    model = EuroSATClassifier(pretrained=method == 'imagenet').to(DEVICE)
    if method == 'simclr':
        model.backbone.load_state_dict(torch.load(backbone, map_location=DEVICE, weights_only=True))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    best = -1
    checkpoint = folder / 'best.pth'
    with (folder / 'history.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'train_accuracy', 'val_loss', 'val_accuracy'])
        for epoch in range(30):
            tl, ta, _, _ = run_epoch(model, train, criterion, optimizer)
            vl, va, _, _ = run_epoch(model, val, criterion)
            writer.writerow([epoch+1, tl, ta, vl, va])
            f.flush()
            print(method, percent, epoch+1, tl, ta, vl, va)
            if va > best:
                best = va
                torch.save(model.state_dict(), checkpoint)
    (folder / "training_seconds.txt").write_text(str(time.monotonic()-start))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--methods', nargs='+', choices=['scratch', 'imagenet', 'simclr'], default=['scratch', 'imagenet', 'simclr'])
    parser.add_argument('--percentages', nargs='+', type=int, choices=[25, 50, 75, 100], default=[25, 50, 75, 100])
    parser.add_argument('--ssl-scope', choices=['full', 'matched'], default='matched')
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    for method in args.methods:
        for percent in args.percentages:
            experiment(method, percent, args.ssl_scope)


if __name__ == "__main__":
    main()
