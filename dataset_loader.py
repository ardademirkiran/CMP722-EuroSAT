import torch
import random
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

DATASET_PATH = "./dataset/EuroSAT"
SEED = 42
BATCH_SIZE = 64


def get_dataloaders(fraction=1.0):

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    train_dataset = ImageFolder(
        DATASET_PATH,
        transform=train_transform
    )

    eval_dataset = ImageFolder(
        DATASET_PATH,
        transform=eval_transform
    )

    indices = list(range(len(train_dataset)))
    labels = train_dataset.targets

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        stratify=labels,
        random_state=SEED
    )

    temp_labels = [labels[i] for i in temp_idx]

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=temp_labels,
        random_state=SEED
    )

    train_idx = select_indices(train_idx, labels, fraction)
    train_subset = Subset(train_dataset, train_idx)
    val_subset = Subset(eval_dataset, val_idx)
    test_subset = Subset(eval_dataset, test_idx)

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, test_loader


SIMCLR_BATCH_SIZE = 128


class TwoViewsTransform:

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image):
        view1 = self.transform(image)
        view2 = self.transform(image)

        return view1, view2


def get_simclr_dataloader(fraction=1.0):

    simclr_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            size=64,
            scale=(0.5, 1.0)
        ),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomApply([
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.1
            )
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    simclr_dataset = ImageFolder(
        DATASET_PATH,
        transform=TwoViewsTransform(simclr_transform)
    )

    indices = list(range(len(simclr_dataset)))
    labels = simclr_dataset.targets

    train_idx, _ = train_test_split(
        indices,
        test_size=0.30,
        stratify=labels,
        random_state=SEED
    )

    train_idx = select_indices(train_idx, labels, fraction)
    simclr_subset = Subset(
        simclr_dataset,
        train_idx
    )

    simclr_loader = DataLoader(
        simclr_subset,
        batch_size=SIMCLR_BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
        drop_last=True
    )

    return simclr_loader

def select_indices(indices, labels, fraction):
    if not 0 < fraction <= 1:
        raise ValueError("Invalid fraction")
    if fraction == 1:
        return indices
    rng = random.Random(SEED)
    groups = {}
    for index in indices:
        groups.setdefault(labels[index], []).append(index)
    selected = []
    for label in sorted(groups):
        group = groups[label]
        rng.shuffle(group)
        selected.extend(group[:round(len(group) * fraction)])
    return selected
