import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from src import config
from src.augmentor import Augmentor

def patient_id(file):
    return Path(file).stem.split("_", 1)[0]

def discover_windows(data_dir):
    rgb = config.architecture == "physnet" and config.physnet_rgb
    files = [
        str(p) for p in Path(data_dir).rglob("*.npz")
        if ("_rgb_" in p.stem) == rgb and not (config.dataset == "privete" and patient_id(p) in config.excluded_ids)
    ]
    return sorted(files)

def split_train_val(files, val_split=config.val_split, seed=config.seed):
    by_p = {}
    for i, f in enumerate(files):
        by_p.setdefault(patient_id(f), []).append(i)
    patients = sorted(by_p)
    shuffled = list(patients)
    random.Random(seed).shuffle(shuffled)
    val_p = set(shuffled[:max(1, round(len(shuffled) * val_split))])
    train_idx = sorted(i for p in patients if p not in val_p for i in by_p[p])
    val_idx = sorted(i for p in val_p for i in by_p[p])
    return train_idx, val_idx

def build_dataloaders(dataset, train_idx, val_idx, batch_size, num_workers):
    train_ds = RPPGDataset([dataset.files[i] for i in train_idx], speed_prob=config.speed_prob, augment=True)
    return (
        DataLoader(train_ds, batch_size=batch_size, num_workers=num_workers, shuffle=True),
        DataLoader(Subset(dataset, val_idx), batch_size=batch_size, num_workers=num_workers, shuffle=False),
    )

class RPPGDataset(Dataset):
    def __init__(self, files, speed_prob=0.0, augment=False):
        self.files = [str(f) for f in files]
        self.augment = augment
        self.aug = Augmentor(speed_prob=speed_prob, file_set=set(self.files) if speed_prob else None)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = Path(self.files[idx])
        with np.load(path) as sample:
            frames, ppg = self.aug.apply(path, sample["frames"], sample["ppg"], sample, "_rgb_" in path.stem, self.augment)
        frames = torch.from_numpy(frames).float().permute(0, 3, 1, 2).contiguous()
        return frames, torch.from_numpy(ppg).float()