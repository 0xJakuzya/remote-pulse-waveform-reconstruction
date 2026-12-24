import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from src import config
from src.postprocess import postprocess_signal
from src.utils import fft_hr

def discover_windows(data_dir):
    files = []
    for path in Path(data_dir).rglob("*.npz"):
        if ("_rgb_" in path.stem) != (config.architecture == "physnet" and config.physnet_rgb):
            continue
        if config.dataset == "privete" and patient_id(path) in config.excluded_ids:
            continue
        files.append(str(path))
    files.sort()
    return files

def patient_id(file):
    stem = Path(file).stem
    return stem.split("_", 1)[0]

def split_train_val(files, val_split=config.val_split, seed=config.seed):
    files_by_patient = {}
    for index, file in enumerate(files):
        files_by_patient.setdefault(patient_id(file), []).append(index)
    present = sorted(files_by_patient)
    shuffled = list(present)
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, round(len(shuffled) * val_split))
    val_patients = set(shuffled[:val_count])

    def indices_of(patient_list):
        indices = []
        for patient in patient_list:
            indices.extend(files_by_patient[patient])
        indices.sort()
        return indices

    val_present = [p for p in present if p in val_patients]
    train_present = [p for p in present if p not in val_patients]
    return indices_of(train_present), indices_of(val_present)

def build_dataloaders(dataset, train_idx, val_idx, batch_size, num_workers):
    train_dataset = RPPGDataset([dataset.files[i] for i in train_idx], speed_prob=config.speed_prob)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    validation_loader = DataLoader(Subset(dataset, val_idx), batch_size=batch_size, num_workers=num_workers, shuffle=False)
    return train_loader, validation_loader

class RPPGDataset(Dataset):
    def __init__(self, files, speed_prob=0.0):
        self.files = [str(file) for file in files]
        self.speed_prob = speed_prob
        self.file_set = set(self.files) if speed_prob else set()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = Path(self.files[index])
        with np.load(path) as sample:
            frames = sample["frames"]
            ppg = sample["ppg"]
            if self.speed_prob and random.random() < self.speed_prob:
                frames, ppg = self.speed_up(path, frames, ppg, sample)
        if "_rgb_" in path.stem:
            frames = frames.astype(np.float32, copy=False)
            frames -= frames.mean(dtype=np.float64)
            frames /= max(frames.std(), config.eps)
        frames = torch.from_numpy(frames).float()
        ppg = torch.from_numpy(ppg).float()
        frames = frames.permute(0, 3, 1, 2).contiguous()
        return frames, ppg

    def speed_up(self, path, frames, ppg, sample):
        size = len(frames)
        start = int(sample["start"]) + config.stride
        stem = path.stem.rsplit("_", 1)[0]
        neighbor = path.with_name(f"{stem}_{start:05d}.npz")
        if str(neighbor) not in self.file_set or not 0 < config.stride <= size:
            return frames, ppg

        fps = float(sample["fps"])
        with np.load(neighbor) as other:
            if int(other["start"]) != start or not np.isclose(other["fps"], fps):
                raise ValueError(f"{neighbor}: inconsistent start or fps")
            raw = np.concatenate((sample["ppg_raw"][:config.stride], other["ppg_raw"]))
            ref = postprocess_signal(raw, fps)
            if ref is None:
                return frames, ppg
            hr = fft_hr(ref, fps, windowed=True)
            if not np.isfinite(hr):
                return frames, ppg
            limit = min(config.max_speed, 60 * config.hr_hi_hz / hr, len(raw) / size)
            if limit <= 1:
                return frames, ppg

            speed = random.uniform(1, limit)
            positions = np.arange(size) * speed
            ref = np.interp(positions, np.arange(len(raw)), ref)
            augmented_hr = fft_hr(ref, fps, windowed=True)
            if not np.isfinite(augmented_hr) or abs(augmented_hr - speed * hr) > config.speed_tolerance_bpm:
                return frames, ppg
            frames = np.concatenate((frames[:config.stride], other["frames"]))
            ppg = np.concatenate((ppg[:config.stride], other["ppg"]))

        left = positions.astype(int)
        weight = (positions - left).astype(np.float32)[:, None, None, None]
        frames = frames[left] + weight * (frames[left + 1] - frames[left])
        ppg = np.interp(positions, np.arange(len(ppg)), ppg).astype(np.float32)
        return frames, ppg
