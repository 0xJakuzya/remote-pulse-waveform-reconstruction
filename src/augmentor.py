import random
from pathlib import Path
import cv2
import numpy as np
from src import config
from src.postprocess import postprocess_signal
from src.utils import fft_hr, transition

class Augmentor:
    def __init__(self, speed_prob=0.0, file_set=None):
        self.speed_prob = speed_prob
        self.file_set = file_set or set()

    def rgb(self, frames, fps):
        n, h, w, _ = frames.shape
        if random.random() < config.light_prob:
            duration = min(n, random.randint(2, max(2, round(0.8 * fps))))
            gain = random.choice((-1, 1)) * random.uniform(0.3, 1) * config.light_gain
            frames *= (1 + gain * transition(n, duration))[:, None, None, None]
            np.clip(frames, 0, 255, out=frames)

        if random.random() < config.motion_prob:
            duration = min(n, max(3, round(random.uniform(0.6, 3) * fps)))
            path = np.sin(np.pi * transition(n, duration)) ** 2
            offset = np.array([random.uniform(-config.motion_px, config.motion_px) for _ in range(2)])
            angle = random.uniform(-config.motion_deg, config.motion_deg)
            center = ((w - 1) / 2, (h - 1) / 2)

            for i in np.flatnonzero(path > 1e-6):
                matrix = cv2.getRotationMatrix2D(center, angle * path[i], 1)
                matrix[:, 2] += offset * path[i]
                frames[i] = cv2.warpAffine(frames[i], matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)

        return frames

    def apply(self, path, frames, ppg, sample, is_rgb, augment):
        fps = float(sample["fps"])
        if self.speed_prob and random.random() < self.speed_prob:
            frames, ppg = self.speed_up(path, frames, ppg, sample, fps)

        if augment and random.random() < 0.5:
            frames = frames[:, :, ::-1].copy()

        if is_rgb:
            frames = frames.astype(np.float32, copy=False)
            if augment:
                frames = self.rgb(frames, fps)
            self.normalize_rgb(frames)

        elif augment:
            frames = np.roll(frames, (random.randint(-4, 4), random.randint(-4, 4)), axis=(1, 2))
        
        return frames, ppg

    @staticmethod
    def normalize_rgb(frames):
        frames -= frames.mean(dtype=np.float64)
        frames /= max(frames.std(), config.eps)
        return frames

    def speed_up(self, path, frames, ppg, sample, fps):
        size = len(frames)
        start = int(sample["start"]) + config.stride
        neighbor = path.with_name(f"{path.stem.rsplit('_', 1)[0]}_{start:05d}.npz")
        
        if str(neighbor) not in self.file_set or not 0 < config.stride <= size:
            return frames, ppg

        with np.load(neighbor) as other:
            raw = np.concatenate((sample["ppg_raw"][:config.stride], other["ppg_raw"]))
            ref = postprocess_signal(raw, fps)
            hr = fft_hr(ref, fps, windowed=True)
            limit = min(config.max_speed, 60 * config.hr_hi_hz / hr, len(raw) / size)
            speed = random.uniform(1, limit)
            positions = np.arange(size) * speed
            ref = np.interp(positions, np.arange(len(raw)), ref)
            aug_hr = fft_hr(ref, fps, windowed=True)
            frames = np.concatenate((frames[:config.stride], other["frames"]))
            ppg = np.concatenate((ppg[:config.stride], other["ppg"]))

        left = positions.astype(int)
        weight = (positions - left).astype(np.float32)[:, None, None, None]
        frames = frames[left] + weight * (frames[left + 1] - frames[left])
        ppg = np.interp(positions, np.arange(len(ppg)), ppg).astype(np.float32)

        return frames, ppg
