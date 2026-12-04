from pathlib import Path
from typing import Iterator
import cv2
import numpy as np
from datasets.base import DatasetReader, Record

class PriveteReader(DatasetReader):
    def __init__(self, root):
        self.root = Path(root)

    def video_paths(self):
        paths = []
        for path in sorted((self.root / "video").glob("*.avi")):
            paths.append(path)
        return paths

    def subject_ids(self):
        return sorted({path.stem for path in self.video_paths()})

    @staticmethod
    def read_fps(video_path):
        capture = cv2.VideoCapture(str(video_path))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
        finally:
            capture.release()
        return float(fps)

    @staticmethod
    def make_ppg_loader(ppg_path):
        def load_ppg(frame_count, fps):
            signal = np.loadtxt(ppg_path, usecols=0, dtype=np.float32, ndmin=1)
            signal = signal[:frame_count].copy()
            valid = np.isfinite(signal)
            if not valid.all():
                print(f"{ppg_path.name}: interpolating {int((~valid).sum())} missing PPG samples")
                indices = np.arange(len(signal))
                signal[~valid] = np.interp(indices[~valid], indices[valid], signal[valid])
            return signal
        return load_ppg

    def iter_records(self):
        for video_path in self.video_paths():
            stem = video_path.stem
            ppg_path = self.root / "ppg_sync" / f"{stem}.txt"
            yield Record(subject_id=stem, clip_id=stem, video_path=video_path, fps=self.read_fps(video_path), load_ppg=self.make_ppg_loader(ppg_path),)





