from pathlib import Path
from typing import Iterator
import numpy as np
from datasets.base import DatasetReader, Record

class UBFCReader(DatasetReader):

    def __init__(self, root: Path):
        self.root = Path(root)

    def subject_dirs(self) -> list[Path]:
        return sorted(self.root.glob("subject*"))

    def subject_ids(self) -> list[str]:
        return [d.name for d in self.subject_dirs()]

    def iter_records(self) -> Iterator[Record]:
        for subject_dir in self.subject_dirs():
            video_path = subject_dir / "vid.avi"
            ground_truth_path = subject_dir / "ground_truth.txt"
            if not video_path.exists() or not ground_truth_path.exists():
                continue
            frame_times = np.loadtxt(ground_truth_path)[2]
            frame_times = frame_times - frame_times[0]
            if len(frame_times) < 2 or not np.isfinite(frame_times).all() or frame_times[-1] <= 0 or np.any(np.diff(frame_times) < 0):
                print(f"skip {subject_dir.name}: invalid frame timestamps")
                continue
            yield Record(
                subject_id=subject_dir.name,
                clip_id=subject_dir.name,
                video_path=video_path,
                fps=(len(frame_times) - 1) / frame_times[-1],
                load_ppg=self.make_ppg_loader(ground_truth_path),
                frame_times=frame_times,
            )

    @staticmethod
    def make_ppg_loader(ground_truth_path: Path):
        def load_ppg(frame_count: int, fps: float) -> np.ndarray:
            ground_truth = np.loadtxt(ground_truth_path).astype(np.float32)
            return ground_truth[0, :frame_count]
        return load_ppg
