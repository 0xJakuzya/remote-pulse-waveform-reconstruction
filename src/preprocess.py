from pathlib import Path
import cv2
import numpy as np
from datasets import get_dataset_reader
from src import config
from src.face_detector import FaceDetector
from src.utils import diffnormalize_data, diffnormalize_label, fill_missing, resample_recording

def extract_faces(video_path, detector):
    cap = cv2.VideoCapture(str(video_path))
    frames, missing, decoded = [], 0, 0
    shape = (config.face_size, config.face_size, 3)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if decoded % config.frame_step == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            lm = detector.landmarks(frame)
            if lm is None:
                frames.append(np.full(shape, np.nan, np.float32))
                missing += 1
            else:
                frames.append(detector.face_crop(frame, lm, config.face_size).astype(np.float32))
        decoded += 1
    cap.release()
    return np.asarray(frames, np.float32), missing

def save_windows(frames, ppg, out_dir, stem, fps):
    n = min(len(frames), len(ppg))
    frames = frames[:n]
    raw = np.asarray(ppg[:n], dtype=np.float32)
    target = raw
    if config.architecture == "physnet" and config.physnet_rgb:
        stem = f"{stem}_rgb"

    elif config.architecture == "physnet":
        frames = diffnormalize_data(frames)
        target = diffnormalize_label(raw)

    elif config.architecture == "rhythmformer":
        frames = np.asarray(frames, dtype=np.float32) / 255.0

    out_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for s in range(0, n - config.window + 1, config.stride):
        e = s + config.window
        np.savez_compressed(out_dir / f"{stem}_{s:05d}.npz", frames=frames[s:e], ppg=target[s:e], ppg_raw=raw[s:e], fps=fps, start=s)
        count += 1

    return count

def preprocess_record(record, detector):
    frames, missing = extract_faces(record.video_path, detector)
    frames = fill_missing(frames)
    src_n = (len(frames) - 1) * config.frame_step + 1
    ppg = record.load_ppg(src_n, record.fps)[::config.frame_step]
    times = record.frame_times[::config.frame_step] if record.frame_times is not None else None
    resampled = resample_recording(frames, ppg, record.fps / config.frame_step, times)
    frames, ppg = resampled
    out_dir = Path(config.processed_path)

    if config.architecture != "physnet" or not config.physnet_rgb:
        out_dir /= record.subject_id
        
    return save_windows(frames, ppg, out_dir, record.clip_id, config.fps)

def main():
    root = Path(config.processed_path)
    kwargs = {"cameras": [config.cameras] if isinstance(config.cameras, str) else config.cameras} if config.dataset == "mcd" and config.cameras else {}
    reader = get_dataset_reader(config.dataset, config.dataset_path, **kwargs)
    detector = FaceDetector()
    total = skipped = 0
    try:
        for rec in reader.iter_records():
            if config.dataset == "privete" and rec.subject_id in config.excluded_ids:
                continue
            out_dir = root / rec.subject_id
            stem = rec.clip_id
            if config.architecture == "physnet" and config.physnet_rgb:
                out_dir, stem = root, f"{stem}_rgb"
            existing = list(out_dir.glob(f"{stem}_*.npz"))
            if config.skip_existing and existing:
                with np.load(existing[0]) as sample:
                    if not {"ppg_raw", "fps", "start"}.issubset(sample.files) or float(sample["fps"].item()) != config.fps:
                        return
                skipped += 1
                continue
            written = preprocess_record(rec, detector)
            total += written
            if written:
                print(f"{rec.clip_id}: {written} windows @ {config.fps:.2f} fps (source {rec.fps:.2f})")
    finally:
        detector.close()
    print(f"done. {total} new windows ({skipped} clips already present) -> {root}")

if __name__ == "__main__":
    main()
