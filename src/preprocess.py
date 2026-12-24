from pathlib import Path
import cv2
import numpy as np
from datasets import get_dataset_reader
from src import config
from src.face_detector import FaceDetector

def missing_face():
    shape = (config.face_size, config.face_size, 3)
    return np.full(shape, np.nan, np.float32)

def fill_missing(frames):
    frame_count = len(frames)
    flat = frames.reshape(frame_count, -1)
    valid = np.isfinite(flat).all(axis=1)
    if not valid.any():
        return None
    indices = np.arange(frame_count)
    for column in range(flat.shape[1]):
        flat[:, column] = np.interp(indices, indices[valid], flat[valid, column])
    return flat.reshape(frames.shape).astype(np.float32)

def resample_recording(frames, ppg, source_fps, frame_times=None):
    if not np.isfinite(source_fps) or source_fps <= 0 or not np.isfinite(config.fps) or config.fps <= 0:
        print("source and target fps must be positive")
        return None
    length = min(len(frames), len(ppg))
    if frame_times is not None:
        length = min(length, len(frame_times))
    if length < 2:
        print("not enough samples to resample recording")
        return None
    frames = np.asarray(frames[:length], dtype=np.float32)
    ppg = np.asarray(ppg[:length], dtype=np.float32)
    if frame_times is None and source_fps == config.fps:
        return frames, ppg
    if frame_times is None:
        frame_count = max(1, round(length * config.fps / source_fps))
        positions = np.minimum(np.arange(frame_count, dtype=np.float64) * source_fps / config.fps, length - 1)
    else:
        frame_times = np.asarray(frame_times[:length], dtype=np.float64) - frame_times[0]
        if not np.isfinite(frame_times).all() or frame_times[-1] <= 0 or np.any(np.diff(frame_times) < 0):
            print("invalid frame timestamps")
            return None
        frame_count = max(1, round((frame_times[-1] + 1 / source_fps) * config.fps))
        target_times = np.arange(frame_count, dtype=np.float64) / config.fps
        positions = np.interp(target_times, frame_times, np.arange(length))
    resampled = np.empty((frame_count, *frames.shape[1:]), dtype=np.float32)
    for index, position in enumerate(positions):
        left = int(position)
        right = min(left + 1, length - 1)
        resampled[index] = frames[left] + (frames[right] - frames[left]) * (position - left)
    ppg = np.interp(positions, np.arange(length), ppg).astype(np.float32)
    return resampled, ppg

def diffnormalize_data(frames):
    frames = frames.astype(np.float32)
    if len(frames) < 2:
        return np.zeros_like(frames)
    difference = (frames[1:] - frames[:-1]) / (frames[1:] + frames[:-1] + config.diffnormalized_epsilon)
    standard_deviation = difference.std()
    if standard_deviation > config.eps:
        difference = difference / standard_deviation
    else:
        difference.fill(0.0)
    normalized = np.zeros_like(frames)
    normalized[:-1] = difference
    normalized[~np.isfinite(normalized)] = 0.0
    return normalized

def diffnormalize_label(ppg):
    ppg = np.asarray(ppg, dtype=np.float32)
    if len(ppg) < 2:
        return np.zeros_like(ppg)
    difference = np.diff(ppg)
    standard_deviation = difference.std()
    if standard_deviation > config.eps:
        difference = difference / standard_deviation
    else:
        difference.fill(0.0)
    normalized = np.zeros_like(ppg)
    normalized[:-1] = difference
    normalized[~np.isfinite(normalized)] = 0.0
    return normalized

def extract_faces(video_path, detector):
    capture = cv2.VideoCapture(str(video_path))
    frames = []
    missing = 0
    decoded = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if decoded % config.frame_step == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            landmarks = detector.landmarks(frame)
            if landmarks is None:
                frames.append(missing_face())
                missing += 1
            else:
                face = detector.face_crop(frame, landmarks, config.face_size).astype(np.float32)
                frames.append(face)
        decoded += 1
    capture.release()
    return np.asarray(frames, np.float32), missing

def save_windows(frames, ppg, out_dir, stem, fps):
    length = min(len(frames), len(ppg))
    frames = frames[:length]
    ppg_raw = np.asarray(ppg[:length], dtype=np.float32)

    if config.architecture == "physnet" and config.physnet_rgb:
        stem = f"{stem}_rgb"
        target = ppg_raw
    elif config.architecture == "physnet":
        frames = diffnormalize_data(frames)
        target = diffnormalize_label(ppg_raw)

    elif config.architecture == "rhythmformer":
        frames = np.asarray(frames, dtype=np.float32) / 255.0
        target = ppg_raw

    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for start in range(0, length - config.window + 1, config.stride):
        end = start + config.window
        path = out_dir / f"{stem}_{start:05d}.npz"
        np.savez_compressed(path, frames=frames[start:end], ppg=target[start:end],
                            ppg_raw=ppg_raw[start:end], fps=fps, start=start)
        count += 1
    return count

def preprocess_record(record, detector):
    fps = record.fps / config.frame_step
    frames, missing = extract_faces(record.video_path, detector)
    if len(frames) == 0:
        print(f"skip {record.subject_id}: no frames")
        return 0

    missing_ratio = missing / len(frames)
    if missing_ratio > 0.2:
        print(f"skip {record.subject_id}: missing face ratio {missing_ratio:.2f}")
        return 0

    frames = fill_missing(frames)
    if frames is None:
        print(f"skip {record.subject_id}: no valid frames")
        return 0

    source_count = (len(frames) - 1) * config.frame_step + 1
    ppg = record.load_ppg(source_count, record.fps)[::config.frame_step]
    frame_times = record.frame_times[::config.frame_step] if record.frame_times is not None else None
    resampled = resample_recording(frames, ppg, fps, frame_times)
    if resampled is None:
        return 0
    frames, ppg = resampled
    out_dir = Path(config.processed_path)
    if config.architecture != "physnet" or not config.physnet_rgb:
        out_dir /= record.subject_id
    return save_windows(frames, ppg, out_dir, record.clip_id, config.fps)

def main():
    windows_root = Path(config.processed_path)
    reader_kwargs = {}
    if config.dataset == "mcd" and config.cameras:
        reader_kwargs["cameras"] = [config.cameras] if isinstance(config.cameras, str) else config.cameras
    reader = get_dataset_reader(config.dataset, config.dataset_path, **reader_kwargs)
    detector = FaceDetector()
    total = 0
    skipped = 0
    try:
        for record in reader.iter_records():
            if config.dataset == "privete" and record.subject_id in config.excluded_ids:
                continue
            out_dir = windows_root / record.subject_id
            stem = record.clip_id
            if config.architecture == "physnet" and config.physnet_rgb:
                out_dir = windows_root
                stem += "_rgb"
            if config.skip_existing and any(out_dir.glob(f"{stem}_*.npz")):
                for file in out_dir.glob(f"{stem}_*.npz"):
                    with np.load(file) as sample:
                        if not {"ppg_raw", "fps", "start"}.issubset(sample.files):
                            print(f"{file}: regenerate windows in a new processed_path")
                            return
                        if float(sample["fps"].item()) != config.fps:
                            print(f"{file}: regenerate windows at {config.fps:.2f} fps in a new processed_path")
                            return
                skipped += 1
                continue
            written = preprocess_record(record, detector)
            total += written
            if written:
                print(f"{record.clip_id}: {written} windows @ {config.fps:.2f} fps (source {record.fps:.2f})")
    finally:
        detector.close()
    print(f"done. {total} new windows ({skipped} clips already present) -> {windows_root}")

if __name__ == "__main__":
    main()
