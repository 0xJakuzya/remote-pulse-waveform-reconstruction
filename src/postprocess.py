from pathlib import Path
import numpy as np
from src.utils import bandpass_filter, detrend, normalize_signal

def merge_windows(windows, starts):
    if not len(windows) or len(windows) != len(starts):
        print("each window must have a start")
        return None
    
    if any(start < 0 for start in starts):
        print("window start must be non-negative")
        return None
    
    length = max(start + len(window) for window, start in zip(windows, starts))
    signal, weights = np.zeros(length), np.zeros(length)

    for window, start in zip(windows, starts):
        end, w = start + len(window), np.hanning(len(window) + 2)[1:-1]
        signal[start:end] += window * w
        weights[start:end] += w

    if np.any(weights == 0):
        print("gaps between windows")
        return None
    
    return signal / weights

def restore_waveform(difference):
    waveform = np.zeros(len(difference), dtype=np.float64)
    waveform[1:] = np.cumsum(difference[:-1], dtype=np.float64)
    return waveform

def postprocess_signal(signal, fps):
    signal = detrend(signal)
    signal = bandpass_filter(signal, fps)
    if signal is None:
        return None
    return normalize_signal(signal)

def process_recordings(files, predictions, *, predicts_diff=True, return_ids=False):
    if not len(files) or len(files) != len(predictions):
        print("each window must have one prediction")
        return None

    recordings = {}
    for file, prediction in zip(files, predictions):
        path = Path(file)
        clip_id = path.stem.rsplit("_", 1)[0].removesuffix("_rgb")
        
        with np.load(path) as sample:
            if not {"ppg_raw", "fps", "start"}.issubset(sample.files):
                print(f"{path}: regenerate windows with ppg_raw, fps and start")
                return None
            fps = float(sample["fps"].item())
            start = int(sample["start"].item())
            target = sample["ppg_raw"].astype(np.float64)

        prediction = np.asarray(prediction, dtype=np.float64)

        if prediction.ndim != 1 or prediction.shape != target.shape or start < 0:
            print(f"{path}: invalid window shape or start")
            return None
        
        recording = recordings.setdefault((path.parent, clip_id), {"fps": fps, "windows": []})

        if not np.isclose(recording["fps"], fps):
            print(f"{clip_id}: inconsistent fps")
            return None
        
        if not predicts_diff:
            prediction = normalize_signal(prediction)

        recording["windows"].append((start, prediction, target))

    all_predictions = []
    all_targets = []
    all_fps = []

    for recording in recordings.values():
        fps = recording["fps"]
        starts, predictions, targets = zip(*recording["windows"])
        prediction = merge_windows(predictions, starts)
        ppg_raw = merge_windows(targets, starts)
        
        if prediction is None or ppg_raw is None:
            return None

        if predicts_diff:
            prediction = restore_waveform(prediction)
        
        prediction = postprocess_signal(prediction, fps)
        target = postprocess_signal(ppg_raw, fps)
        
        if prediction is None or target is None:
            return None

        all_predictions.append(prediction)
        all_targets.append(target)
        all_fps.append(fps)

    result = all_predictions, all_targets, all_fps

    if return_ids:
        return (*result, [f"{folder.name}/{clip}" for folder, clip in recordings])
    
    return result
