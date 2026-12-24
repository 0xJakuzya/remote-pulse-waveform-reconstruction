import random
import numpy as np
import scipy.signal
import scipy.sparse
import scipy.sparse.linalg
import torch
from src import config

def normalize_signal(signal):
    signal = signal.astype(np.float32)
    signal = signal - signal.mean()
    standard_deviation = signal.std()
    if standard_deviation > config.eps:
        signal = signal / standard_deviation
    return signal.astype(np.float32)

def detrend(signal, smoothing=config.detrend_lambda):
    length = len(signal)
    if length < 3:
        return signal.astype(np.float64)
    identity = scipy.sparse.eye(length, format="csc")
    ones = np.ones(length - 2)
    second_difference = scipy.sparse.diags([ones, -2 * ones, ones], [0, 1, 2], shape=(length - 2, length), format="csc")
    smooth = scipy.sparse.linalg.spsolve(identity + smoothing ** 2 * second_difference.T @ second_difference, signal.astype(np.float64))
    return signal.astype(np.float64) - smooth

def bandpass_filter(signal, fps, low_hz=config.band_lo_hz, high_hz=config.band_hi_hz):
    if config.filter_type != "butterworth":
        print(f"unsupported filter_type: {config.filter_type}")
        return None
    if not 0 < low_hz < high_hz < fps / 2.0:
        print(f"invalid filter band {low_hz}-{high_hz} Hz for {fps} fps")
        return None
    sections = scipy.signal.butter(config.filter_order, [low_hz, high_hz], btype="bandpass", fs=fps, output="sos")
    filtered = scipy.signal.sosfiltfilt(sections, signal.astype(np.float64))
    return filtered.astype(np.float32)

def fft_hr(signal, fps, low_hz=config.hr_lo_hz, high_hz=config.hr_hi_hz, *, windowed=False):
    signal = np.asarray(signal, dtype=np.float64)
    if len(signal) < 2 or not np.isfinite(signal).all() or signal.std() <= config.eps:
        return float("nan")
    signal = signal - signal.mean()
    fft_length = 2 ** int(np.ceil(np.log2(len(signal))))
    if windowed:
        signal *= np.hanning(len(signal))
        fft_length = max(8192, fft_length)
    frequencies = np.fft.rfftfreq(fft_length, d=1.0 / fps)
    power = np.abs(np.fft.rfft(signal, n=fft_length)) ** 2
    in_band = (frequencies >= low_hz) & (frequencies <= high_hz)
    band_frequencies = frequencies[in_band]
    band_power = power[in_band]
    if len(band_power) == 0:
        return float("nan")
    peak_index = band_power.argmax()
    peak_freq = band_frequencies[peak_index]
    half_freq = peak_freq / 2.0
    if not windowed and half_freq >= low_hz:
        near_half = np.abs(band_frequencies - half_freq) <= 0.1
        if near_half.any() and band_power[near_half].max() >= 0.5 * band_power[peak_index]:
            peak_freq = half_freq
    heart_rate = peak_freq * 60.0
    return float(heart_rate)

def shift_corr(prediction, target, max_shift, *, return_shift=False):
    length = len(prediction)
    best = float("nan")
    best_shift = 0
    for shift in range(-max_shift, max_shift + 1):
        if shift >= 0:
            a, b = prediction[shift:], target[: length - shift]
        else:
            a, b = prediction[:shift], target[-shift:]
        if len(a) < 2:
            continue
        a = a - a.mean()
        b = b - b.mean()
        denom = np.sqrt((a * a).sum() * (b * b).sum())
        if denom > 0:
            correlation = float((a * b).sum() / denom)
            if not np.isfinite(best) or correlation > best:
                best = correlation
                best_shift = shift
    return (best, best_shift) if return_shift else best

def hr_metrics(predictions, targets, fps, max_shift=0, *, window_sec=None, stride_sec=None):
    errors = []
    correlations = []
    total = 0
    fps = np.broadcast_to(fps, (len(predictions),))
    max_shift = np.broadcast_to(max_shift, (len(predictions),))
    for prediction, target, sample_fps, shift in zip(predictions, targets, fps, max_shift):
        size = len(prediction) if window_sec is None else round(window_sec * sample_fps)
        step = size if stride_sec is None else round(stride_sec * sample_fps)
        if size < 2 or step < 1:
            raise ValueError("invalid HR window or stride")
        for start in range(0, len(prediction) - size + 1, step):
            total += 1
            end = start + size
            predicted_hr = fft_hr(prediction[start:end], sample_fps, windowed=window_sec is not None)
            true_hr = fft_hr(target[start:end], sample_fps, windowed=window_sec is not None)
            if np.isfinite(predicted_hr) and np.isfinite(true_hr):
                errors.append(predicted_hr - true_hr)
        correlation = shift_corr(prediction, target, int(shift))
        if np.isfinite(correlation):
            correlations.append(correlation)
    errors = np.array(errors)
    mean_absolute_error = float(np.mean(np.abs(errors))) if len(errors) else float("nan")
    root_mean_squared_error = float(np.sqrt(np.mean(errors ** 2))) if len(errors) else float("nan")
    metrics = {
        "mae": mean_absolute_error,
        "rmse": root_mean_squared_error,
        "n": len(errors),
        "total": total,
        "corr": float(np.mean(correlations)) if correlations else float("nan"),
    }
    return metrics

def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

prominence = 0.5
tolerance_sec = 0.12

def _finite_mean(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None

def pulse_features(x, peaks, fps):
    features = {}
    for prev, peak, end in zip(peaks, peaks[1:], peaks[2:]):
        if max(peak - prev, end - peak) > fps / config.hr_lo_hz:
            continue
        onset = prev + np.argmin(x[prev:peak])
        offset = peak + np.argmin(x[peak:end])
        level = (x[onset] + x[peak]) / 2
        if x[offset] > level or x[onset] >= x[peak]:
            continue
        left = onset + np.flatnonzero(x[onset:peak] <= level)[-1]
        right = peak + np.flatnonzero(x[peak:offset + 1] <= level)[0]
        rise = left + (level - x[left]) / (x[left + 1] - x[left])
        fall = right - (level - x[right]) / (x[right - 1] - x[right])
        features[peak] = ((peak - onset) * 1000 / fps, (fall - rise) * 1000 / fps)
    return features

def recording_metrics(pred, ref, fps, max_shift):
    corr, lag = shift_corr(pred, ref, int(max_shift), return_shift=True)
    start = max(lag, 0)
    end = len(pred) + min(lag, 0)
    pred, ref = pred[start:end], ref[start - lag:end - lag]
    derivative = shift_corr(np.diff(pred), np.diff(ref), 0)
    distance = max(1, int(fps / config.hr_hi_hz))
    p = scipy.signal.find_peaks(pred, distance=distance, prominence=prominence)[0]
    r = scipy.signal.find_peaks(ref, distance=distance, prominence=prominence)[0]
    a = pulse_features(pred, p, fps)
    b = pulse_features(ref, r, fps)
    errors = []
    intervals = []
    shapes = []
    i = j = 0
    last = None
    while i < len(p) and j < len(r):
        delta = (p[i] - r[j]) / fps
        if delta < -tolerance_sec:
            i += 1
        elif delta > tolerance_sec:
            j += 1
        else:
            errors.append(abs(delta) * 1000)
            if last == (i - 1, j - 1):
                intervals.append(abs((p[i] - p[i - 1]) - (r[j] - r[j - 1])) * 1000 / fps)
            if p[i] in a and r[j] in b:
                shapes.append((a[p[i]], b[r[j]]))
            last = (i, j)
            i += 1
            j += 1

    row = {
        "corr": _finite_mean([corr]), "lag_frames": int(lag) if np.isfinite(corr) else None,
        "derivative_corr": _finite_mean([derivative]),
        "pred_peaks": len(p), "ref_peaks": len(r), "matched_peaks": len(errors),
        "peak_f1": 2 * len(errors) / (len(p) + len(r)) if len(r) else None,
        "peak_mae_ms": _finite_mean(errors), "ibi_pairs": len(intervals), "ibi_mae_ms": _finite_mean(intervals),
        "ref_shapes": len(b), "shape_pairs": len(shapes),
    }
    for idx, name in enumerate(("rise", "width50")):
        x = np.array([pair[0][idx] for pair in shapes])
        y = np.array([pair[1][idx] for pair in shapes])
        row[f"{name}_mae_ms"] = _finite_mean(abs(x - y))
        row[f"{name}_bias_ms"] = _finite_mean(x - y)
        row[f"{name}_corr"] = _finite_mean([shift_corr(x, y, 0)]) if len(y) >= 3 else None
        row[f"{name}_median_mae_ms"] = _finite_mean(abs(y - np.median(y))) if len(y) else None
    return row

def raw_reference(path, target, fps):
    data = np.fromfile(path, dtype=np.uint8)
    if len(data) < 700:
        raise ValueError("short raw file")
    # Seven-byte packets can start mid-stream. Byte 1 after the marker contains PPG.
    offsets = [k for k in range(7) if np.all(data[k::7] == 0xe6)]
    if len(offsets) != 1:
        raise ValueError("invalid packet framing")
    raw = data[offsets[0] + 1::7].astype(float)
    if np.bincount(raw.astype(int)).max() > len(raw) / 2:
        raise ValueError("over 50% identical PPG samples")
    rate = 100
    smoothing = config.detrend_lambda * (rate / fps) ** 2
    raw = normalize_signal(bandpass_filter(detrend(raw, smoothing), rate))
    synced = scipy.signal.resample_poly(target, rate, int(fps), padtype="line")
    n = min(len(raw), len(synced))
    if n < len(synced) - 15:
        raise ValueError("raw PPG shorter than validation interval")
    corr, lag = shift_corr(raw[:n], synced[:n], 15, return_shift=True)
    if not np.isfinite(corr) or corr < 0.95:
        raise ValueError(f"raw/synced PPG mismatch (r={corr:.3f})")
    return raw, lag, corr

def morphology_metrics(predictions, targets, fps, shifts, ids, *, raw_dir=None):
    rows = []
    skipped = {}
    for pred, ref, rate, shift, key in zip(predictions, targets, fps, shifts, ids):
        info = {"recording": key, "model_fps": rate}
        if raw_dir is not None:
            subject = key.rsplit("/", 1)[-1]
            if not subject.isdigit() or not 161 <= int(subject) <= 182:
                continue
            try:
                if rate != int(rate):
                    raise ValueError("expected integer processed fps")
                ref, lag, corr = raw_reference(raw_dir / f"{subject}.bin", ref, rate)
            except (OSError, ValueError) as error:
                skipped[key] = str(error)
                continue
            info.update(sync_corr=float(corr), sync_lag_samples=lag)
            pred = scipy.signal.resample_poly(pred, 100, int(rate), padtype="line")
            pred, ref = pred[max(0, -lag):], ref[max(0, lag):]
            n = min(len(pred), len(ref))
            pred, ref = pred[:n], ref[:n]
            rate, shift = 100, round(100 * config.max_shift_sec)
        rows.append({**info, "fps": rate, **recording_metrics(pred, ref, rate, shift)})
    counts = ("pred_peaks", "ref_peaks", "matched_peaks", "ibi_pairs", "ref_shapes", "shape_pairs")
    summary = {k: sum(row[k] for row in rows) for k in counts}
    summary["n_recordings"] = len(rows)
    for key in rows[0] if rows else ():
        if key not in counts and key not in ("recording", "fps", "model_fps", "lag_frames", "sync_lag_samples", "sync_corr"):
            summary[key] = _finite_mean(row[key] for row in rows)
    return {"source": "ppg_raw" if raw_dir is not None else "ppg_sync", "summary": summary, "recordings": rows, "skipped": skipped}
