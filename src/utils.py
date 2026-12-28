import random
import numpy as np
import scipy.signal
import scipy.sparse
import scipy.sparse.linalg
import torch
from src import config

PROMINENCE = 0.5
TOLERANCE_SEC = 0.12

def transition(n, duration):
    start = random.randint(0, n - duration)
    t = np.clip((np.arange(n, dtype=np.float32) - start) / max(1, duration - 1), 0, 1)
    return t * t * (3 - 2 * t)

def fill_missing(frames):
    n = len(frames)
    flat = frames.reshape(n, -1)
    valid = np.isfinite(flat).all(axis=1)
    if not valid.any():
        return None
    idx = np.arange(n)
    for col in range(flat.shape[1]):
        flat[:, col] = np.interp(idx, idx[valid], flat[valid, col])
    return flat.reshape(frames.shape).astype(np.float32)

def _diffnorm(arr, denom):
    arr = np.asarray(arr, dtype=np.float32)
    if len(arr) < 2:
        return np.zeros_like(arr)
    diff = denom(arr)
    std = diff.std()
    diff = diff / std if std > config.eps else np.zeros_like(diff)
    res = np.zeros_like(arr)
    res[:-1] = diff
    res[~np.isfinite(res)] = 0.0
    return res

def diffnormalize_data(frames):
    return _diffnorm(frames, lambda x: (x[1:] - x[:-1]) / (x[1:] + x[:-1] + config.diffnormalized_epsilon))

def diffnormalize_label(ppg):
    return _diffnorm(ppg, np.diff)

def resample_recording(frames, ppg, src_fps, frame_times=None):
    n = min(len(frames), len(ppg), len(frame_times)) if frame_times is not None else min(len(frames), len(ppg))
    frames = np.asarray(frames[:n], dtype=np.float32)
    ppg = np.asarray(ppg[:n], dtype=np.float32)
    if frame_times is None:
        m = max(1, round(n * config.fps / src_fps))
        pos = np.minimum(np.arange(m, dtype=np.float64) * src_fps / config.fps, n - 1)
    else:
        t = np.asarray(frame_times[:n], dtype=np.float64) - frame_times[0]
        m = max(1, round((t[-1] + 1 / src_fps) * config.fps))
        pos = np.interp(np.arange(m, dtype=np.float64) / config.fps, t, np.arange(n))
    out = np.empty((m, *frames.shape[1:]), dtype=np.float32)
    for i, p in enumerate(pos):
        l = int(p)
        r = min(l + 1, n - 1)
        out[i] = frames[l] + (frames[r] - frames[l]) * (p - l)
    return out, np.interp(pos, np.arange(n), ppg).astype(np.float32)

def normalize_signal(signal):
    signal = signal.astype(np.float32)
    signal -= signal.mean()
    std = signal.std()
    return signal / std if std > config.eps else signal

def detrend(signal, smoothing=config.detrend_lambda):
    n = len(signal)
    if n < 3:
        return signal.astype(np.float64)
    ones = np.ones(n - 2)
    d2 = scipy.sparse.diags([ones, -2 * ones, ones], [0, 1, 2], shape=(n - 2, n), format="csc")
    smooth = scipy.sparse.linalg.spsolve(scipy.sparse.eye(n, format="csc") + smoothing ** 2 * d2.T @ d2, signal.astype(np.float64))
    return signal.astype(np.float64) - smooth

def bandpass_filter(signal, fps, low_hz=config.band_lo_hz, high_hz=config.band_hi_hz):
    if config.filter_type != "butterworth" or not 0 < low_hz < high_hz < fps / 2.0:
        return None
    sos = scipy.signal.butter(config.filter_order, [low_hz, high_hz], btype="bandpass", fs=fps, output="sos")
    return scipy.signal.sosfiltfilt(sos, signal.astype(np.float64)).astype(np.float32)

def fft_hr(signal, fps, low_hz=config.hr_lo_hz, high_hz=config.hr_hi_hz, *, windowed=False):
    signal = np.asarray(signal, dtype=np.float64)
    if len(signal) < 2 or not np.isfinite(signal).all() or signal.std() <= config.eps:
        return float("nan")
    signal -= signal.mean()
    n_fft = 2 ** int(np.ceil(np.log2(len(signal))))
    if windowed:
        signal *= np.hanning(len(signal))
        n_fft = max(8192, n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fps)
    power = np.abs(np.fft.rfft(signal, n=n_fft)) ** 2
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    bf, bp = freqs[mask], power[mask]
    if not len(bp):
        return float("nan")
    idx = bp.argmax()
    peak = bf[idx]
    half = peak / 2.0
    if not windowed and half >= low_hz:
        near = np.abs(bf - half) <= 0.1
        if near.any() and bp[near].max() >= 0.5 * bp[idx]:
            peak = half
    return float(peak * 60.0)

def shift_corr(pred, target, max_shift, *, return_shift=False):
    n = len(pred)
    best, best_s = float("nan"), 0
    for s in range(-max_shift, max_shift + 1):
        a, b = (pred[s:], target[: n - s]) if s >= 0 else (pred[:s], target[-s:])
        if len(a) < 2:
            continue
        a, b = a - a.mean(), b - b.mean()
        denom = np.sqrt((a * a).sum() * (b * b).sum())
        if denom > 0:
            r = float((a * b).sum() / denom)
            if not np.isfinite(best) or r > best:
                best, best_s = r, s
    return (best, best_s) if return_shift else best

def hr_metrics(preds, targets, fps, max_shift=0, *, window_sec=None, stride_sec=None):
    errors, corrs, total = [], [], 0
    for pred, target, rate, shift in zip(preds, targets, np.broadcast_to(fps, (len(preds),)), np.broadcast_to(max_shift, (len(preds),))):
        size = len(pred) if window_sec is None else round(window_sec * rate)
        step = size if stride_sec is None else round(stride_sec * rate)
        for s in range(0, len(pred) - size + 1, step):
            total += 1
            p_hr = fft_hr(pred[s:s + size], rate, windowed=window_sec is not None)
            t_hr = fft_hr(target[s:s + size], rate, windowed=window_sec is not None)
            if np.isfinite(p_hr) and np.isfinite(t_hr):
                errors.append(p_hr - t_hr)
        r = shift_corr(pred, target, int(shift))
        if np.isfinite(r):
            corrs.append(r)
    err = np.array(errors)
    return {
        "mae": float(np.mean(np.abs(err))) if len(err) else float("nan"),
        "rmse": float(np.sqrt(np.mean(err ** 2))) if len(err) else float("nan"),
        "n": len(err),
        "total": total,
        "corr": float(np.mean(corrs)) if corrs else float("nan"),
    }

def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _finite_mean(values):
    vals = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else None

def pulse_features(x, peaks, fps):
    out = {}
    for prev, peak, end in zip(peaks, peaks[1:], peaks[2:]):
        if max(peak - prev, end - peak) > fps / config.hr_lo_hz:
            continue
        onset = prev + np.argmin(x[prev:peak])
        offset = peak + np.argmin(x[peak:end])
        level = (x[onset] + x[peak]) / 2
        if x[offset] > level or x[onset] >= x[peak]:
            continue
        l = onset + np.flatnonzero(x[onset:peak] <= level)[-1]
        r = peak + np.flatnonzero(x[peak:offset + 1] <= level)[0]
        rise = l + (level - x[l]) / (x[l + 1] - x[l])
        fall = r - (level - x[r]) / (x[r - 1] - x[r])
        out[peak] = ((peak - onset) * 1000 / fps, (fall - rise) * 1000 / fps)
    return out

def bp_features(x, fps):
    dist = max(1, int(fps / config.hr_hi_hz))
    peaks = scipy.signal.find_peaks(x, distance=dist, prominence=PROMINENCE)[0]
    pulses = pulse_features(x, peaks, fps)
    vals = np.array(list(pulses.values()))
    med = np.median(vals, axis=0)
    mad = np.median(np.abs(vals - med), axis=0)
    beats = []
    for l, r in zip(peaks, peaks[1:]):
        if fps / config.hr_hi_hz <= r - l <= fps / config.hr_lo_hz:
            beat = x[l:r + 1]
            beats.append(normalize_signal(np.interp(np.linspace(0, len(beat) - 1, 32), np.arange(len(beat)), beat)))
    return [fft_hr(x, fps, windowed=True), *med, *mad, np.std(np.diff(x)) * fps, np.mean(x ** 3), *np.median(beats, axis=0)]

def bp_metrics(features, bp, valid, alpha=10.0):
    train = ~valid
    y = bp[train]
    est = {"median": np.tile(np.median(y, axis=0), (valid.sum(), 1))}
    for name, x in features.items():
        x = (x - x[train].mean(axis=0)) / np.maximum(x[train].std(axis=0), config.eps)
        a = x[train]
        w = np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ (y - y.mean(axis=0)))
        est[name] = x[valid] @ w + y.mean(axis=0)
    metrics = {name: bp_errors(pred, bp[valid]) for name, pred in est.items()}
    return {"alpha": alpha, "order": ["SBP", "DBP"], "units": "mmHg", "metrics": metrics}

def bp_errors(pred, target):
    err = pred - target
    return {
        "mae": np.abs(err).mean(axis=0).tolist(),
        "rmse": np.sqrt((err ** 2).mean(axis=0)).tolist(),
        "bias": err.mean(axis=0).tolist(),
        "sd": err.std(axis=0, ddof=1).tolist(),
    }

def recording_metrics(pred, ref, fps, max_shift):
    corr, lag = shift_corr(pred, ref, int(max_shift), return_shift=True)
    s, e = max(lag, 0), len(pred) + min(lag, 0)
    pred, ref = pred[s:e], ref[s - lag:e - lag]
    deriv = shift_corr(np.diff(pred), np.diff(ref), 0)
    dist = max(1, int(fps / config.hr_hi_hz))
    p = scipy.signal.find_peaks(pred, distance=dist, prominence=PROMINENCE)[0]
    r = scipy.signal.find_peaks(ref, distance=dist, prominence=PROMINENCE)[0]
    a, b = pulse_features(pred, p, fps), pulse_features(ref, r, fps)
    errors, intervals, shapes = [], [], []
    i = j = 0
    last = None
    while i < len(p) and j < len(r):
        delta = (p[i] - r[j]) / fps
        if delta < -TOLERANCE_SEC:
            i += 1
        elif delta > TOLERANCE_SEC:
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
        "derivative_corr": _finite_mean([deriv]), "pred_peaks": len(p), "ref_peaks": len(r),
        "matched_peaks": len(errors), "peak_f1": 2 * len(errors) / (len(p) + len(r)) if len(r) else None,
        "peak_mae_ms": _finite_mean(errors), "ibi_pairs": len(intervals), "ibi_mae_ms": _finite_mean(intervals),
        "ref_shapes": len(b), "shape_pairs": len(shapes),
    }
    for idx, name in enumerate(("rise", "width50")):
        x = np.array([pair[0][idx] for pair in shapes])
        y = np.array([pair[1][idx] for pair in shapes])
        row[f"{name}_mae_ms"] = _finite_mean(np.abs(x - y))
        row[f"{name}_bias_ms"] = _finite_mean(x - y)
        row[f"{name}_corr"] = _finite_mean([shift_corr(x, y, 0)]) if len(y) >= 3 else None
        row[f"{name}_median_mae_ms"] = _finite_mean(np.abs(y - np.median(y))) if len(y) else None
    return row

def raw_reference(path, target, fps):
    data = np.fromfile(path, dtype=np.uint8)
    offsets = [k for k in range(7) if np.all(data[k::7] == 0xe6)]
    raw = data[offsets[0] + 1::7].astype(float)
    rate = 100
    raw = normalize_signal(bandpass_filter(detrend(raw, config.detrend_lambda * (rate / fps) ** 2), rate))
    synced = scipy.signal.resample_poly(target, rate, int(fps), padtype="line")
    n = min(len(raw), len(synced))
    corr, lag = shift_corr(raw[:n], synced[:n], 15, return_shift=True)
    return raw, lag, corr

def morphology_metrics(preds, targets, fps, shifts, ids, *, raw_dir=None):
    rows, skipped = [], {}
    for pred, ref, rate, shift, key in zip(preds, targets, fps, shifts, ids):
        info = {"recording": key, "model_fps": rate}
        if raw_dir is not None:
            subject = key.rsplit("/", 1)[-1]
            if not subject.isdigit() or not 161 <= int(subject) <= 182:
                continue
            try:
                ref, lag, corr = raw_reference(raw_dir / f"{subject}.bin", ref, rate)
            except (OSError, ValueError) as err:
                skipped[key] = str(err)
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
    skip_keys = set(counts) | {"recording", "fps", "model_fps", "lag_frames", "sync_lag_samples", "sync_corr"}
    for key in rows[0] if rows else ():
        if key not in skip_keys:
            summary[key] = _finite_mean(row[key] for row in rows)
    return {"source": "ppg_raw" if raw_dir is not None else "ppg_sync", "summary": summary, "recordings": rows, "skipped": skipped}
