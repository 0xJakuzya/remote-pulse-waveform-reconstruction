import numpy as np
import scipy.signal
from src import config
from src.dsp import bandpass_filter, detrend, fft_hr, normalize_signal, shift_corr

def _ridge_predict(x, train, valid, y, alpha):
    x = (x - x[train].mean(0)) / np.maximum(x[train].std(0), config.eps)
    a = x[train]
    w = np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ (y - y.mean(0)))
    return x[valid] @ w + y.mean(0)

def _match_peaks(pred, ref, fps, tol=0.12):
    dist = int(fps / config.hr_hi_hz)
    p = scipy.signal.find_peaks(pred, distance=dist, prominence=0.5)[0]
    r = scipy.signal.find_peaks(ref, distance=dist, prominence=0.5)[0]
    a, b = pulse_features(pred, p, fps), pulse_features(ref, r, fps)
    errors, intervals, shapes = [], [], []
    i = j = 0
    last = None
    while i < len(p) and j < len(r):
        delta = (p[i] - r[j]) / fps

        if delta < -tol:
            i += 1

        elif delta > tol:
            j += 1

        else:
            errors.append(abs(delta) * 1000)

            if last == (i - 1, j - 1):
                intervals.append(abs((p[i] - p[i - 1]) - (r[j] - r[j - 1])) * 1000 / fps)

            if p[i] in a and r[j] in b:
                shapes.append((a[p[i]], b[r[j]]))

            last = (i, j)
            i += 1; j += 1

    return p, r, b, errors, intervals, shapes

def hr_metrics(preds, targets, fps, max_shift=0, *, window_sec=None, stride_sec=None):
    errs, corrs, total = [], [], 0
    for p, t, rate, shift in zip(preds, targets, np.broadcast_to(fps, (len(preds),)), np.broadcast_to(max_shift, (len(preds),))):
        size = len(p) if window_sec is None else round(window_sec * rate)
        step = size if stride_sec is None else round(stride_sec * rate)
        for s in range(0, len(p) - size + 1, step):
            total += 1
            errs.append(fft_hr(p[s:s + size], rate, windowed=window_sec is not None) - fft_hr(t[s:s + size], rate, windowed=window_sec is not None))
        corrs.append(shift_corr(p, t, int(shift)))
    err = np.array(errs)
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())), "n": len(err), "total": total, "corr": float(np.mean(corrs))}

def pulse_features(x, peaks, fps):
    out = {}
    for prev, peak, end in zip(peaks, peaks[1:], peaks[2:]):
        onset, offset = prev + np.argmin(x[prev:peak]), peak + np.argmin(x[peak:end])
        level = (x[onset] + x[peak]) / 2
        l = onset + np.flatnonzero(x[onset:peak] <= level)[-1]
        r = peak + np.flatnonzero(x[peak:offset + 1] <= level)[0]
        rise = l + (level - x[l]) / (x[l + 1] - x[l])
        fall = r - (level - x[r]) / (x[r - 1] - x[r])
        out[peak] = ((peak - onset) * 1000 / fps, (fall - rise) * 1000 / fps)
    return out

