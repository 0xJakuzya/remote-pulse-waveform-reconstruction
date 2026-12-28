import random
import numpy as np
import scipy.signal
import scipy.sparse
import scipy.sparse.linalg
import torch
from src import config

def normalize_signal(x):
    x = np.asarray(x, dtype=np.float32)
    x -= x.mean()
    std = x.std()
    return x / std if std > config.eps else x

def detrend(x, smoothing=config.detrend_lambda):
    n = len(x)
    ones = np.ones(n - 2)
    d2 = scipy.sparse.diags([ones, -2 * ones, ones], [0, 1, 2], shape=(n - 2, n), format="csc")
    x = x.astype(np.float64)
    return x - scipy.sparse.linalg.spsolve(scipy.sparse.eye(n, format="csc") + smoothing ** 2 * d2.T @ d2, x)

def bandpass_filter(x, fps, low_hz=config.band_lo_hz, high_hz=config.band_hi_hz):
    sos = scipy.signal.butter(config.filter_order, [low_hz, high_hz], btype="bandpass", fs=fps, output="sos")
    return scipy.signal.sosfiltfilt(sos, np.asarray(x, dtype=np.float64)).astype(np.float32)

def fft_hr(x, fps, low_hz=config.hr_lo_hz, high_hz=config.hr_hi_hz, *, windowed=False):
    x = np.asarray(x, dtype=np.float64) - np.mean(x)
    n_fft = 2 ** int(np.ceil(np.log2(len(x))))
    if windowed:
        x = x * np.hanning(len(x))
        n_fft = max(8192, n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fps)
    power = np.abs(np.fft.rfft(x, n=n_fft)) ** 2
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    bf, bp = freqs[mask], power[mask]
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
    best, best_s = -np.inf, 0
    for s in range(-max_shift, max_shift + 1):
        a, b = (pred[s:], target[:n - s]) if s >= 0 else (pred[:s], target[-s:])
        a, b = a - a.mean(), b - b.mean()
        denom = np.sqrt((a * a).sum() * (b * b).sum())
        r = float((a * b).sum() / denom) if denom else -np.inf
        if r > best:
            best, best_s = r, s
    return (best, best_s) if return_shift else best

def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)