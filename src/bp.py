import numpy as np
from scipy.signal import find_peaks, resample_poly
from scipy.spatial.distance import cdist
from src.postprocess import merge_windows, postprocess_signal
from src.utils import normalize_signal

groups = {
    "timing": [0, 1, 2, 3], "height": [4], "slope": [5, 6, 7, 8, 9, 13],
    "mean": [10, 11, 12], "acceleration": [14, 15, 16], "width": list(range(17, 32)),
}

def _pulse(y, peak, height):
    dy = np.gradient(y) * 150
    d2 = np.gradient(dy) * 150
    up = np.argmax(dy[:peak])
    down = peak + np.argmin(dy[peak:])
    n = len(y) - 1
    row = [n / 150, peak / 150, (n - peak) / 150, peak / n, height,
           dy[up], dy[down], (down - up) / 150, y[up], y[down],
           y.mean(), y[:peak].mean(), y[peak:].mean(), dy.std(), d2.std(), d2.max(), d2.min()]
    for level in (0.15, 0.35, 0.5, 0.65, 0.85):
        i = np.flatnonzero(y[:peak] < level)[-1]
        j = peak + np.flatnonzero(y[peak:] < level)[0]
        rise = i + (level - y[i]) / (y[i + 1] - y[i])
        fall = j - (level - y[j]) / (y[j - 1] - y[j])
        row.extend(((peak - rise) / 150, (fall - peak) / 150, (fall - rise) / 150))
    return row

def _smooth(x, weights, width):
    w = weights / weights.sum()
    t = x[:, 0].cumsum() - 0.5 * x[:, 0]
    g = np.exp(-0.5 * ((t[:, None] - t) / width) ** 2) * w
    np.fill_diagonal(g, 0)
    g /= g.sum(1, keepdims=True)
    y = x - w @ x
    u = y[:, 0]
    v = g @ u
    return 0.5 * ((w * u) @ (g @ y) / (w @ (u * u) + 1e-6) + (w * v) @ y / (w @ (v * v) + 1e-6))

def features(windows):
    if np.shape(windows) != (11, 300) or not np.isfinite(windows).all():
        return None
    signal = merge_windows([normalize_signal(x) for x in windows], range(0, 1650, 150))
    z = resample_poly(postprocess_signal(signal, 30), 5, 1)
    peaks = find_peaks(z, distance=50, prominence=0.6)[0]
    lows = [i + np.argmin(z[i:j]) for i, j in zip(peaks, peaks[1:])]
    rows, templates = [], []
    for left, p, right in zip(lows, peaks[1:], lows[1:]):
        n, peak = right - left, p - left
        if not 50 <= n <= 214 or min(peak, n - peak) < 5:
            continue
        y = z[left:right + 1] - np.linspace(z[left], z[right], n + 1)
        height = y[peak]
        if height < 0.5:
            continue
        y /= height
        rows.append(_pulse(y, peak, height))
        templates.append(np.interp(np.linspace(0, n, 64), np.arange(n + 1), y))
    if len(rows) < 9:
        return None
    x = np.array(rows)
    score = np.mean((templates - np.median(templates, axis=0)) ** 2, axis=1)
    weights = np.exp(-score / max(np.median(score), 1e-12))
    weights /= weights.sum()
    return np.stack([_smooth(x, weights ** p, width) for p in (0.5, 0.75) for width in (2, 2.5, 3)])

def _kernel(a, b):
    d = a.shape[-1]
    dist = cdist(a.reshape(-1, d), b.reshape(-1, d), "sqeuclidean")
    return np.exp(-dist / (2 * d)).reshape(len(a), 6, len(b), 6).mean((1, 3))

def _fit(x, y, alpha):
    mu, sd = x.mean(0), np.maximum(x.std(0), 1e-6)
    train = np.clip((x - mu) / sd, -4, 4)
    center = y.mean(0)
    k = _kernel(train, train) + np.asarray(alpha)[..., None, None] * np.eye(len(x))
    coef = np.linalg.solve(k, np.broadcast_to(y - center, (*k.shape[:-1], 2)))
    return dict(train=train, mu=mu, sd=sd, center=center, coef=coef, alpha=alpha)

def predict(model, x):
    z = np.clip((x - model["mu"]) / model["sd"], -4, 4)
    return model["center"] + _kernel(z, model["train"]) @ model["coef"]

def fit(x, y):
    alphas = np.array([0.0001, 0.001, 0.01, 0.1])
    errors = []
    for i in range(len(x)):
        train = np.arange(len(x)) != i
        model = _fit(x[train], y[train], alphas)
        errors.append(abs(predict(model, x[[i]])[:, 0, 0] - y[i, 0]))
    return _fit(x, y, alphas[np.mean(errors, axis=0).argmin()])

def cross_validate(x, y, folds):
    pred = np.empty_like(y, dtype=float)
    for test in folds:
        train = np.setdiff1d(np.arange(len(x)), test)
        pred[test] = predict(fit(x[train], y[train]), x[test])
    return pred
