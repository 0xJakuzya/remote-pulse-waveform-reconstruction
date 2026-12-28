import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from models.setup import build_model
from src import config
from src.dataset import RPPGDataset, discover_windows, split_train_val, patient_id
from src.postprocess import process_recordings
from src.utils import bp_errors, bp_features, bp_metrics, hr_metrics

def read_bp(ids):
    with (config.dataset_path / "db.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["patient_id"] in ids]
    db = {row["patient_id"]: row for row in rows}
    if not ids or len(rows) != len(ids) or set(db) != set(ids):
        return db, None
    y = np.array([[db[i]["upper_ap"], db[i]["lower_ap"]] for i in ids], dtype=float)
    if np.isfinite(y).all() and np.all(y[:, 0] > y[:, 1]) and np.all(y[:, 1] > 0):
        return db, y
    return db, None

def video_frames(path):
    from datasets.private import PriveteReader
    from src.augmentor import Augmentor
    from src.preprocess import FaceDetector, extract_faces, fill_missing, resample_recording

    fps = PriveteReader.read_fps(path)
    n = round(fps * 60)
    detector = FaceDetector()
    try:
        frames, _ = extract_faces(path, detector)
    finally:
        detector.close()
    frames = frames[:n + 1]
    if n < 1 or len(frames) < n or np.isfinite(frames).all(axis=(1, 2, 3)).mean() < 0.8:
        return None
    frames, _ = resample_recording(fill_missing(frames), np.zeros(len(frames)), fps)
    windows = np.stack([Augmentor.normalize_rgb(frames[i:i + 300].copy()) for i in range(0, 1501, 150)])
    return torch.from_numpy(windows).permute(0, 1, 4, 2, 3).contiguous()

@torch.inference_mode()
def pressure_features(model, device, video, files=()):
    from src.bp import features

    if files and all(p.exists() for p in files):
        data = RPPGDataset(files)
        frames = torch.stack([x for x, _ in data])
    else:
        frames = video_frames(video)
    if frames is None:
        return None
    windows = torch.cat([model(x.to(device)) for x in frames.split(config.batch_size)])
    return features(windows.cpu().numpy())

def fit_pressure(model, device, path, bounds, digest):
    from src.bp import cross_validate, fit, groups, predict

    ids = [str(i) for i in range(bounds[0], bounds[1] + 1)]
    _, y = read_bp(ids)
    if y is None or len(ids) < 5:
        return None
    data = []
    for i in ids:
        files = [config.processed_path / f"{i}_rgb_{s:05d}.npz" for s in range(0, 1501, 150)]
        x = pressure_features(model, device, config.dataset_path / "video" / f"{i}.avi", files)
        if x is None:
            return None
        data.append(x)
    x = np.stack(data)
    idx = np.arange(len(ids))
    pred = cross_validate(x, y, idx[:, None])
    rng = np.random.default_rng(413)
    repeated = [cross_validate(x, y, np.array_split(rng.permutation(idx), 5)) for _ in range(50)]
    report = dict(ids=ids, units="mmHg", order=["SBP", "DBP"], loso=bp_errors(pred, y), checkpoint=digest,
                  repeated_5fold_mae=np.abs(repeated - y).mean((0, 1)).tolist(), max_error=abs(pred - y).max(0).tolist())
    report["ablation_delta_mae"] = {}
    for name, cols in groups.items():
        reduced = cross_validate(np.delete(x, cols, axis=2), y, idx[:, None])
        report["ablation_delta_mae"][name] = (abs(reduced - y) - abs(pred - y)).mean(0).tolist()
    history = json.loads(path.with_name("history.json").read_text(encoding="utf-8"))
    valid = np.isin(ids, history["validation_ids"])
    if valid.sum() >= 2 and (~valid).sum() >= 2:
        holdout = predict(fit(x[~valid], y[~valid]), x[valid])
        report.update(validation_ids=np.array(ids)[valid].tolist(), validation=bp_errors(holdout, y[valid]))
    weights = fit(x, y)
    report["alpha"] = float(weights["alpha"])
    np.savez(path.with_suffix(".npz"), **weights, checkpoint=digest)
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report

def pressure(model, device, model_path, bounds, video, signal):
    from src.bp import features, predict

    path = model_path.with_name(f"{model_path.stem}_pressure.json")
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if bounds:
        return fit_pressure(model, device, path, bounds, digest)
    with np.load(path.with_suffix(".npz")) as weights:
        if weights["checkpoint"] != digest:
            return None
        x = features(np.load(signal)) if signal else pressure_features(model, device, video)
        if x is None:
            return None
        sbp, dbp = predict(weights, x[None])[0]
        if np.isfinite([sbp, dbp]).all() and sbp > dbp > 0:
            return dict(status="experimental", sbp=round(float(sbp), 1), dbp=round(float(dbp), 1), units="mmHg")

def evaluate_bp(model_path, files, ids, rgb, ppg):
    history = json.loads(model_path.with_name("history.json").read_text(encoding="utf-8"))
    valid_ids = set(history["validation_ids"])
    if "train_ids" in history:
        train_ids = set(history["train_ids"])
    else:
        train, val = split_train_val(files)
        if {patient_id(files[i]) for i in val} != valid_ids:
            raise ValueError("Validation IDs differ from the checkpoint split")
        train_ids = {patient_id(files[i]) for i in train}
    if len(set(ids)) != len(ids) or set(ids) != train_ids | valid_ids or train_ids & valid_ids:
        raise ValueError("BP evaluation requires one recording per subject and the original split")
    if min(len(train_ids), len(valid_ids)) < 2:
        raise ValueError("Insufficient subjects for BP evaluation")
    db, bp = read_bp(ids)
    if bp is None:
        return
    valid = np.array([i in valid_ids for i in ids])
    features = {"hr": rgb[:, :1], "rppg": rgb[:, :7], "contact_ppg": ppg[:, :7],
                "rppg_template": rgb[:, 7:], "contact_template": ppg[:, 7:]}
    if all(db[i]["sex"] in ("F", "M") and float(db[i]["age"] or 0) > 0 for i in ids):
        age_sex = np.array([[float(db[i]["age"]), int(db[i]["sex"] == "M")] for i in ids])
        features["age_sex"] = age_sex
        features["age_sex_rppg"] = np.column_stack((age_sex, rgb[:, :7]))
    report = bp_metrics(features, bp, valid)
    report.update(train_n=len(train_ids), validation_ids=sorted(valid_ids), checkpoint=model_path.name,
                  template="Median of standardized peak-to-peak pulses resampled to 32 points",
                  features=["hr", "rise_ms", "width50_ms", "rise_mad", "width50_mad", "slope_std", "skewness"])
    path = model_path.with_name(f"{model_path.stem}_bp.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    for name, metrics in report["metrics"].items():
        sbp, dbp = metrics["mae"]
        print(f"{name} MAE: SBP {sbp:.2f} | DBP {dbp:.2f} mmHg")
    print("saved validation BP metrics:", path)

def main(model_path, bp=False, fit_bp=None, video=None, signal=None):
    model_path = Path(model_path)
    if config.architecture == "physnet" and model_path.stem in ("physnet", "physnet_rgb"):
        config.physnet_rgb = model_path.stem == "physnet_rgb"
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    model = build_model(config.architecture).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    if fit_bp or video or signal:
        result = None
        if config.architecture == "physnet" and config.physnet_rgb and config.fps == 30 and config.frame_step == 1:
            result = pressure(model, device, model_path, fit_bp, video, signal)
        print(json.dumps(result or {"status": "unavailable"}, allow_nan=False))
        return
    files = discover_windows(config.processed_path)
    if not files:
        print(f"no windows found in {config.processed_path}")
        return

    print(f"eval dataset: {config.dataset} | windows: {len(files)}")

    print(f"model: {config.architecture} | weights: {model_path}")

    loader = DataLoader(RPPGDataset(files), batch_size=config.batch_size, num_workers=config.num_workers, shuffle=False)

    res = []

    with torch.no_grad():
        for frames, ppg in loader:
            frames = frames.to(device, non_blocking=True)
            with torch.autocast("cuda", enabled=bp and device.type == "cuda"):
                preds = model(frames).float().cpu().numpy()
            res.append(preds)

    preds = np.concatenate(res)
    predicts_diff = config.architecture == "physnet" and not config.physnet_rgb
    processed = process_recordings(files, preds, predicts_diff=predicts_diff, return_ids=True)
    if processed is None:
        return
    preds, targets, fps, keys = processed
    if bp:
        ids = [key.rsplit("/", 1)[-1] for key in keys]
        rgb = np.array([bp_features(x, rate) for x, rate in zip(preds, fps)])
        ppg = np.array([bp_features(x, rate) for x, rate in zip(targets, fps)])
        evaluate_bp(model_path, files, ids, rgb, ppg)
        return
    max_shift = np.rint(np.asarray(fps) * config.max_shift_sec).astype(int)
    metrics = hr_metrics(preds, targets, fps, max_shift=max_shift, window_sec=config.window / config.fps, stride_sec=config.stride / config.fps)

    print(f"HR MAE: {metrics['mae']:.2f} BPM | RMSE: {metrics['rmse']:.2f} BPM | corr: {metrics['corr']:.3f} | windows: {metrics['n']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bp", action="store_true", help="Evaluate recording-level BP on the saved validation split")
    mode.add_argument("--fit-bp", type=int, nargs=2, metavar=("FIRST", "LAST"))
    mode.add_argument("--video", type=Path, help="Estimate BP from the first minute of video")
    mode.add_argument("--signal", type=Path, help="Estimate BP from 11 RGB PhysNet windows (.npy)")
    args = parser.parse_args()
    main(args.weights, args.bp, args.fit_bp, args.video, args.signal)
