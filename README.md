# Remote Pulse Waveform Reconstruction

PulseTrace uses deep learning to reconstruct the pulse waveform from subtle color changes in facial RGB video. It estimates heart rate without contact and evaluates waveform accuracy against synchronized reference PPG.

## Methodology

PhysNet reconstructs the remote photoplethysmography (rPPG) waveform from 72 × 72 RGB face crops. The data loader standardizes each window using one mean and standard deviation across all frames, pixels and channels.

Videos are processed at 30 FPS using 10-second windows with 50% overlap. PhysNet predicts the PPG waveform directly. Overlapping predictions are averaged.

The pipeline also supports RhythmFormer, which takes 72 × 72 RGB face crops as input and directly predicts the rPPG waveform for each window.

The reconstructed and reference PPG signals undergo identical postprocessing, including detrending, second-order Butterworth band-pass filtering (0.5–10 Hz), and standardization.

## Training and Evaluation

Training uses a shift-tolerant negative Pearson loss and a subject-level validation split. The checkpoint with the highest mean validation waveform correlation is saved.

Model performance is assessed using three metrics:

- **Pearson correlation (r):** Measures the similarity between reconstructed rPPG waveforms and reference PPG signals after temporal alignment (±0.33 seconds).
- **Mean Absolute Error (MAE):** Measures the average absolute error in window-level heart rate estimation.
- **Root Mean Squared Error (RMSE):** Measures the magnitude of heart rate estimation errors, penalizing larger deviations.

Heart rate is estimated in each 10-second window using spectral analysis within the 0.7–3.0 Hz frequency range (42–180 BPM).

## Usage

In [src/config.py](src/config.py), set `architecture` to `physnet` or `rhythmformer`. Set `dataset` to `ubfc`, `mcd`, or `privete` (private recordings), and point `dataset_path` to the source data. Use a separate `processed_dirs` entry for each model and a separate directory for each dataset. For MCD, set `cameras = None` to use all supported cameras.

Run from the project root:

```bash
python -m pip install -r requirements.txt
python -m src.preprocess
python -m src.train
```

Training saves the best validation checkpoint in `result/<run>/`. To test on held-out recordings, preprocess them in a separate directory and evaluate the matching checkpoint:

```bash
python -m src.evaluate "result/<run>/physnet_rgb.pth"
```

Keep the checkpoint filenames intact. The evaluator selects standardized RGB and direct PPG for `physnet_rgb.pth`, or normalized frame differences and cumulative integration for legacy `physnet.pth`. Set `physnet_rgb = False` for legacy training. RGB windows use the `_rgb_` filename marker and can coexist with the legacy cache.
