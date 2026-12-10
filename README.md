# PulseTrace — Remote Pulse Waveform Reconstruction

PulseTrace uses deep learning to reconstruct the pulse waveform from subtle color changes in facial RGB video. It estimates heart rate without contact and evaluates waveform accuracy against synchronized reference PPG.

## Methodology

A PhysNet-based neural network is used to reconstruct remote photoplethysmography (rPPG) signals from facial videos. Face regions are detected, cropped to 72 × 72 pixels, and converted into normalized frame differences to emphasize subtle temporal changes associated with blood volume variations.

Videos are processed at 30 FPS using 10-second temporal windows with 50% overlap. PhysNet predicts differential pulse signals, which are averaged across overlapping windows and cumulatively integrated to reconstruct continuous rPPG waveforms.

The pipeline also supports RhythmFormer, which takes 72 × 72 RGB face crops as input and directly predicts the rPPG waveform for each window.

The reconstructed and reference PPG signals undergo identical postprocessing, including detrending, second-order Butterworth band-pass filtering (0.5–10 Hz), and standardization.

## Training and Evaluation

The model is initially trained on UBFC-rPPG and subsequently fine-tuned on MCD-rPPG. Final evaluation is performed on an independent private dataset that was not used during training.

Model performance is assessed using three metrics:

- **Pearson correlation (r):** Measures the similarity between reconstructed rPPG waveforms and reference PPG signals after temporal alignment (±0.33 seconds).
- **Mean Absolute Error (MAE):** Measures the average absolute error in recording-level heart rate estimation.
- **Root Mean Squared Error (RMSE):** Measures the magnitude of heart rate estimation errors, penalizing larger deviations.

Heart rate is estimated independently for each recording using spectral analysis within the 0.7–3.0 Hz frequency range (42–180 BPM).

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
python -m src.evaluate "result/<run>/rhythmformer.pth"
```

Use `physnet.pth` for PhysNet. Evaluation reports waveform correlation and heart-rate error per recording, summarized as MAE and RMSE.
