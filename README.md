# PulseTrace — Remote Pulse Waveform Reconstruction

PulseTrace uses deep learning to reconstruct the pulse waveform from subtle color changes in facial RGB video. It estimates heart rate without contact and evaluates waveform accuracy against synchronized reference PPG.

## Methodology

A PhysNet-based neural network is used to reconstruct remote photoplethysmography (rPPG) signals from facial videos. Face regions are detected, cropped to 72 × 72 pixels, and converted into normalized frame differences to emphasize subtle temporal changes associated with blood volume variations.

Videos are processed at 30 FPS using 10-second temporal windows with 50% overlap. PhysNet predicts differential pulse signals, which are averaged across overlapping windows and cumulatively integrated to reconstruct continuous rPPG waveforms.

The reconstructed and reference PPG signals undergo identical postprocessing, including detrending, second-order Butterworth band-pass filtering (0.5–10 Hz), and standardization.

## Training and Evaluation

The model is initially trained on UBFC-rPPG and subsequently fine-tuned on MCD-rPPG. Final evaluation is performed on an independent private dataset that was not used during training.

Model performance is assessed using three metrics:

- **Pearson correlation (r):** Measures the similarity between reconstructed rPPG waveforms and reference PPG signals after temporal alignment (±0.33 seconds).
- **Mean Absolute Error (MAE):** Measures the average absolute error in recording-level heart rate estimation.
- **Root Mean Squared Error (RMSE):** Measures the magnitude of heart rate estimation errors, penalizing larger deviations.

Heart rate is estimated independently for each recording using spectral analysis within the 0.7–3.0 Hz frequency range (42–180 BPM).

## Results on the Private Test Dataset

The fine-tuned model was evaluated on 12 independent recordings.

| Evaluation metric | Result |
|---|---:|
| Mean Pearson correlation | **0.87** |
| HR MAE | **1.13 BPM** |
| HR RMSE | **1.724 BPM** |
| Number of recordings | **21** |

The results demonstrate strong agreement between reconstructed and reference PPG waveforms, alongside low heart rate estimation errors on the independent test dataset.
