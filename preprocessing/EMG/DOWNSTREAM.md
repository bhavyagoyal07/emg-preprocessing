# Downstream EMG features

This is Swastik's downstream stage after Bhavya's causal conditioning. It reads the signed, already conditioned handoff from `run_conditioning.py`; it does not apply a second bandpass.

## Run on the shared sample

From the repository root, with the repository environment installed and the sample in `data/EXO-Project-Data/`:

```bash
python -I -u preprocessing/EMG/run_conditioning.py
python -I -u preprocessing/EMG/run_downstream.py --report-dir reports/emg_flowchart_sample
```

Outputs (arrays, trial CSV, window CSV, and QC JSON) are written under `data/processed/emg_downstream/`, which is ignored by Git. Passing `--report-dir` writes only the lightweight QC JSON and README there (no large derived CSV/binary tables are committed). Session 3 is blocked by the upstream config.

## Stages

1. Full-wave rectify the conditioned EMG, extract a causal 5 Hz Butterworth envelope, and downsample from 2500 Hz to 250 Hz.
2. Causally anti-alias (`order 6`, `0.72 * Nyquist_ds` = `90 Hz` at `250 Hz`) and downsample the signed conditioned EMG for downstream signed features.
3. Locate provisional task-specific rest windows from the cue and following code-8 marker; exclude windows outside the `KEPT` segment, overlapping unlabeled intervals, or overlapping filter settling transients.
4. Normalize each recording/channel by rest median and scaled MAD; clip to ±10 (clipping fraction is recorded in QC JSON).
5. Cut cue-aligned 0–4 s epochs from the continuous arrays.
6. Extract sliding-window features (200 ms windows, 100 ms step): `mav`, `rms`, `iemg`, `var`, `wl` from the normalized envelope, and `zc`, `ssc` from the signed conditioned EMG.

Original trial labels and flags are preserved. Missing samples remain `NaN` across all features (including `zc` and `ssc`), and `settling_mask.npy` is propagated.
