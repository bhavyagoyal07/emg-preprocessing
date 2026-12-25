# Downstream EMG features

This is Swastik's flow-chart stage after Bhavya's causal conditioning. It reads the signed, already conditioned handoff from `run_conditioning.py`; it does not apply a second bandpass.

## Run on the shared sample

From the repository root, with the repository environment installed and the sample in `data/EXO-Project-Data/`:

```bash
python -I -u preprocessing/EMG/run_conditioning.py
python -I -u preprocessing/EMG/run_downstream.py --report-dir reports/emg_flowchart_sample
```

For the full development cache, omit `--report-dir`. Outputs are written under `data/processed/emg_downstream/`, which is ignored by Git. Session 3 is blocked by the upstream config.

## Flow-chart stages

1. Full-wave rectify the conditioned EMG and extract a causal 5 Hz Butterworth envelope.
2. Downsample from 2500 Hz to 250 Hz.
3. Use the cue and following code-8 marker to locate provisional task-specific rest windows. Rest samples outside the KEPT segment or overlapping unlabeled intervals are excluded.
4. Normalize each recording/channel by rest median and scaled MAD; clip to ±10. The fallback is flagged in QC if no rest window is usable.
5. Cut cue-aligned 0–4 s epochs from the continuous arrays.
6. Extract MAV, RMS, IEMG, variance, waveform length, zero crossings, and slope sign changes from 200 ms windows stepped every 100 ms on the normalized envelope.

The original trial labels and flags are preserved. Missing samples stay masked; incomplete windows are omitted from the window table while their trials remain in the trial table.

## Sample output

`reports/emg_flowchart_sample/` contains features from seven data-v1 EMG recordings: 1,250 trial rows and 48,750 window rows. Raw recordings are not included. `emg_window_features.csv.gz` is the model-ready feature table; the trial table and QC JSON are provided alongside it.

The dataset README still marks raw-versus-rectified interpretation and final rest/filter settings as provisional pending RawData confirmation. The underlying dataset is Jeong et al. 2020, [GigaDB DOI 10.5524/100788](https://doi.org/10.5524/100788). GigaDB's [terms of use](https://gigadb.org/term) state that associated article datasets are CC0 unless a dataset states otherwise.
