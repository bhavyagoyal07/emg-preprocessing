"""Rectify, envelope, segment, normalize, window, and extract EMG features.

Run Bhavya's ``run_conditioning.py`` first. This stage reads its causal signed
conditioned signals and the project tables through ``tools/load_data.py``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal as ss
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from conditioning import load_config as load_conditioning_config  # noqa: E402
from conditioning import load_emg_manifest_rows, load_tables  # noqa: E402


def fail(message: str) -> None:
    raise SystemExit(f"ERROR: {message}")


def load_downstream_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        fail(f"Invalid downstream config: {path}")
    return cfg


def finite_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, np.asarray(mask, dtype=np.int8), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def causal_envelope(signal: np.ndarray, valid: np.ndarray, fs: float, cfg: dict) -> np.ndarray:
    """Full-wave rectify and low-pass each valid span without filling gaps."""
    lp = cfg["envelope"]
    sos = ss.butter(int(lp["lowpass_order"]), float(lp["lowpass_hz"]), btype="lowpass", fs=fs, output="sos")
    n, n_ch = signal.shape
    env_ds = np.full((int(np.ceil(n / int(lp["downsample_factor"]))), n_ch), np.nan, dtype=np.float64)
    factor = int(lp["downsample_factor"])
    for ch in range(n_ch):
        y = np.full(n, np.nan, dtype=np.float64)
        for start, stop in finite_runs(valid[:, ch]):
            x = np.abs(np.asarray(signal[start:stop, ch], dtype=np.float64))
            if not np.isfinite(x).all():
                fail("Non-finite sample inside a valid conditioned EMG span")
            zi = ss.sosfilt_zi(sos) * x[0]
            y[start:stop], _ = ss.sosfilt(sos, x, zi=zi)
        env_ds[:, ch] = y[::factor]
    return env_ds


def feature_values(x: np.ndarray) -> dict[str, np.ndarray]:
    d = np.diff(x, axis=0)
    thr = 0.01 * np.std(x, axis=0)
    return {
        "mav": np.mean(np.abs(x), axis=0),
        "rms": np.sqrt(np.mean(x * x, axis=0)),
        "iemg": np.sum(np.abs(x), axis=0),
        "var": np.var(x, axis=0),
        "wl": np.sum(np.abs(d), axis=0),
        "zc": np.sum((x[:-1] * x[1:] < 0) & (np.abs(x[:-1] - x[1:]) > thr), axis=0),
        "ssc": np.sum((d[:-1] * d[1:] < 0) & (np.abs(d[:-1]) > thr) & (np.abs(d[1:]) > thr), axis=0),
    }


def add_features(row: dict, values: dict[str, np.ndarray]) -> None:
    for name, vals in values.items():
        for ch, value in enumerate(vals, 1):
            row[f"{name}_EMG_{ch}"] = float(value)


def table_records(df: pd.DataFrame, recording_id: str) -> list[dict]:
    return df.loc[df["recording_id"] == recording_id].to_dict(orient="records")


def process_recording(row: dict, tables: dict, cfg: dict, conditioned_root: Path, out_root: Path):
    rid = row["recording_id"]
    src = conditioned_root / rid
    for name in ("signal.npy", "valid.npy", "markers.npz", "metadata.json"):
        if not (src / name).is_file():
            fail(f"{rid}: missing conditioned handoff file {src / name}; run run_conditioning.py first")
    metadata = json.loads((src / "metadata.json").read_text(encoding="utf-8"))
    signal = np.load(src / "signal.npy", mmap_mode="r", allow_pickle=False)
    valid = np.load(src / "valid.npy", mmap_mode="r", allow_pickle=False)
    if signal.shape != valid.shape or valid.dtype != np.bool_ or not np.array_equal(np.isnan(signal), ~valid):
        fail(f"{rid}: conditioned signal and validity mask disagree")
    if float(metadata["fs"]) <= 0 or int(round(float(metadata["fs"]))) != 2500:
        fail(f"{rid}: expected 2500 Hz conditioned handoff, got {metadata.get('fs')}")
    channels = list(metadata["channels"])
    muscle = [channels.index(f"EMG_{i}") for i in range(1, 7)]
    fs = float(metadata["fs"])
    factor = int(cfg["envelope"]["downsample_factor"])
    fs_ds = fs / factor

    # The upstream conditioning output is already causally bandpassed. Do not filter it again.
    bp_ds = np.asarray(signal[::factor, muscle], dtype=np.float32)
    env_ds = causal_envelope(signal[:, muscle], valid[:, muscle], fs, cfg)

    markers = np.load(src / "markers.npz", allow_pickle=False)
    code8 = sorted(int(p) - 1 for p, toe in zip(markers["pos_orig"], markers["toe"]) if int(toe) == 8)
    trials = sorted(table_records(tables["trials"], rid), key=lambda t: int(t["cue_sample_orig"]))
    segment_rows = [s for s in table_records(tables["segments"], rid) if s["status"] == "KEPT"]
    if len(segment_rows) != 1:
        fail(f"{rid}: expected exactly one KEPT segment, got {len(segment_rows)}")
    seg = segment_rows[0]
    unlabeled = table_records(tables["unlabeled_intervals"], rid)
    unlabeled_bounds = [(float(u["start_sample_250"]), float(u["end_sample_250"])) for u in unlabeled]

    rest_info = []
    for trial in trials:
        cue = int(trial["cue_sample_orig"]) - 1
        stop = next((p for p in code8 if p > cue), None)
        if stop is None:
            rest_info.append((None, None, False, "no_code8_marker"))
            continue
        offset = cfg["normalization"]["rest_windows_s"].get(trial["task"])
        if offset is None:
            fail(f"Unknown task {trial['task']!r} in rest window config")
        start_ds = int(round((stop / fs + float(offset[0])) * fs_ds))
        end_ds = int(round((stop / fs + float(offset[1])) * fs_ds))
        seg_start = int(round(float(seg["start_s"]) * fs_ds))
        seg_end = int(round(float(seg["end_s"]) * fs_ds))
        reason = ""
        if start_ds < seg_start or end_ds > seg_end or end_ds > len(env_ds):
            reason = "outside_kept_segment"
        elif any(start_ds < u_end and end_ds > u_start for u_start, u_end in unlabeled_bounds):
            reason = "overlaps_unlabeled_interval"
        rest_info.append((start_ds, end_ds, not reason, reason))

    rest = [env_ds[s:e] for s, e, ok, _ in rest_info if ok]
    if rest:
        pooled = np.concatenate(rest, axis=0)
        center = np.nanmedian(pooled, axis=0)
        mad = np.nanmedian(np.abs(pooled - center), axis=0)
        scale = np.where(mad > 0, 1.4826 * mad, np.nanstd(pooled, axis=0))
        norm_source = f"rest_windows n={len(rest)}"
    else:
        center = np.nanmedian(env_ds, axis=0)
        scale = np.nanstd(env_ds, axis=0)
        norm_source = "fallback_whole_recording_no_valid_rest"
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    env_norm = np.clip((env_ds - center) / scale, -float(cfg["normalization"]["clip"]), float(cfg["normalization"]["clip"]))

    e_cfg = cfg["epochs"]
    epoch_len = int(round((float(e_cfg["end_s"]) - float(e_cfg["start_s"])) * fs_ds))
    if epoch_len <= 0:
        fail("Invalid epoch duration")
    win_len = int(round(float(cfg["sliding_window"]["length_s"]) * fs_ds))
    win_step = int(round(float(cfg["sliding_window"]["step_s"]) * fs_ds))
    if win_len <= 0 or win_step <= 0:
        fail("Sliding window length and step must be positive")

    out_dir = out_root / rid
    out_dir.mkdir(parents=True, exist_ok=True)
    trial_rows, window_rows = [], []
    epochs_cond = np.full((len(trials), epoch_len, 6), np.nan, dtype=np.float32)
    epochs_env = np.full_like(epochs_cond, np.nan)
    for i, trial in enumerate(trials):
        cue = int(trial["cue_sample_orig"]) - 1
        start = int(round((cue / fs + float(e_cfg["start_s"])) * fs_ds))
        stop = start + epoch_len
        a, b = max(0, start), min(len(bp_ds), stop)
        clipped = start < 0 or stop > len(bp_ds)
        if b > a:
            dst = slice(a - start, a - start + b - a)
            epochs_cond[i, dst] = bp_ds[a:b]
            epochs_env[i, dst] = env_norm[a:b]
        trial_row = dict(trial)
        trial_row["epoch_clipped_by_pipeline"] = bool(clipped)
        trial_row["rest_valid"] = bool(rest_info[i][2])
        trial_row["rest_invalid_reason"] = rest_info[i][3]
        add_features(trial_row, feature_values(epochs_cond[i].astype(np.float64)))
        trial_rows.append(trial_row)

        for wi, wstart in enumerate(range(0, epoch_len - win_len + 1, win_step)):
            wstop = wstart + win_len
            window = epochs_env[i, wstart:wstop].astype(np.float64)
            if not np.isfinite(window).all():
                continue
            feature_row = dict(trial)
            feature_row.update({
                "window_index": wi,
                "window_start_s": float(e_cfg["start_s"]) + wstart / fs_ds,
                "window_end_s": float(e_cfg["start_s"]) + wstop / fs_ds,
                "window_samples": win_len,
            })
            add_features(feature_row, feature_values(window))
            window_rows.append(feature_row)

    npz_path = out_dir / f"{rid}_emg_epochs.npz"
    np.savez_compressed(
        npz_path,
        epochs_conditioned_uv=epochs_cond,
        epochs_envelope_norm=epochs_env,
        fs_downsampled=fs_ds,
        channels=np.asarray([f"EMG_{i}" for i in range(1, 7)]),
        trial_ids=np.asarray([str(t["trial_id"]) for t in trials]),
        class_ids=np.asarray([int(t["class_id"]) for t in trials]),
        rest_center_uv=center,
        rest_scale_uv=scale,
    )
    qc = {
        "recording_id": rid,
        "n_trials_in": len(trials),
        "n_trials_out": len(trial_rows),
        "n_sliding_windows": len(window_rows),
        "n_rest_valid": int(sum(ok for _, _, ok, _ in rest_info)),
        "normalization_source": norm_source,
        "missing_fraction_muscle": float((~valid[:, muscle]).mean()),
        "conditioned_signal_sha256": metadata["sha256"]["signal"],
        "epoch_file": str(npz_path),
        "epoch_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
    }
    return trial_rows, window_rows, qc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(HERE / "downstream_config.yaml"))
    parser.add_argument("--conditioning-config", default=str(HERE / "config.yaml"))
    parser.add_argument("--report-dir", default=None, help="Optional tracked sample report output folder")
    args = parser.parse_args()
    cfg = load_downstream_config(Path(args.config))
    upstream = load_conditioning_config(args.conditioning_config)
    data_root = REPO_ROOT / cfg["paths"]["data_root"]
    conditioned_root = REPO_ROOT / cfg["paths"]["conditioned_root"]
    out_root = REPO_ROOT / cfg["paths"]["output_root"]
    tables = load_tables(data_root)
    manifest = load_emg_manifest_rows(data_root, upstream)

    all_trials, all_windows, qcs = [], [], []
    for row in manifest:
        trial_rows, window_rows, qc = process_recording(row, tables, cfg, conditioned_root, out_root)
        all_trials.extend(trial_rows)
        all_windows.extend(window_rows)
        qcs.append(qc)
        print(f"{qc['recording_id']}: trials={qc['n_trials_out']}, windows={qc['n_sliding_windows']}, rest={qc['n_rest_valid']}")

    trial_df = pd.DataFrame(all_trials)
    window_df = pd.DataFrame(all_windows)
    (out_root / "emg_trial_features.csv").parent.mkdir(parents=True, exist_ok=True)
    trial_df.to_csv(out_root / "emg_trial_features.csv", index=False)
    window_df.to_csv(out_root / "emg_window_features.csv", index=False)
    (out_root / "emg_downstream_qc.json").write_text(json.dumps(qcs, indent=2), encoding="utf-8")

    if args.report_dir:
        report_dir = REPO_ROOT / args.report_dir
        report_dir.mkdir(parents=True, exist_ok=True)
        trial_df.to_csv(report_dir / "emg_trial_features.csv", index=False)
        window_df.to_csv(report_dir / "emg_window_features.csv.gz", index=False, compression="gzip")
        (report_dir / "emg_downstream_qc.json").write_text(json.dumps(qcs, indent=2), encoding="utf-8")
        (report_dir / "README.md").write_text(
            "# Flow-chart EMG sample outputs\n\n"
            "Outputs were generated from the seven EMG recordings in the shared data-v1 sample, using the existing "
            "causal conditioned handoff and the official repository loader. Raw recordings are not included.\n\n"
            "`emg_window_features.csv.gz` contains labeled 200 ms feature windows with 100 ms steps from normalized "
            "causal envelopes. `emg_trial_features.csv` contains one feature row per trial. `emg_downstream_qc.json` "
            "records counts and normalization coverage. The 20–45 Hz conditioning filter and rest settings remain "
            "provisional pending RawData confirmation.\n",
            encoding="utf-8",
        )
    print(f"Wrote {len(all_trials)} trials and {len(all_windows)} windows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
