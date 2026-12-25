r"""Rectify, envelope, segment, normalize, window, and extract EMG features.

Run Bhavya's ``run_conditioning.py`` first. This stage reads its causal signed
conditioned signals and the project tables through ``tools/load_data.py``.

Fixes applied:
- Strictly causal anti-aliasing Butterworth low-pass before decimation (for data-v2 safety).
- Window ZC and SSC are computed on signed conditioned EMG windows, not the normalized envelope.
- feature_values() returns NaN for every feature (including ZC/SSC) when any sample is non-finite.
- Loads and propagates conditioning settling_mask.npy (plus causal envelope/antialias settling).
- Reads expected sampling rate from upstream config.yaml rather than hardcoding 2500 Hz.
- Writes relative repo paths into QC JSON (no machine-specific / Colab paths).
"""
from __future__ import annotations

import argparse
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
from conditioning import (  # noqa: E402
    compute_settling_samples,
    load_config as load_conditioning_config,
    load_emg_manifest_rows,
    load_tables,
)

ENVELOPE_FEATURES = ("mav", "rms", "iemg", "var", "wl")
SIGNED_FEATURES = ("zc", "ssc")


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


def _causal_sos_filter_runs(
    signal: np.ndarray,
    valid: np.ndarray,
    sos: np.ndarray,
    settle_samples: int,
    rectify: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply causal sosfilt per contiguous valid run; NaN stays NaN and settling is flagged."""
    n, n_ch = signal.shape
    y = np.full((n, n_ch), np.nan, dtype=np.float64)
    settling = np.zeros((n, n_ch), dtype=bool)
    zi_unit = ss.sosfilt_zi(sos)
    for ch in range(n_ch):
        for start, stop in finite_runs(valid[:, ch]):
            x = np.asarray(signal[start:stop, ch], dtype=np.float64)
            if not np.isfinite(x).all():
                fail("Non-finite sample inside a valid conditioned EMG span")
            if rectify:
                x = np.abs(x)
            zi = zi_unit * x[0]
            y[start:stop, ch], _ = ss.sosfilt(sos, x, zi=zi)
            settling[start : min(stop, start + settle_samples), ch] = True
    return y, settling


def causal_antialias_decimate(
    signal: np.ndarray,
    valid: np.ndarray,
    fs: float,
    cfg: dict,
    upstream_settling: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Causally anti-alias and decimate signed conditioned EMG (NaN-aware, zero look-ahead)."""
    lp = cfg["envelope"]
    factor = int(lp["downsample_factor"])
    if factor < 1:
        fail(f"downsample_factor must be >= 1, got {factor}")
    if factor == 1:
        settle = np.zeros_like(valid, dtype=bool) if upstream_settling is None else upstream_settling.copy()
        return np.asarray(signal, dtype=np.float64), settle

    fs_ds = fs / factor
    nyq_frac = float(lp.get("antialias_cutoff_nyquist_frac", 0.72))
    cutoff_hz = nyq_frac * (fs_ds / 2.0)
    if not (0 < cutoff_hz < fs_ds / 2.0):
        fail(f"Invalid anti-aliasing cutoff {cutoff_hz} Hz for downsampled Nyquist {fs_ds / 2.0} Hz")
    sos = ss.butter(int(lp.get("antialias_order", 6)), cutoff_hz, btype="lowpass", fs=fs, output="sos")
    settle_n = compute_settling_samples(
        sos,
        fs,
        tol=float(lp.get("settling_tolerance", 0.01)),
        search_s=float(lp.get("settling_search_s", 10.0)),
        response="step",
    )
    y, settle_aa = _causal_sos_filter_runs(signal, valid, sos, settle_n, rectify=False)
    settle = settle_aa if upstream_settling is None else (settle_aa | upstream_settling)
    return y[::factor], settle[::factor]


def causal_envelope(
    signal: np.ndarray,
    valid: np.ndarray,
    fs: float,
    cfg: dict,
    upstream_settling: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Full-wave rectify, causally low-pass each valid span, and decimate without filling gaps."""
    lp = cfg["envelope"]
    factor = int(lp["downsample_factor"])
    if factor < 1:
        fail(f"downsample_factor must be >= 1, got {factor}")
    sos = ss.butter(int(lp["lowpass_order"]), float(lp["lowpass_hz"]), btype="lowpass", fs=fs, output="sos")
    settle_n = compute_settling_samples(
        sos,
        fs,
        tol=float(lp.get("settling_tolerance", 0.01)),
        search_s=float(lp.get("settling_search_s", 10.0)),
        response="step",
    )
    y, settle_env = _causal_sos_filter_runs(signal, valid, sos, settle_n, rectify=bool(lp.get("rectify", True)))
    settle = settle_env if upstream_settling is None else (settle_env | upstream_settling)
    return y[::factor], settle[::factor]


def feature_values(x: np.ndarray, names: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    """Compute time-domain EMG features column-wise; any non-finite column yields NaN for all features."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"feature_values expects 2-D array (time, channels), got shape {x.shape}")
    want = set(names) if names is not None else (set(ENVELOPE_FEATURES) | set(SIGNED_FEATURES))
    n_samples, n_ch = x.shape
    col_ok = np.all(np.isfinite(x), axis=0) if n_samples > 0 else np.zeros(n_ch, dtype=bool)
    out: dict[str, np.ndarray] = {}

    def _masked(vals: np.ndarray) -> np.ndarray:
        res = np.asarray(vals, dtype=np.float64)
        res[~col_ok] = np.nan
        return res

    if n_samples == 0:
        for k in want:
            out[k] = np.full(n_ch, np.nan, dtype=np.float64)
        return out

    # Replace invalid columns with 0 locally only to avoid RuntimeWarning; masked back to NaN via _masked()
    xc = np.where(col_ok[None, :], x, 0.0)
    d = np.diff(xc, axis=0) if n_samples >= 2 else np.zeros((0, n_ch), dtype=np.float64)
    thr = 0.01 * np.std(xc, axis=0)

    if "mav" in want:
        out["mav"] = _masked(np.mean(np.abs(xc), axis=0))
    if "rms" in want:
        out["rms"] = _masked(np.sqrt(np.mean(xc * xc, axis=0)))
    if "iemg" in want:
        out["iemg"] = _masked(np.sum(np.abs(xc), axis=0))
    if "var" in want:
        out["var"] = _masked(np.var(xc, axis=0))
    if "wl" in want:
        out["wl"] = _masked(np.sum(np.abs(d), axis=0)) if n_samples >= 2 else np.full(n_ch, np.nan)
    if "zc" in want:
        out["zc"] = (
            _masked(np.sum((xc[:-1] * xc[1:] < 0) & (np.abs(xc[:-1] - xc[1:]) > thr), axis=0))
            if n_samples >= 2
            else np.full(n_ch, np.nan)
        )
    if "ssc" in want:
        out["ssc"] = (
            _masked(np.sum((d[:-1] * d[1:] < 0) & (np.abs(d[:-1]) > thr) & (np.abs(d[1:]) > thr), axis=0))
            if n_samples >= 3
            else np.full(n_ch, np.nan)
        )
    return out


def add_features(row: dict, values: dict[str, np.ndarray]) -> None:
    for name, vals in values.items():
        for ch, value in enumerate(vals, 1):
            row[f"{name}_EMG_{ch}"] = float(value)


def table_records(df: pd.DataFrame, recording_id: str) -> list[dict]:
    return df.loc[df["recording_id"] == recording_id].to_dict(orient="records")


def _relpath_str(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def process_recording(
    row: dict,
    tables: dict,
    cfg: dict,
    conditioned_root: Path,
    out_root: Path,
    expected_fs_hz: float,
    expected_units: str = "uV",
):
    rid = row["recording_id"]
    src = conditioned_root / rid
    for name in ("signal.npy", "valid.npy", "settling_mask.npy", "markers.npz", "metadata.json"):
        if not (src / name).is_file():
            fail(f"{rid}: missing conditioned handoff file {src / name}; run run_conditioning.py first")
    metadata = json.loads((src / "metadata.json").read_text(encoding="utf-8"))
    signal = np.load(src / "signal.npy", mmap_mode="r", allow_pickle=False)
    valid = np.load(src / "valid.npy", mmap_mode="r", allow_pickle=False)
    settling_in = np.load(src / "settling_mask.npy", mmap_mode="r", allow_pickle=False)

    if signal.shape != valid.shape or valid.dtype != np.bool_ or not np.array_equal(np.isnan(signal), ~valid):
        fail(f"{rid}: conditioned signal and validity mask disagree")
    if settling_in.shape != valid.shape or settling_in.dtype != np.bool_:
        fail(f"{rid}: settling_mask.npy shape/dtype mismatch")
    fs = float(metadata["fs"])
    if fs <= 0 or fs != float(expected_fs_hz):
        fail(f"{rid}: expected {expected_fs_hz:g} Hz conditioned handoff, got {metadata.get('fs')}")
    if metadata.get("units") != expected_units:
        fail(f"{rid}: expected units {expected_units!r}, got {metadata.get('units')!r}")
    if metadata.get("applied_parameters", {}).get("emg_ref_subtracted") is not False:
        fail(f"{rid}: unexpected emg_ref_subtracted flag in metadata.json")

    channels = list(metadata["channels"])
    muscle = [channels.index(f"EMG_{i}") for i in range(1, 7)]
    factor = int(cfg["envelope"]["downsample_factor"])
    fs_ds = fs / factor

    sig_m = np.asarray(signal[:, muscle], dtype=np.float64)
    val_m = np.asarray(valid[:, muscle], dtype=bool)
    set_m = np.asarray(settling_in[:, muscle], dtype=bool)

    # Strictly causal anti-aliased decimation of signed conditioned EMG + causal rectified envelope.
    # No second bandpass is applied to the conditioned EMG.
    bp_ds_f64, bp_settle_ds = causal_antialias_decimate(sig_m, val_m, fs, cfg, upstream_settling=set_m)
    env_ds, env_settle_ds = causal_envelope(sig_m, val_m, fs, cfg, upstream_settling=set_m)
    bp_ds = bp_ds_f64.astype(np.float32)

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
        elif env_settle_ds[start_ds:end_ds].any():
            reason = "overlaps_settling_transient"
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
    clip_val = float(cfg["normalization"]["clip"])
    env_norm = np.clip((env_ds - center) / scale, -clip_val, clip_val)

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
    epochs_settle = np.zeros((len(trials), epoch_len, 6), dtype=bool)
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
            epochs_settle[i, dst] = bp_settle_ds[a:b] | env_settle_ds[a:b]
        trial_row = dict(trial)
        trial_row["epoch_clipped_by_pipeline"] = bool(clipped)
        trial_row["rest_valid"] = bool(rest_info[i][2])
        trial_row["rest_invalid_reason"] = rest_info[i][3]
        add_features(trial_row, feature_values(epochs_cond[i].astype(np.float64)))
        trial_rows.append(trial_row)

        for wi, wstart in enumerate(range(0, epoch_len - win_len + 1, win_step)):
            wstop = wstart + win_len
            env_win = epochs_env[i, wstart:wstop].astype(np.float64)
            cond_win = epochs_cond[i, wstart:wstop].astype(np.float64)
            if (
                not np.isfinite(env_win).all()
                or not np.isfinite(cond_win).all()
                or epochs_settle[i, wstart:wstop].any()
            ):
                continue
            feature_row = dict(trial)
            feature_row.update({
                "window_index": wi,
                "window_start_s": float(e_cfg["start_s"]) + wstart / fs_ds,
                "window_end_s": float(e_cfg["start_s"]) + wstop / fs_ds,
                "window_samples": win_len,
            })
            # Envelope amplitude/energy features come from the normalized envelope;
            # ZC and SSC are computed on the signed conditioned EMG window.
            add_features(feature_row, feature_values(env_win, names=ENVELOPE_FEATURES))
            add_features(feature_row, feature_values(cond_win, names=SIGNED_FEATURES))
            window_rows.append(feature_row)

    npz_path = out_dir / f"{rid}_emg_epochs.npz"
    np.savez_compressed(
        npz_path,
        epochs_conditioned_uv=epochs_cond,
        epochs_envelope_norm=epochs_env,
        epochs_settling=epochs_settle,
        fs_downsampled=fs_ds,
        channels=np.asarray([f"EMG_{i}" for i in range(1, 7)]),
        trial_ids=np.asarray([str(t["trial_id"]) for t in trials]),
        class_ids=np.asarray([int(t["class_id"]) for t in trials]),
        rest_center_uv=center,
        rest_scale_uv=scale,
    )
    finite_env = epochs_env[np.isfinite(epochs_env)]
    clipped_frac = float((np.abs(finite_env) >= clip_val - 1e-6).mean()) if finite_env.size else 0.0
    qc = {
        "recording_id": rid,
        "n_trials_in": len(trials),
        "n_trials_out": len(trial_rows),
        "n_sliding_windows": len(window_rows),
        "n_rest_valid": int(sum(ok for _, _, ok, _ in rest_info)),
        "normalization_source": norm_source,
        "envelope_clip_fraction": round(clipped_frac, 6),
        "missing_fraction_muscle": float((~val_m).mean()),
        "settling_samples_overlap_in_epochs": int(epochs_settle.sum()),
        "conditioned_signal_sha256": metadata["sha256"]["signal"],
        "epoch_file": _relpath_str(npz_path),
        "epoch_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
    }
    return trial_rows, window_rows, qc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(HERE / "downstream_config.yaml"))
    parser.add_argument("--conditioning-config", default=str(HERE / "config.yaml"))
    parser.add_argument("--report-dir", default=None, help="Optional folder to write QC JSON summary")
    args = parser.parse_args()
    cfg = load_downstream_config(Path(args.config))
    upstream = load_conditioning_config(args.conditioning_config)
    expected_fs_hz = float(upstream["data_constraints"]["expected_fs_hz"])
    expected_units = str(upstream["data_constraints"]["units"])
    data_root = REPO_ROOT / cfg["paths"]["data_root"]
    conditioned_root = REPO_ROOT / cfg["paths"]["conditioned_root"]
    out_root = REPO_ROOT / cfg["paths"]["output_root"]
    tables = load_tables(data_root)
    manifest = load_emg_manifest_rows(data_root, upstream)

    all_trials, all_windows, qcs = [], [], []
    for row in manifest:
        trial_rows, window_rows, qc = process_recording(
            row, tables, cfg, conditioned_root, out_root, expected_fs_hz, expected_units
        )
        all_trials.extend(trial_rows)
        all_windows.extend(window_rows)
        qcs.append(qc)
        print(
            f"{qc['recording_id']}: trials={qc['n_trials_out']}, "
            f"windows={qc['n_sliding_windows']}, rest={qc['n_rest_valid']}, "
            f"clip={qc['envelope_clip_fraction']*100:.2f}%"
        )

    trial_df = pd.DataFrame(all_trials)
    window_df = pd.DataFrame(all_windows)
    (out_root / "emg_trial_features.csv").parent.mkdir(parents=True, exist_ok=True)
    trial_df.to_csv(out_root / "emg_trial_features.csv", index=False)
    window_df.to_csv(out_root / "emg_window_features.csv", index=False)
    (out_root / "emg_downstream_qc.json").write_text(json.dumps(qcs, indent=2), encoding="utf-8")

    if args.report_dir:
        report_dir = REPO_ROOT / args.report_dir
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "emg_downstream_qc.json").write_text(json.dumps(qcs, indent=2), encoding="utf-8")
        (report_dir / "README.md").write_text(
            "# Downstream EMG QC summary\n\n"
            "Summary QC JSON generated from the seven EMG recordings in the shared data-v1 sample using "
            "`preprocessing/EMG/run_conditioning.py` and `preprocessing/EMG/run_downstream.py`. "
            "Large derived arrays and CSV tables are kept under the git-ignored `data/processed/emg_downstream/`.\n",
            encoding="utf-8",
        )
    print(f"Wrote {len(all_trials)} trials and {len(all_windows)} windows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
