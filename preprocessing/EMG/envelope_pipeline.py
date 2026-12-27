r"""End-to-end EMG preprocessing pipeline (Requirements 1-10).

Stages (on continuous recordings, before any trial slicing):
  1. Load via tools/load_data.py (validate fs, channels, units, masks, session != 3).
  2. Causal high-pass filtering (20 Hz Butterworth order 4 via scipy.signal.sosfilt; no mean subtraction).
  3. Causal artifact marking (separate bool artifact_mask; identical ME/MI rules; never alters signal/valid).
  4. Mandatory full-wave rectification of EMG_1..EMG_6 only (EMG_ref excluded from muscle activation).
  5. Causal 5 Hz Butterworth low-pass envelope extraction with streaming filter-state support & delay logging.
  6. Subject x muscle resting-level estimation from valid session 1-2 rest windows only (saved & reused).
  7. Unified ME/MI muscle activity detection (ME onset time; MI 'arm_moved' flag; 'insufficient_data' distinct).
  8. Downsampling 2500 Hz -> 250 Hz via preprocessing/to_250hz.py (linear-phase 441-tap FIR, 88 ms look-ahead).
  9. Complete save + strict output validation.

Usage:
    .\.venv\Scripts\python.exe -I -u preprocessing/EMG/envelope_pipeline.py [--config preprocessing/EMG/config.yaml]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.signal as ss

HERE = Path(__file__).resolve().parent
PREPROC_DIR = HERE.parent
REPO_ROOT = HERE.parents[1]
for _p in (str(HERE), str(PREPROC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from conditioning import (  # noqa: E402
    ConditioningError,
    array_sha256,
    causal_sosfilt_stream_step,
    check_session_allowed,
    compute_group_delay_ms,
    compute_settling_samples,
    condition_recording,
    config_hash,
    detect_artifacts,
    finite_runs,
    load_config,
    load_emg_manifest_rows,
    load_emg_recording,
    load_tables,
    session_from_recording_id,
    subject_from_recording_id,
)
from to_250hz import (  # noqa: E402
    DECIM,
    FS_IN,
    FS_OUT,
    HALF,
    H_SHA256,
    LOOKAHEAD_MS,
    N_EDGE_OUT,
    PADTYPE,
    out_length,
    to_250hz,
)


def _muscle_indices(channels: tuple[str, ...], cfg: dict[str, Any]) -> list[int]:
    muscles = list(cfg["data_constraints"]["muscle_channels"])
    ref = cfg["data_constraints"]["reference_channel"]
    if ref in muscles:
        raise ConditioningError(f"Reference channel {ref!r} must not appear in muscle_channels")
    return [channels.index(ch) for ch in muscles]


def design_envelope_sos(cfg: dict[str, Any], fs: float) -> tuple[np.ndarray, int, dict[str, float]]:
    env = cfg["envelope"]
    if env.get("rectify") is not True:
        raise ConditioningError("Mandatory full-wave rectification disabled in config.")
    sos = ss.butter(int(env["lowpass_order"]), float(env["lowpass_hz"]), btype="lowpass", fs=fs, output="sos")
    settle_n = compute_settling_samples(
        sos,
        fs,
        tol=float(env.get("settling_tolerance", 0.01)),
        search_s=float(env.get("settling_search_s", 10.0)),
        response="step",
    )
    gd_ms = compute_group_delay_ms(sos, env.get("group_delay_eval_hz", [0.5, 1.0, 2.0, 5.0]), fs)
    return sos.astype(np.float64), settle_n, gd_ms


def extract_rectified_envelope(
    signal_hp: np.ndarray,
    valid: np.ndarray,
    fs: float,
    cfg: dict[str, Any],
    upstream_settling: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Mandatory abs() rectification + causal 5 Hz Butterworth envelope per contiguous valid run."""
    if cfg["envelope"].get("rectify") is not True:
        raise ConditioningError("Mandatory full-wave rectification must be enabled (envelope.rectify=true).")
    sos, settle_n, gd_ms = design_envelope_sos(cfg, fs)
    T, C = signal_hp.shape
    env = np.full((T, C), np.nan, dtype=np.float64)
    settling = np.zeros((T, C), dtype=bool)
    for ci in range(C):
        for s0, s1 in finite_runs(valid[:, ci]):
            seg = np.abs(np.asarray(signal_hp[s0:s1, ci], dtype=np.float64))
            if not np.all(np.isfinite(seg)):
                raise ConditioningError(f"Non-finite sample inside valid run [{s0}, {s1})")
            y_seg, _ = causal_sosfilt_stream_step(seg, sos, zi=None, init="first_sample")
            env[s0:s1, ci] = y_seg
            settling[s0 : min(s1, s0 + settle_n), ci] = True
    if upstream_settling is not None:
        settling = settling | np.asarray(upstream_settling, dtype=bool)
    if not np.array_equal(np.isnan(env), ~valid):
        raise ConditioningError("Envelope NaN positions disagree with validity mask")
    meta = {
        "rectify": "abs_full_wave",
        "lowpass_hz": float(cfg["envelope"]["lowpass_hz"]),
        "lowpass_order": int(cfg["envelope"]["lowpass_order"]),
        "library": "scipy.signal.sosfilt",
        "causal": True,
        "init": "first_sample",
        "settling_samples": int(settle_n),
        "settling_ms": round(settle_n / fs * 1000.0, 3),
        "group_delay_ms": gd_ms,
    }
    return env, settling, meta


def downsample_with_project_helper(env_2500: np.ndarray, fs: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Reuse preprocessing/to_250hz.py directly and document its exact alignment & look-ahead."""
    if float(fs) != FS_IN:
        raise ConditioningError(f"to_250hz expects {FS_IN:g} Hz, got {fs}")
    env_250 = to_250hz(env_2500, fs_in=fs)
    expected_len = out_length(env_2500.shape[0])
    if env_250.shape != (expected_len, env_2500.shape[1]):
        raise ConditioningError(f"to_250hz output shape {env_250.shape} != expected {(expected_len, env_2500.shape[1])}")
    ds_meta = {
        "helper": "preprocessing/to_250hz.py",
        "fs_in": float(FS_IN),
        "fs_out": float(FS_OUT),
        "factor": int(DECIM),
        "alignment": "0-based output sample k <-> input sample 10k",
        "padtype": PADTYPE,
        "fir_sha256": H_SHA256,
        "half_taps_samples": int(HALF),
        "lookahead_ms": float(LOOKAHEAD_MS),
        "edge_affected_out_samples_each_end": int(N_EDGE_OUT),
        "strictly_causal": False,
        "causality_note": (
            "Shared project decimator uses a 441-tap symmetric linear-phase FIR (94.29 dB stopband >= 125 Hz) "
            "with 88.0 ms (220-sample) symmetric look-ahead and padtype='line' referencing both ends."
        ),
    }
    return env_250, ds_meta


def _bin_bool_mask_to_250hz(mask_2500: np.ndarray) -> np.ndarray:
    """Aggregate 2500 Hz bool flags into ceil(T/10) 250 Hz bins: True if any sample in [10k, 10(k+1)) is True."""
    T, C = mask_2500.shape
    T_out = out_length(T)
    out = np.zeros((T_out, C), dtype=bool)
    full = (T // DECIM) * DECIM
    if full > 0:
        out[: full // DECIM] = mask_2500[:full].reshape(full // DECIM, DECIM, C).any(axis=1)
    if full < T:
        out[-1] = mask_2500[full:].any(axis=0)
    return out


def _rest_window_samples(
    trials_df: pd.DataFrame,
    markers: dict[str, np.ndarray],
    kept_seg: pd.Series,
    unlabeled_df: pd.DataFrame,
    fs: float,
    cfg: dict[str, Any],
) -> tuple[list[tuple[int, int]], dict[str, int]]:
    rc = cfg["resting_level"]
    pos = markers["pos_orig"]
    toe = markers["toe"]
    code8 = sorted(int(p) - 1 for p, c in zip(pos, toe) if int(c) == 8)
    seg_s0 = int(round(float(kept_seg["start_s"]) * fs))
    seg_s1 = int(round(float(kept_seg["end_s"]) * fs))
    unl_bounds = [
        (int(round(float(u["start_sample_250"]) * DECIM)), int(round(float(u["end_sample_250"]) * DECIM)))
        for _, u in unlabeled_df.iterrows()
    ]
    spans: list[tuple[int, int]] = []
    skipped = {"no_code8": 0, "outside_kept": 0, "unlabeled_overlap": 0}
    for _, tr in trials_df.sort_values("cue_sample_orig").iterrows():
        c0 = int(tr["cue_sample_orig"]) - 1
        e0 = next((p for p in code8 if p > c0), None)
        if e0 is None:
            skipped["no_code8"] += 1
            continue
        off = rc["rest_windows_s"].get(str(tr["task"]))
        if off is None:
            raise ConditioningError(f"Unknown task {tr['task']!r} in resting_level.rest_windows_s")
        rs = e0 + int(round(float(off[0]) * fs))
        re_ = e0 + int(round(float(off[1]) * fs))
        if rs < seg_s0 or re_ > seg_s1:
            skipped["outside_kept"] += 1
            continue
        if rc.get("exclude_unlabeled", True) and any(rs < ue and re_ > us for us, ue in unl_bounds):
            skipped["unlabeled_overlap"] += 1
            continue
        spans.append((rs, re_))
    return spans, skipped


def fit_resting_levels(
    items: list[dict[str, Any]],
    tables: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit subject- and muscle-specific resting levels using valid sessions 1-2 rest windows only.

    Each item must hold: recording_id, env_2500 (T, 6), valid_2500 (T, 6), artifact_2500 (T, 6),
    settling_2500 (T, 6), markers, fs, channels (6 muscle names).
    Never accepts session 3; excludes unlabeled intervals, invalid, artifact, and settling samples;
    never treats the pre-cue preparation period (cue - 3..0 s) as rest.
    """
    rc = cfg["resting_level"]
    cal_sessions = set(int(s) for s in rc.get("calibration_sessions", [1, 2]))
    forbidden = set(int(s) for s in cfg["data_constraints"].get("forbidden_sessions", [3]))
    if cal_sessions & forbidden:
        raise ConditioningError("calibration_sessions must never include forbidden sessions (session 3).")

    muscles = list(cfg["data_constraints"]["muscle_channels"])
    mad_to_sd = float(rc.get("mad_to_sd", 1.4826))
    min_samples = int(rc.get("min_valid_rest_samples", 2500))

    pools: dict[str, dict[str, list[np.ndarray]]] = {}
    meta_by_sub: dict[str, dict[str, Any]] = {}

    for it in items:
        rid = str(it["recording_id"])
        ses = session_from_recording_id(rid)
        if ses in forbidden:
            raise ConditioningError(f"{rid}: session {ses} cannot be used to fit resting levels.")
        if ses not in cal_sessions:
            continue
        check_session_allowed(rid, cfg)
        sub = subject_from_recording_id(rid)
        if list(it["channels"]) != muscles:
            raise ConditioningError(f"{rid}: expected muscle channels {muscles}, got {it['channels']}")

        seg_rows = tables["segments"]
        kept = seg_rows[(seg_rows["recording_id"] == rid) & (seg_rows["status"] == "KEPT")]
        if len(kept) != 1:
            raise ConditioningError(f"{rid}: expected 1 KEPT segment, got {len(kept)}")
        tr_df = tables["trials"][tables["trials"]["recording_id"] == rid]
        unl_df = tables["unlabeled_intervals"][tables["unlabeled_intervals"]["recording_id"] == rid]
        spans, skipped = _rest_window_samples(tr_df, it["markers"], kept.iloc[0], unl_df, float(it["fs"]), cfg)

        env = it["env_2500"]
        usable = it["valid_2500"].copy()
        if rc.get("exclude_artifacts", True):
            usable &= ~it["artifact_2500"]
        if rc.get("exclude_settling", True):
            usable &= ~it["settling_2500"]

        pools.setdefault(sub, {ch: [] for ch in muscles})
        sm = meta_by_sub.setdefault(sub, {"recordings": [], "n_rest_windows": 0, "skipped_windows": {}})
        sm["recordings"].append(rid)
        sm["n_rest_windows"] += len(spans)
        for k, v in skipped.items():
            sm["skipped_windows"][k] = sm["skipped_windows"].get(k, 0) + v

        for rs, re_ in spans:
            for ci, ch in enumerate(muscles):
                vals = env[rs:re_, ci][usable[rs:re_, ci]]
                if vals.size:
                    pools[sub][ch].append(vals)

    subjects_out: dict[str, Any] = {}
    for sub, ch_pools in sorted(pools.items()):
        ch_stats: dict[str, Any] = {}
        for ch in muscles:
            if not ch_pools[ch]:
                raise ConditioningError(f"{sub} {ch}: no valid rest samples available for calibration.")
            arr = np.concatenate(ch_pools[ch], axis=0)
            if arr.size < min_samples:
                raise ConditioningError(
                    f"{sub} {ch}: only {arr.size} valid rest samples (< min_valid_rest_samples={min_samples})."
                )
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med)))
            mean = float(np.mean(arr))
            std = float(np.std(arr))
            scale = mad_to_sd * mad if mad > 0 else std
            if not np.isfinite(scale) or scale <= 0:
                raise ConditioningError(f"{sub} {ch}: non-positive rest spread ({scale})")
            ch_stats[ch] = {
                "rest_median_uv": med,
                "rest_mad_uv": mad,
                "rest_scale_uv": float(scale),
                "rest_mean_uv": mean,
                "rest_std_uv": std,
                "n_valid_samples": int(arr.size),
            }
        subjects_out[sub] = {
            "source_recordings": sorted(meta_by_sub[sub]["recordings"]),
            "n_rest_windows": int(meta_by_sub[sub]["n_rest_windows"]),
            "skipped_windows": meta_by_sub[sub]["skipped_windows"],
            "channels": ch_stats,
        }

    return {
        "schema": "emg_resting_levels_v1",
        "calibration_sessions": sorted(cal_sessions),
        "excludes": {
            "unlabeled_intervals": bool(rc.get("exclude_unlabeled", True)),
            "artifacts": bool(rc.get("exclude_artifacts", True)),
            "settling": bool(rc.get("exclude_settling", True)),
            "preparation_period_cue_minus_3_to_0s": True,
        },
        "rest_windows_s": rc["rest_windows_s"],
        "mad_to_sd": mad_to_sd,
        "subjects": subjects_out,
    }


def save_resting_levels(resting: dict[str, Any], path: Path | str) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(resting, indent=2, sort_keys=True)
    p.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_resting_levels(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise ConditioningError(f"Resting-level calibration file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("schema") != "emg_resting_levels_v1" or 3 in data.get("calibration_sessions", []):
        raise ConditioningError(f"{p}: invalid resting-level calibration file or session 3 detected")
    return data


def detect_trial_activity(
    env_2500: np.ndarray,
    valid_2500: np.ndarray,
    artifact_2500: np.ndarray,
    settling_2500: np.ndarray,
    trials_df: pd.DataFrame,
    subject_rest: dict[str, Any],
    fs: float,
    cfg: dict[str, Any],
    muscle_channels: tuple[str, ...],
) -> pd.DataFrame:
    """Identical ME & MI muscle activity detection using subject-specific frozen resting levels.

    Rule (configured in activity_detection; default grounded in reports/emg_onset_check.md):
      threshold[ch] = rest_median[ch] + k_sigma * rest_scale[ch]   (robust_mad)
                   or rest_mean[ch]   + k_sigma * rest_std[ch]     (mean_std)
      active if envelope[ch] > threshold[ch] on ALL samples of a contiguous usable span of length sustained_s.
    Distinguishes 'detected', 'not_detected', and 'insufficient_data'.
    Preserves all original trial columns and flags unchanged.
    """
    ac = cfg["activity_detection"]
    mode = ac.get("threshold_mode", "robust_mad")
    k_sigma = float(ac["k_sigma"])
    sustained_n = int(round(float(ac["sustained_s"]) * fs))
    sw0_s, sw1_s = float(ac["search_window_s"][0]), float(ac["search_window_s"][1])
    min_frac = float(ac.get("min_valid_fraction", 0.90))
    if mode not in ("robust_mad", "mean_std"):
        raise ConditioningError(f"Unknown threshold_mode {mode!r}")

    thresholds = np.empty(len(muscle_channels), dtype=np.float64)
    for ci, ch in enumerate(muscle_channels):
        st = subject_rest["channels"][ch]
        if mode == "robust_mad":
            thresholds[ci] = float(st["rest_median_uv"]) + k_sigma * float(st["rest_scale_uv"])
        else:
            thresholds[ci] = float(st["rest_mean_uv"]) + k_sigma * float(st["rest_std_uv"])

    usable = valid_2500.copy()
    if ac.get("exclude_artifacts", True):
        usable &= ~artifact_2500
    if ac.get("exclude_settling", True):
        usable &= ~settling_2500

    T = env_2500.shape[0]
    rows: list[dict[str, Any]] = []
    for _, tr in trials_df.sort_values("cue_sample_orig").iterrows():
        out = tr.to_dict()
        c0 = int(tr["cue_sample_orig"]) - 1
        s0 = c0 + int(round(sw0_s * fs))
        s1 = c0 + int(round(sw1_s * fs))
        if s0 < 0 or s1 > T or s1 - s0 < sustained_n:
            out.update({
                "activity_status": "insufficient_data",
                "onset_latency_s": np.nan,
                "onset_sample_orig": pd.NA,
                "onset_sample_250": pd.NA,
                "onset_channel": "",
                "valid_fraction_search": 0.0,
                "arm_moved": pd.NA if str(tr["condition"]) == "MI" else pd.NA,
                "estimate_note": "emg_derived_estimate_includes_causal_filter_delay",
            })
            rows.append(out)
            continue

        win_ok = usable[s0:s1]
        win_env = env_2500[s0:s1]
        frac = float(win_ok.mean())

        best_idx: int | None = None
        best_ch = ""
        has_enough_ch = False
        for ci, ch in enumerate(muscle_channels):
            ok_c = win_ok[:, ci]
            if float(ok_c.mean()) < min_frac:
                continue
            has_enough_ch = True
            above = ok_c & (win_env[:, ci] > thresholds[ci])
            if not above.any():
                continue
            # Find first contiguous True run of length >= sustained_n
            for r0, r1 in finite_runs(above):
                if r1 - r0 >= sustained_n:
                    if best_idx is None or r0 < best_idx:
                        best_idx = r0
                        best_ch = ch
                    break

        if not has_enough_ch:
            status = "insufficient_data"
            onset_lat = np.nan
            onset_orig = pd.NA
            onset_250 = pd.NA
        elif best_idx is not None:
            status = "detected"
            abs_0 = s0 + best_idx
            onset_lat = round((abs_0 - c0) / fs, 6)
            onset_orig = int(abs_0 + 1)  # 1-based MATLAB convention matching cue_sample_orig
            onset_250 = int((abs_0 + 5) // 10)  # floor(abs_0/10 + 0.5) matching trials.csv
        else:
            status = "not_detected"
            onset_lat = np.nan
            onset_orig = pd.NA
            onset_250 = pd.NA

        arm_moved: Any = pd.NA
        if str(tr["condition"]) == "MI":
            arm_moved = True if status == "detected" else (False if status == "not_detected" else pd.NA)

        out.update({
            "activity_status": status,
            "onset_latency_s": onset_lat,
            "onset_sample_orig": onset_orig,
            "onset_sample_250": onset_250,
            "onset_channel": best_ch,
            "valid_fraction_search": round(frac, 4),
            "arm_moved": arm_moved,
            "estimate_note": "emg_derived_estimate_includes_causal_filter_delay",
        })
        rows.append(out)
    return pd.DataFrame(rows)


def validate_processed_package(dest: Path, expected_t_orig: int, cfg: dict[str, Any]) -> None:
    """Validate saved output dimensions, channel order, temporal alignment, NaNs, and integrity."""
    meta = json.loads((dest / "metadata.json").read_text(encoding="utf-8"))
    env_250 = np.load(dest / "envelope_250hz.npy", allow_pickle=False)
    valid_250 = np.load(dest / "valid_250hz.npy", allow_pickle=False)
    art_250 = np.load(dest / "artifact_mask_250hz.npy", allow_pickle=False)
    set_250 = np.load(dest / "settling_mask_250hz.npy", allow_pickle=False)
    ts_250 = np.load(dest / "timestamps_250hz_s.npy", allow_pickle=False)

    muscles = list(cfg["data_constraints"]["muscle_channels"])
    t_250 = out_length(expected_t_orig)
    if env_250.shape != (t_250, len(muscles)) or env_250.dtype != np.float64:
        raise ConditioningError(f"{dest}: bad envelope_250hz shape/dtype {env_250.shape} {env_250.dtype}")
    for nm, arr in (("valid_250hz", valid_250), ("artifact_mask_250hz", art_250), ("settling_mask_250hz", set_250)):
        if arr.shape != (t_250, len(muscles)) or arr.dtype != np.bool_:
            raise ConditioningError(f"{dest}: bad {nm} shape/dtype {arr.shape} {arr.dtype}")
    if meta["channels"] != muscles:
        raise ConditioningError(f"{dest}: bad channel order {meta['channels']} != {muscles}")
    if float(meta["fs_out"]) != float(FS_OUT):
        raise ConditioningError(f"{dest}: bad fs_out {meta['fs_out']}")
    expected_ts = np.arange(t_250, dtype=np.float64) * (DECIM / FS_IN)
    if not np.array_equal(ts_250, expected_ts):
        raise ConditioningError(f"{dest}: timestamp alignment mismatch")
    if not np.array_equal(np.isnan(env_250), ~valid_250):
        raise ConditioningError(f"{dest}: envelope_250hz NaN mask disagrees with valid_250hz")
    if np.isinf(env_250[valid_250]).any():
        raise ConditioningError(f"{dest}: infinite values in envelope_250hz")
    if array_sha256(env_250) != meta["sha256"]["envelope_250hz"]:
        raise ConditioningError(f"{dest}: envelope_250hz SHA-256 mismatch")


def save_processed_recording(
    out_root: Path,
    recording_id: str,
    env_250: np.ndarray,
    valid_2500: np.ndarray,
    artifact_2500: np.ndarray,
    emg_ref_artifact_2500: np.ndarray,
    settling_2500: np.ndarray,
    markers: dict[str, np.ndarray],
    trials_activity: pd.DataFrame,
    resting_file: str,
    resting_sha256: str,
    subject_rest: dict[str, Any],
    muscle_channels: tuple[str, ...],
    fs_in: float,
    params: dict[str, Any],
    ds_meta: dict[str, Any],
    artifact_counts: dict[str, dict[str, int]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    dest = out_root / recording_id
    dest.mkdir(parents=True, exist_ok=True)
    valid_250 = ~np.isnan(env_250)
    artifact_250 = _bin_bool_mask_to_250hz(artifact_2500)
    settling_250 = _bin_bool_mask_to_250hz(settling_2500)
    timestamps_250 = np.arange(env_250.shape[0], dtype=np.float64) * (DECIM / fs_in)

    np.save(dest / "envelope_250hz.npy", env_250, allow_pickle=False)
    np.save(dest / "valid_250hz.npy", valid_250, allow_pickle=False)
    np.save(dest / "valid_2500hz.npy", valid_2500, allow_pickle=False)
    np.save(dest / "artifact_mask_2500hz.npy", artifact_2500, allow_pickle=False)
    np.save(dest / "artifact_mask_250hz.npy", artifact_250, allow_pickle=False)
    np.save(dest / "emg_ref_artifact_mask_2500hz.npy", emg_ref_artifact_2500, allow_pickle=False)
    np.save(dest / "settling_mask_2500hz.npy", settling_2500, allow_pickle=False)
    np.save(dest / "settling_mask_250hz.npy", settling_250, allow_pickle=False)
    np.save(dest / "timestamps_250hz_s.npy", timestamps_250, allow_pickle=False)
    np.savez(dest / "markers.npz", **markers)
    trials_activity.to_csv(dest / "trials_activity.csv", index=False)

    act_counts = trials_activity["activity_status"].value_counts().to_dict()
    meta = {
        "recording_id": recording_id,
        "modality": "emg",
        "fs_in": float(fs_in),
        "fs_out": float(FS_OUT),
        "n_samples_in": int(valid_2500.shape[0]),
        "n_samples_out": int(env_250.shape[0]),
        "channels": list(muscle_channels),
        "emg_ref_excluded_from_activation": True,
        "units": cfg["data_constraints"]["units"],
        "artifact_counts_2500hz": artifact_counts,
        "resting_level_file": resting_file,
        "resting_level_sha256": resting_sha256,
        "resting_level_stats": subject_rest,
        "activity_summary": {
            "counts": {str(k): int(v) for k, v in act_counts.items()},
            "me_detected_onsets": int(
                ((trials_activity["condition"] == "realMove") & (trials_activity["activity_status"] == "detected")).sum()
            ),
            "mi_arm_moved_true": int(
                ((trials_activity["condition"] == "MI") & (trials_activity["arm_moved"] == True)).sum()  # noqa: E712
            ),
            "estimate_disclaimer": "EMG-derived estimates; not independently verified physical movement ground truth.",
        },
        "downsampling": ds_meta,
        "preprocessing_parameters": params,
        "sha256": {
            "envelope_250hz": array_sha256(env_250),
            "valid_250hz": array_sha256(valid_250),
            "artifact_mask_250hz": array_sha256(artifact_250),
            "settling_mask_250hz": array_sha256(settling_250),
            "timestamps_250hz_s": array_sha256(timestamps_250),
        },
    }
    (dest / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    validate_processed_package(dest, valid_2500.shape[0], cfg)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="End-to-end EMG pipeline with artifacts, resting calibration, activity detection, and to_250hz.")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--profile", default=None)
    ap.add_argument("--resting-levels", default=None, help="Optional frozen resting_levels.json to reuse instead of fitting.")
    ap.add_argument("--fit-only", action="store_true", help="Fit and save resting_levels.json only.")
    args = ap.parse_args()

    cfg = load_config(args.config, profile=args.profile)
    data_root = REPO_ROOT / cfg["paths"]["data_root"]
    out_root = REPO_ROOT / cfg["paths"]["pipeline_output_root"]
    out_root.mkdir(parents=True, exist_ok=True)
    tables = load_tables(data_root)
    rows = load_emg_manifest_rows(data_root, cfg)

    # Pass 1: condition (20 Hz causal HPF), artifact-mark, rectify, extract 5 Hz causal envelope
    staged: list[dict[str, Any]] = []
    for row in rows:
        rec = load_emg_recording(data_root / row["relative_path"], cfg)
        cond = condition_recording(rec, cfg)
        art_all, art_counts_all = detect_artifacts(cond.signal, cond.valid, cond.fs, cfg)
        m_idx = _muscle_indices(cond.channels, cfg)
        ref_idx = cond.channels.index(cfg["data_constraints"]["reference_channel"])
        muscle_channels = tuple(cond.channels[i] for i in m_idx)

        sig_m = cond.signal[:, m_idx]
        val_m = cond.valid[:, m_idx]
        art_m = art_all[:, m_idx]
        set_hp_m = cond.settling_mask[:, m_idx]

        env_2500, set_env_2500, env_meta = extract_rectified_envelope(
            sig_m, val_m, cond.fs, cfg, upstream_settling=set_hp_m
        )
        # Rename channel index keys to muscle names in counts
        art_named = {
            rule: {cond.channels[int(k)]: v for k, v in d.items()}
            for rule, d in art_counts_all.items()
        }
        staged.append({
            "recording_id": rec.recording_id,
            "fs": rec.fs,
            "channels": muscle_channels,
            "env_2500": env_2500,
            "valid_2500": val_m,
            "artifact_2500": art_m,
            "emg_ref_artifact_2500": art_all[:, ref_idx],
            "settling_2500": set_env_2500,
            "markers": cond.markers,
            "params": {
                **cond.parameters,
                "envelope": env_meta,
                "artifacts": cfg["artifacts"],
                "activity_detection": cfg["activity_detection"],
                "config_hash": config_hash(cfg),
            },
            "artifact_counts": art_named,
        })
        print(
            f"[STAGE 1-6] {rec.recording_id:32s} art_muscles={sum(art_named['any'][c] for c in muscle_channels):6d} "
            f"art_ref={art_named['any'][cfg['data_constraints']['reference_channel']]:6d}"
        )

    # Pass 2: fit & save OR load frozen subject-specific resting levels (sessions 1-2 only)
    if args.resting_levels:
        rest_path = Path(args.resting_levels)
        resting = load_resting_levels(rest_path)
        resting_sha = hashlib.sha256(rest_path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    else:
        resting = fit_resting_levels(staged, tables, cfg)
        rest_path = out_root / "resting_levels.json"
        resting_sha = save_resting_levels(resting, rest_path)
    print(f"[STAGE 7] resting levels ({len(resting['subjects'])} subjects): {rest_path}")
    if args.fit_only:
        return 0

    # Pass 3: activity detection (2500 Hz), to_250hz decimation, save & validate
    manifest_entries = []
    for st in staged:
        rid = st["recording_id"]
        sub = subject_from_recording_id(rid)
        if sub not in resting["subjects"]:
            raise ConditioningError(f"{rid}: subject {sub} missing from resting_levels calibration")
        sub_rest = resting["subjects"][sub]
        tr_df = tables["trials"][tables["trials"]["recording_id"] == rid]
        trials_act = detect_trial_activity(
            st["env_2500"],
            st["valid_2500"],
            st["artifact_2500"],
            st["settling_2500"],
            tr_df,
            sub_rest,
            st["fs"],
            cfg,
            st["channels"],
        )
        env_250, ds_meta = downsample_with_project_helper(st["env_2500"], st["fs"])
        meta = save_processed_recording(
            out_root=out_root,
            recording_id=rid,
            env_250=env_250,
            valid_2500=st["valid_2500"],
            artifact_2500=st["artifact_2500"],
            emg_ref_artifact_2500=st["emg_ref_artifact_2500"],
            settling_2500=st["settling_2500"],
            markers=st["markers"],
            trials_activity=trials_act,
            resting_file=str(rest_path.name),
            resting_sha256=resting_sha,
            subject_rest=sub_rest,
            muscle_channels=st["channels"],
            fs_in=st["fs"],
            params=st["params"],
            ds_meta=ds_meta,
            artifact_counts=st["artifact_counts"],
            cfg=cfg,
        )
        manifest_entries.append({
            "recording_id": rid,
            "n_samples_out": meta["n_samples_out"],
            "activity_summary": meta["activity_summary"],
            "envelope_250hz_sha256": meta["sha256"]["envelope_250hz"],
        })
        print(
            f"[OK] {rid:32s} out=({meta['n_samples_out']}, {len(meta['channels'])}) "
            f"counts={meta['activity_summary']['counts']} "
            f"me_onsets={meta['activity_summary']['me_detected_onsets']} "
            f"mi_arm_moved={meta['activity_summary']['mi_arm_moved_true']}"
        )

    (out_root / "manifest.json").write_text(
        json.dumps(
            {
                "profile": cfg["active_profile"],
                "config_hash": config_hash(cfg),
                "resting_levels_sha256": resting_sha,
                "to_250hz_lookahead_ms": float(LOOKAHEAD_MS),
                "recordings": manifest_entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved and validated {len(manifest_entries)} processed EMG recordings to {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
