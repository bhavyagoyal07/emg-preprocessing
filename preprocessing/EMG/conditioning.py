"""Causal EMG signal conditioning module (Bhavya Goyal).

Uses only tools/load_data.py for data access and scipy.signal.sosfilt for filtering.
No zero-phase filtering (filtfilt/sosfiltfilt), no missing-sample filling, no EMG_ref subtraction,
and no downstream steps (rectification, envelope, normalization, windowing, feature extraction).
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as ss
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from load_data import LoadError, Recording, load_recording, load_tables  # noqa: E402


class ConditioningError(RuntimeError):
    """Raised on any configuration, validation, or session-guard failure."""


@dataclass(frozen=True)
class ConditionedRecording:
    recording_id: str
    modality: str
    signal: np.ndarray          # float64 (T, C), signed conditioned EMG in uV, NaN where not valid
    valid: np.ndarray           # bool (T, C), copied unchanged from load_recording
    settling_mask: np.ndarray   # bool (T, C), True inside causal filter settling transient of each finite run
    fs: float
    channels: tuple[str, ...]
    markers: dict[str, np.ndarray]
    parameters: dict[str, Any]


def load_config(config_path: Path | str, profile: str | None = None) -> dict[str, Any]:
    """Load YAML config and resolve the active profile ('data-v1', 'data-v2', etc.)."""
    p = Path(config_path)
    if not p.is_file():
        raise ConditioningError(f"Config file not found: {p}")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or "profiles" not in cfg:
        raise ConditioningError(f"{p}: invalid config structure (missing 'profiles')")
    active = profile or cfg.get("active_profile")
    if active not in cfg["profiles"]:
        raise ConditioningError(f"Unknown profile {active!r}; available: {sorted(cfg['profiles'])}")
    resolved = copy.deepcopy(cfg)
    resolved["active_profile"] = active
    prof = resolved["profiles"][active]
    resolved["filter"] = copy.deepcopy(prof["filter"])
    resolved["usable_max_hz"] = float(prof["usable_max_hz"])
    resolved["group_delay_eval_hz"] = [float(x) for x in prof.get("group_delay_eval_hz", [20.0, 30.0, 40.0])]
    # Profile-level notch override
    if "notch" in prof:
        resolved["notch"].update(copy.deepcopy(prof["notch"]))
    validate_config(resolved)
    return resolved


def validate_config(cfg: dict[str, Any]) -> None:
    """Loudly validate config constraints before touching any signal."""
    dc = cfg["data_constraints"]
    if dc.get("subtract_emg_ref", False):
        raise ConditioningError("Automatic EMG_ref subtraction is forbidden by dataset constraints.")
    fs = float(dc["expected_fs_hz"])
    if fs <= 0:
        raise ConditioningError(f"Invalid expected_fs_hz: {fs}")
    nyq = fs / 2.0
    usable_max = float(cfg["usable_max_hz"])
    if usable_max <= 0 or usable_max > nyq:
        raise ConditioningError(f"Invalid usable_max_hz={usable_max} for Nyquist={nyq}")

    filt = cfg["filter"]
    kind = filt.get("kind")
    if kind not in ("highpass", "bandpass", "lowpass"):
        raise ConditioningError(f"Unsupported filter kind {kind!r}; expected highpass/bandpass/lowpass")
    order = int(filt["order"])
    if order < 1:
        raise ConditioningError(f"Filter order must be >= 1, got {order}")
    hz = filt["hz"]
    if kind == "bandpass":
        if not (isinstance(hz, (list, tuple)) and len(hz) == 2):
            raise ConditioningError(f"bandpass filter requires [low_hz, high_hz], got {hz!r}")
        lo, hi = float(hz[0]), float(hz[1])
        if not (0 < lo < hi < nyq):
            raise ConditioningError(f"Invalid bandpass edges [{lo}, {hi}] for Nyquist={nyq}")
        if hi > usable_max:
            raise ConditioningError(
                f"Bandpass high cutoff {hi} Hz exceeds profile {cfg['active_profile']!r} "
                f"usable_max_hz={usable_max} Hz."
            )
    else:
        cut = float(hz[0] if isinstance(hz, (list, tuple)) else hz)
        if not (0 < cut < nyq):
            raise ConditioningError(f"Invalid {kind} cutoff {cut} Hz for Nyquist={nyq}")
        if kind == "lowpass" and cut > usable_max:
            raise ConditioningError(f"Lowpass cutoff {cut} Hz exceeds usable_max_hz={usable_max} Hz.")

    notch = cfg.get("notch", {})
    if notch.get("enabled", False):
        q = float(notch["quality_factor"])
        if q <= 0:
            raise ConditioningError(f"Notch quality_factor must be > 0, got {q}")
        for f0 in notch.get("freqs_hz", []):
            if not (0 < float(f0) < nyq):
                raise ConditioningError(f"Invalid notch frequency {f0} Hz for Nyquist={nyq}")


def config_hash(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def session_from_recording_id(recording_id: str) -> int:
    import re
    m = re.search(r"_ses(\d+)_", recording_id)
    if not m:
        raise ConditioningError(f"Cannot parse session number from recording_id {recording_id!r}")
    return int(m.group(1))


def check_session_allowed(recording_id: str, cfg: dict[str, Any]) -> int:
    ses = session_from_recording_id(recording_id)
    dc = cfg["data_constraints"]
    forbidden = set(int(s) for s in dc.get("forbidden_sessions", [3]))
    allowed = set(int(s) for s in dc.get("allowed_sessions", [1, 2]))
    if ses in forbidden:
        raise ConditioningError(f"{recording_id}: session {ses} is forbidden (held-out test set)")
    if allowed and ses not in allowed:
        raise ConditioningError(f"{recording_id}: session {ses} not in allowed_sessions {sorted(allowed)}")
    return ses


def load_emg_recording(path: Path | str, cfg: dict[str, Any]) -> Recording:
    """Load and loudly validate an EMG recording via tools/load_data.py."""
    rec = load_recording(path)
    validate_recording(rec, cfg)
    return rec


def validate_recording(rec: Recording, cfg: dict[str, Any]) -> None:
    """Validate sampling rate, channel names, shape, resolution, modality, mask, and session guard."""
    dc = cfg["data_constraints"]
    check_session_allowed(rec.recording_id, cfg)

    expected_mod = str(dc.get("modality", "emg")).lower()
    if (rec.modality or "").lower() != expected_mod:
        raise ConditioningError(f"{rec.recording_id}: modality {rec.modality!r} != expected {expected_mod!r}")

    expected_fs = float(dc["expected_fs_hz"])
    if float(rec.fs) != expected_fs:
        raise ConditioningError(f"{rec.recording_id}: fs={rec.fs} Hz != expected {expected_fs} Hz")

    expected_ch = tuple(dc["expected_channels"])
    if tuple(rec.channels) != expected_ch:
        raise ConditioningError(f"{rec.recording_id}: channels {rec.channels} != expected {expected_ch}")

    if rec.signal.ndim != 2 or rec.signal.shape[1] != len(expected_ch):
        raise ConditioningError(f"{rec.recording_id}: unexpected signal shape {rec.signal.shape}")
    if rec.signal.shape[0] < 1:
        raise ConditioningError(f"{rec.recording_id}: empty recording")
    if rec.signal.dtype != np.float64:
        raise ConditioningError(f"{rec.recording_id}: expected float64 signal in uV, got {rec.signal.dtype}")
    if rec.valid.shape != rec.signal.shape or rec.valid.dtype != np.bool_:
        raise ConditioningError(f"{rec.recording_id}: invalid mask shape/dtype {rec.valid.shape} {rec.valid.dtype}")
    if not np.array_equal(np.isnan(rec.signal), ~rec.valid):
        raise ConditioningError(f"{rec.recording_id}: NaN positions disagree with validity mask")
    if np.isinf(rec.signal[rec.valid]).any():
        raise ConditioningError(f"{rec.recording_id}: infinite values present in valid samples")
    if not np.all(np.isfinite(rec.resolution)) or np.any(rec.resolution <= 0):
        raise ConditioningError(f"{rec.recording_id}: invalid per-channel resolution {rec.resolution}")


def design_filter_sos(cfg: dict[str, Any], fs: float) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Build combined causal SOS cascade: Butterworth filter + optional causal IIR notch(es)."""
    filt = cfg["filter"]
    kind = filt["kind"]
    order = int(filt["order"])
    hz = filt["hz"]
    if kind == "bandpass":
        wn = [float(hz[0]), float(hz[1])]
    else:
        wn = float(hz[0] if isinstance(hz, (list, tuple)) else hz)

    sos_parts = [ss.butter(order, wn, btype=kind, fs=fs, output="sos")]
    applied_notches: list[dict[str, Any]] = []

    notch = cfg.get("notch", {})
    if notch.get("enabled", False):
        q = float(notch["quality_factor"])
        for f0 in notch.get("freqs_hz", []):
            f0_val = float(f0)
            b, a = ss.iirnotch(f0_val, q, fs=fs)
            sos_parts.append(ss.tf2sos(b, a))
            applied_notches.append({"freq_hz": f0_val, "quality_factor": q})

    sos = np.vstack(sos_parts).astype(np.float64)
    return sos, applied_notches


def compute_settling_samples(
    sos: np.ndarray,
    fs: float,
    tol: float = 0.01,
    search_s: float = 10.0,
    response: str = "step",
) -> int:
    """Last sample index (+1) where |step or impulse response deviation| >= tol."""
    n = int(round(search_s * fs))
    x = np.ones(n, dtype=np.float64) if response == "step" else np.r_[1.0, np.zeros(n - 1, dtype=np.float64)]
    y = ss.sosfilt(sos, x)
    if response == "step":
        dc_gain = float(np.prod(sos[:, :3].sum(axis=1) / sos[:, 3:].sum(axis=1)))
        dev = np.abs(y - dc_gain)
    else:
        peak = float(np.max(np.abs(y)))
        dev = np.abs(y) / peak if peak > 0 else np.zeros_like(y)
    above = np.nonzero(dev >= tol)[0]
    settle = int(above[-1]) + 1 if above.size else 0
    if settle > n - int(fs):
        raise ConditioningError(f"Filter settling not reached within {search_s} s (tol={tol})")
    return settle


def compute_group_delay_ms(sos: np.ndarray, freqs_hz: list[float], fs: float) -> dict[str, float]:
    """Total causal SOS group delay in milliseconds at requested frequencies."""
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    gd_samples = np.zeros_like(freqs)
    for sec in sos:
        _, g = ss.group_delay((sec[:3], sec[3:]), w=freqs, fs=fs)
        gd_samples += g
    return {f"{f:g}Hz": round(float(g / fs * 1000.0), 3) for f, g in zip(freqs, gd_samples)}


def finite_runs(valid_1d: np.ndarray) -> list[tuple[int, int]]:
    """Return [(start, stop), ...] of contiguous True spans in a 1-D boolean array."""
    v = np.asarray(valid_1d, dtype=np.int8)
    d = np.diff(np.r_[0, v, 0])
    starts = np.nonzero(d == 1)[0].tolist()
    stops = np.nonzero(d == -1)[0].tolist()
    return list(zip(starts, stops))


def causal_sosfilt_runs(
    x_1d: np.ndarray,
    valid_1d: np.ndarray,
    sos: np.ndarray,
    settle_samples: int,
    init: str = "first_sample",
) -> tuple[np.ndarray, np.ndarray]:
    """Filter a single channel causally over each contiguous valid run using scipy.signal.sosfilt.

    Never fills missing samples: invalid entries remain NaN, and every finite run starts its own
    filter state cleanly without cross-gap NaN contamination.
    """
    if x_1d.ndim != 1 or valid_1d.ndim != 1 or x_1d.shape != valid_1d.shape:
        raise ConditioningError("causal_sosfilt_runs expects matching 1-D arrays")
    if init not in ("first_sample", "zero"):
        raise ConditioningError(f"Unsupported filter_init {init!r}")

    y = np.full(x_1d.shape, np.nan, dtype=np.float64)
    settling = np.zeros(x_1d.shape, dtype=bool)
    zi_unit = ss.sosfilt_zi(sos) if init == "first_sample" else None

    for s0, s1 in finite_runs(valid_1d):
        seg = np.asarray(x_1d[s0:s1], dtype=np.float64)
        if not np.all(np.isfinite(seg)):
            raise ConditioningError(f"Non-finite sample inside valid run [{s0}, {s1})")
        if init == "first_sample":
            zi = zi_unit * seg[0]
            y_seg, _ = ss.sosfilt(sos, seg, zi=zi)
        else:
            y_seg = ss.sosfilt(sos, seg)
        y[s0:s1] = y_seg
        settling[s0 : min(s1, s0 + settle_samples)] = True
    return y, settling


def condition_recording(rec: Recording, cfg: dict[str, Any]) -> ConditionedRecording:
    """Apply causal DC removal and configurable Butterworth (+ optional notch) conditioning."""
    validate_config(cfg)
    validate_recording(rec, cfg)
    dc_method = cfg["dc_offset"]["method"]
    init = cfg["dc_offset"]["filter_init"]
    if dc_method not in ("highpass_filter", "none"):
        raise ConditioningError(f"Unsupported dc_offset.method {dc_method!r}")

    sos, applied_notches = design_filter_sos(cfg, rec.fs)
    filt = cfg["filter"]
    response_mode = "step" if filt["kind"] in ("highpass", "bandpass") else "impulse"
    settle = compute_settling_samples(
        sos,
        rec.fs,
        tol=float(filt["settling_tolerance"]),
        search_s=float(filt["settling_search_s"]),
        response=response_mode,
    )
    gd_ms = compute_group_delay_ms(sos, cfg["group_delay_eval_hz"], rec.fs)

    T, C = rec.signal.shape
    y = np.full((T, C), np.nan, dtype=np.float64)
    settling = np.zeros((T, C), dtype=bool)
    for ci in range(C):
        yc, sc = causal_sosfilt_runs(rec.signal[:, ci], rec.valid[:, ci], sos, settle, init=init)
        y[:, ci] = yc
        settling[:, ci] = sc

    # Post-condition mask integrity check
    if not np.array_equal(np.isnan(y), ~rec.valid):
        raise ConditioningError(f"{rec.recording_id}: output NaN mask drifted from input validity mask")

    params: dict[str, Any] = {
        "profile": cfg["active_profile"],
        "config_hash": config_hash(cfg),
        "units": cfg["data_constraints"]["units"],
        "dc_offset": {
            "method": dc_method,
            "filter_init": init,
            "rawdata_confirmed": bool(cfg["dc_offset"]["rawdata_confirmed"]),
            "status": cfg["dc_offset"]["status"],
        },
        "filter": {
            "library": "scipy.signal.sosfilt",
            "causal": True,
            "kind": filt["kind"],
            "order": int(filt["order"]),
            "hz": filt["hz"],
            "n_sos_sections": int(sos.shape[0]),
            "settling_samples": int(settle),
            "settling_ms": round(settle / rec.fs * 1000.0, 3),
            "settling_tolerance": float(filt["settling_tolerance"]),
            "group_delay_ms": gd_ms,
        },
        "notch": {
            "enabled": bool(applied_notches),
            "applied": applied_notches,
        },
        "emg_ref_subtracted": False,
        "missing_samples_filled": False,
        "source_resolution_uv_per_lsb": [float(r) for r in rec.resolution],
    }

    return ConditionedRecording(
        recording_id=rec.recording_id,
        modality=rec.modality,
        signal=y,
        valid=rec.valid.copy(),
        settling_mask=settling,
        fs=float(rec.fs),
        channels=tuple(rec.channels),
        markers={k: v.copy() for k, v in rec.markers.items()},
        parameters=params,
    )


def export_conditioned(cond: ConditionedRecording, out_dir: Path | str) -> dict[str, Any]:
    """Export continuous conditioned EMG handoff package for Swastik's downstream module."""
    dest = Path(out_dir) / cond.recording_id
    dest.mkdir(parents=True, exist_ok=True)

    np.save(dest / "signal.npy", cond.signal, allow_pickle=False)
    np.save(dest / "valid.npy", cond.valid, allow_pickle=False)
    np.save(dest / "settling_mask.npy", cond.settling_mask, allow_pickle=False)
    np.savez(dest / "markers.npz", **cond.markers)

    meta = {
        "recording_id": cond.recording_id,
        "modality": cond.modality,
        "fs": cond.fs,
        "channels": list(cond.channels),
        "shape": list(cond.signal.shape),
        "dtype": str(cond.signal.dtype),
        "units": cond.parameters["units"],
        "n_missing_samples": int((~cond.valid).sum()),
        "files": {
            "signal": "signal.npy",
            "valid": "valid.npy",
            "settling_mask": "settling_mask.npy",
            "markers": "markers.npz",
        },
        "sha256": {
            "signal": array_sha256(cond.signal),
            "valid": array_sha256(cond.valid),
            "settling_mask": array_sha256(cond.settling_mask),
        },
        "applied_parameters": cond.parameters,
    }
    (dest / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_emg_manifest_rows(data_root: Path | str, cfg: dict[str, Any]) -> list[dict[str, str]]:
    """Read meta/files.csv and return allowed EMG recording rows, rejecting session 3."""
    import pandas as pd

    root = Path(data_root)
    files_csv = root / "meta" / "files.csv"
    if not files_csv.is_file():
        raise ConditioningError(f"Missing files manifest: {files_csv}")
    df = pd.read_csv(files_csv, dtype=str, keep_default_na=False)
    emg_df = df[df["modality"].str.lower() == "emg"].sort_values("recording_id")
    if emg_df.empty:
        raise ConditioningError(f"No EMG recordings listed in {files_csv}")
    rows = []
    for _, r in emg_df.iterrows():
        check_session_allowed(r["recording_id"], cfg)
        rows.append(r.to_dict())
    return rows


def detect_line_noise(
    signal: np.ndarray,
    fs: float,
    line_freqs_hz: list[float],
    nperseg: int,
    window: str = "hann",
) -> dict[str, dict[str, float]]:
    """Check Welch PSD SNR (dB) at candidate line-noise frequencies relative to local sidebands."""
    f, pxx = ss.welch(signal, fs=fs, window=window, nperseg=nperseg, axis=0)
    out: dict[str, dict[str, float]] = {}
    ref_band = np.median(pxx[(f >= 20.0) & (f <= 30.0)], axis=0)
    for f0 in line_freqs_hz:
        if f0 >= fs / 2.0:
            continue
        m_pk = (f >= f0 - 0.5) & (f <= f0 + 0.5)
        m_sb = ((f >= f0 - 3.0) & (f <= f0 - 1.0)) | ((f >= f0 + 1.0) & (f <= f0 + 3.0))
        pk = np.max(pxx[m_pk], axis=0)
        sb = np.median(pxx[m_sb], axis=0)
        snr_db = 10.0 * np.log10(np.maximum(pk, 1e-30) / np.maximum(sb, 1e-30))
        vs_pass_db = 10.0 * np.log10(np.maximum(pk, 1e-30) / np.maximum(ref_band, 1e-30))
        out[f"{f0:g}Hz"] = {
            "median_snr_db": round(float(np.median(snr_db)), 2),
            "max_snr_db": round(float(np.max(snr_db)), 2),
            "max_vs_20_30hz_db": round(float(np.max(vs_pass_db)), 2),
        }
    return out
