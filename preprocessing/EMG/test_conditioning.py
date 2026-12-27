r"""Unit and acceptance tests for causal EMG conditioning.

Run with:
    .\.venv\Scripts\python.exe -m pytest preprocessing/EMG/test_conditioning.py -v
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from conditioning import (  # noqa: E402
    ConditioningError,
    REPO_ROOT,
    array_sha256,
    condition_recording,
    export_conditioned,
    load_config,
    load_emg_recording,
)
from load_data import Recording, SENTINEL  # noqa: E402

CONFIG_PATH = HERE / "config.yaml"
CHANNELS = ("EMG_1", "EMG_2", "EMG_3", "EMG_4", "EMG_5", "EMG_6", "EMG_ref")


def _make_synthetic_recording(
    recording_id: str = "sub99_ses1_reaching_realMove",
    n_samples: int = 25000,
    fs: float = 2500.0,
    channels: tuple[str, ...] = CHANNELS,
    mask_slice: tuple[int, int, int] | None = None,
    seed: int = 42,
) -> Recording:
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / fs
    offsets = np.array([12000.0, 15000.0, -4000.0, 9000.0, 18000.0, 6000.0, -2500.0])[: len(channels)]
    sig = (
        offsets[None, :]
        + 40.0 * np.sin(2 * np.pi * 30.0 * t)[:, None]
        + 15.0 * rng.standard_normal((n_samples, len(channels)))
    )
    valid = np.ones((n_samples, len(channels)), dtype=bool)
    if mask_slice is not None:
        ch, a, b = mask_slice
        valid[a:b, ch] = False
        sig[a:b, ch] = np.nan
    markers = {
        "pos_orig": np.array([1000, 11000, 15000], dtype=np.int64),
        "toe": np.array([13, 11, 8], dtype=np.int64),
        "source": np.array(["misc", "mrk", "mrk"]),
    }
    return Recording(
        recording_id=recording_id,
        modality="emg",
        path=Path("."),
        signal=sig,
        valid=valid,
        fs=fs,
        channels=channels,
        resolution=np.full(len(channels), 0.5, dtype=np.float64),
        markers=markers,
        info={"status": "OK"},
    )


def test_no_noncausal_filtering_calls() -> None:
    forbidden = {"filtfilt", "sosfiltfilt"}
    for py in HERE.glob("*.py"):
        if py.name == "test_conditioning.py":
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in forbidden:
                pytest.fail(f"{py.name} references forbidden non-causal function {node.id}")
            if isinstance(node, ast.Attribute) and node.attr in forbidden:
                pytest.fail(f"{py.name} calls forbidden non-causal attribute {node.attr}")


def test_causality_prefix_agreement() -> None:
    cfg = load_config(CONFIG_PATH, profile="data-v1")
    rec_full = _make_synthetic_recording(n_samples=25000)
    n_pre = int(round(rec_full.signal.shape[0] * float(cfg["tests"]["causality_fraction"])))
    rec_pre = Recording(
        recording_id=rec_full.recording_id,
        modality=rec_full.modality,
        path=rec_full.path,
        signal=rec_full.signal[:n_pre].copy(),
        valid=rec_full.valid[:n_pre].copy(),
        fs=rec_full.fs,
        channels=rec_full.channels,
        resolution=rec_full.resolution.copy(),
        markers=rec_full.markers,
        info=rec_full.info,
    )
    out_full = condition_recording(rec_full, cfg)
    out_pre = condition_recording(rec_pre, cfg)
    diff = np.max(np.abs(out_full.signal[:n_pre] - out_pre.signal))
    scale = np.max(np.abs(out_full.signal[:n_pre]))
    assert diff / scale <= float(cfg["tests"]["causality_rel_tol"])


def test_determinism_identical_hashes() -> None:
    cfg = load_config(CONFIG_PATH, profile="data-v1")
    rec = _make_synthetic_recording()
    a = condition_recording(rec, cfg)
    b = condition_recording(rec, cfg)
    assert array_sha256(a.signal) == array_sha256(b.signal)
    assert array_sha256(a.settling_mask) == array_sha256(b.settling_mask)


def test_mask_preservation_and_no_nan_leak(tmp_path: Path) -> None:
    """Create a load_data.py-compliant masked EMG folder, load through load_data.py, and verify masks."""
    cfg = load_config(CONFIG_PATH, profile="data-v1")
    rid = "sub99_ses1_reaching_MI"
    d = tmp_path / rid
    d.mkdir()
    T, C = 20000, 7
    raw = np.random.default_rng(7).integers(-5000, 5000, size=(T, C), dtype=np.int16)
    # Channel 2 valid only [0, 5000); channel 6 valid only [0, 34) (like sub03 edge case)
    valid = np.ones((T, C), dtype=bool)
    valid[5000:, 2] = False
    valid[34:, 6] = False
    raw[~valid] = SENTINEL

    np.save(d / "signal.npy", raw, allow_pickle=False)
    np.save(d / "channel_valid.npy", valid, allow_pickle=False)
    np.savez(
        d / "markers.npz",
        pos_orig=np.array([1000, 5000], dtype=np.int64),
        toe=np.array([13, 14], dtype=np.int64),
        source=np.array(["misc", "misc"]),
    )
    info = {
        "canonical_id": rid,
        "modality": "emg",
        "status": "OK",
        "row": {
            "fs": 2500,
            "damaged_channels": "emg:EMG_3:0:5000;emg:EMG_ref:0:34",
        },
        "signal": {
            "dtype": "int16",
            "layout": "time x channel",
            "shape": [T, C],
            "clab": list(CHANNELS),
            "resolution": [0.5] * C,
            "fs": 2500,
        },
        "damaged_channels": [
            {"column": 2, "clab": "EMG_3", "valid_start": 0, "valid_stop": 5000, "n_samples": T},
            {"column": 6, "clab": "EMG_ref", "valid_start": 0, "valid_stop": 34, "n_samples": T},
        ],
    }
    (d / "info.json").write_text(json.dumps(info), encoding="utf-8")

    rec = load_emg_recording(d, cfg)
    cond = condition_recording(rec, cfg)
    assert np.array_equal(cond.valid, valid)
    assert np.array_equal(np.isnan(cond.signal), ~valid)
    assert np.all(np.isfinite(cond.signal[valid]))


def test_internal_gap_mask_no_leak() -> None:
    cfg = load_config(CONFIG_PATH, profile="data-v1")
    rec = _make_synthetic_recording(n_samples=20000, mask_slice=(1, 5000, 8000))
    cond = condition_recording(rec, cfg)
    assert np.array_equal(np.isnan(cond.signal), ~rec.valid)
    assert np.all(np.isfinite(cond.signal[rec.valid]))
    # Both runs get settling flagged at their start
    assert cond.settling_mask[0, 1]
    assert cond.settling_mask[8000, 1]


def test_data_integrity_dc_removal_and_export(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH, profile="data-v1")
    rec = _make_synthetic_recording(n_samples=30000)
    cond = condition_recording(rec, cfg)

    assert cond.signal.shape == rec.signal.shape
    assert cond.signal.dtype == np.float64
    assert cond.fs == 2500.0
    assert cond.channels == CHANNELS
    assert cond.recording_id == rec.recording_id
    assert cond.parameters["emg_ref_subtracted"] is False
    # DC offset removed after settling
    settle = cond.parameters["filter"]["settling_samples"]
    assert np.max(np.abs(cond.signal[settle:].mean(axis=0))) < 1.0
    # Signed waveform preserved (both positive and negative values)
    assert np.all(cond.signal[settle:].min(axis=0) < 0)
    assert np.all(cond.signal[settle:].max(axis=0) > 0)

    # Check exported handoff artifacts
    meta = export_conditioned(cond, tmp_path)
    out_dir = tmp_path / cond.recording_id
    assert (out_dir / "signal.npy").is_file()
    assert (out_dir / "valid.npy").is_file()
    assert (out_dir / "settling_mask.npy").is_file()
    assert (out_dir / "markers.npz").is_file()
    assert (out_dir / "metadata.json").is_file()
    assert meta["applied_parameters"]["emg_ref_subtracted"] is False
    with np.load(out_dir / "markers.npz", allow_pickle=False) as z:
        for k in rec.markers:
            assert np.array_equal(z[k], rec.markers[k])


def test_loud_failure_guards() -> None:
    cfg = load_config(CONFIG_PATH, profile="data-v1")
    # Session 3 must fail loudly
    with pytest.raises(ConditioningError, match="session 3"):
        condition_recording(_make_synthetic_recording(recording_id="sub01_ses3_reaching_realMove"), cfg)
    # Wrong sampling frequency
    with pytest.raises(ConditioningError, match="fs="):
        condition_recording(_make_synthetic_recording(fs=1000.0), cfg)
    # Wrong channels
    with pytest.raises(ConditioningError, match="channels"):
        condition_recording(_make_synthetic_recording(channels=("EMG_1", "EMG_2")), cfg)
    # Refusing 10-500 Hz bandpass on data-v1
    bad_cfg = load_config(CONFIG_PATH, profile="data-v1")
    bad_cfg["filter"]["kind"] = "bandpass"
    bad_cfg["filter"]["hz"] = [10.0, 500.0]
    with pytest.raises(ConditioningError, match="usable_max_hz"):
        condition_recording(_make_synthetic_recording(), bad_cfg)


def test_data_v2_config_only_switch() -> None:
    """Same code runs full-band data-v2 profile (20-450 Hz + 60/120/180 Hz notch) via config only."""
    cfg_v2 = load_config(CONFIG_PATH, profile="data-v2")
    rec = _make_synthetic_recording(n_samples=25000)
    cond = condition_recording(rec, cfg_v2)
    assert cond.parameters["profile"] == "data-v2"
    assert cond.parameters["filter"]["hz"] == [20.0, 450.0]
    assert cond.parameters["notch"]["enabled"] is True
    assert len(cond.parameters["notch"]["applied"]) == 3
    assert np.all(np.isfinite(cond.signal))


def test_real_sample_recording_if_present() -> None:
    rec_dir = REPO_ROOT / "data" / "EXO-Project-Data" / "EMG" / "ME" / "sub23_ses1_twist_realMove"
    if not rec_dir.is_dir():
        pytest.skip("Local data-v1 sample not downloaded")
    cfg = load_config(CONFIG_PATH, profile="data-v1")
    rec = load_emg_recording(rec_dir, cfg)
    cond = condition_recording(rec, cfg)
    assert cond.signal.shape == rec.signal.shape
    assert np.array_equal(cond.valid, rec.valid)
    assert np.all(np.isfinite(cond.signal))
    # Causality check on real recording (first 60% prefix)
    n_pre = int(round(rec.signal.shape[0] * 0.6))
    rec_pre = Recording(
        recording_id=rec.recording_id,
        modality=rec.modality,
        path=rec.path,
        signal=rec.signal[:n_pre].copy(),
        valid=rec.valid[:n_pre].copy(),
        fs=rec.fs,
        channels=rec.channels,
        resolution=rec.resolution.copy(),
        markers=rec.markers,
        info=rec.info,
    )
    cond_pre = condition_recording(rec_pre, cfg)
    diff = np.max(np.abs(cond.signal[:n_pre] - cond_pre.signal))
    scale = np.max(np.abs(cond.signal[:n_pre]))
    assert diff / scale <= float(cfg["tests"]["causality_rel_tol"])
