r"""Unit and acceptance tests for Swastik's downstream EMG module.

Run with:
    .\.venv\Scripts\python.exe -m pytest preprocessing/EMG/test_downstream.py -v
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_downstream as rd  # noqa: E402
from conditioning import load_config as load_conditioning_config  # noqa: E402

DOWN_CFG = HERE / "downstream_config.yaml"
UP_CFG = HERE / "config.yaml"


def test_no_noncausal_filtering_in_downstream() -> None:
    forbidden = {"filtfilt", "sosfiltfilt"}
    tree = ast.parse((HERE / "run_downstream.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden:
            pytest.fail(f"run_downstream.py references forbidden non-causal function {node.id}")
        if isinstance(node, ast.Attribute) and node.attr in forbidden:
            pytest.fail(f"run_downstream.py calls forbidden non-causal attribute {node.attr}")


def test_causal_envelope_and_antialias_prefix_agreement() -> None:
    cfg = rd.load_downstream_config(DOWN_CFG)
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((20000, 6))
    v = np.ones_like(x, dtype=bool)
    n_pre = 12000
    n_pre_ds = n_pre // int(cfg["envelope"]["downsample_factor"])

    env_full, set_full = rd.causal_envelope(x, v, 2500.0, cfg)
    env_pre, set_pre = rd.causal_envelope(x[:n_pre], v[:n_pre], 2500.0, cfg)
    assert np.max(np.abs(env_full[:n_pre_ds] - env_pre)) / np.max(np.abs(env_full[:n_pre_ds])) <= 1e-9
    assert np.array_equal(set_full[:n_pre_ds], set_pre)

    aa_full, aas_full = rd.causal_antialias_decimate(x, v, 2500.0, cfg)
    aa_pre, aas_pre = rd.causal_antialias_decimate(x[:n_pre], v[:n_pre], 2500.0, cfg)
    assert np.max(np.abs(aa_full[:n_pre_ds] - aa_pre)) / np.max(np.abs(aa_full[:n_pre_ds])) <= 1e-9
    assert np.array_equal(aas_full[:n_pre_ds], aas_pre)


def test_antialias_attenuates_high_freq_data_v2_tone() -> None:
    """A 200 Hz tone (>125 Hz Nyquist at 250 Hz) must be strongly attenuated before decimation."""
    cfg = rd.load_downstream_config(DOWN_CFG)
    fs = 2500.0
    t = np.arange(25000, dtype=np.float64) / fs
    x = (np.sin(2 * np.pi * 30.0 * t) + np.sin(2 * np.pi * 200.0 * t))[:, None]
    v = np.ones_like(x, dtype=bool)

    y_ds, set_ds = rd.causal_antialias_decimate(x, v, fs, cfg)
    # After settling, measure 200 Hz tone alone vs 30 Hz tone alone
    x30 = np.sin(2 * np.pi * 30.0 * t)[:, None]
    x200 = np.sin(2 * np.pi * 200.0 * t)[:, None]
    y30, _ = rd.causal_antialias_decimate(x30, v, fs, cfg)
    y200, _ = rd.causal_antialias_decimate(x200, v, fs, cfg)
    s0 = int(np.nonzero(~set_ds[:, 0])[0][0]) + 100
    gain_db = 20.0 * np.log10(np.sqrt(np.mean(y200[s0:] ** 2)) / np.sqrt(np.mean(y30[s0:] ** 2)))
    assert gain_db < -25.0, f"Expected >25 dB attenuation of 200 Hz tone, got {gain_db:.1f} dB"
    assert np.isfinite(y_ds).all()


def test_feature_values_nan_returns_nan_for_all_features() -> None:
    x = np.full((50, 2), np.nan)
    x[:, 1] = np.sin(np.linspace(0, 10 * np.pi, 50))
    feats = rd.feature_values(x)
    assert set(feats) == set(rd.ENVELOPE_FEATURES) | set(rd.SIGNED_FEATURES)
    for name, vals in feats.items():
        assert np.isnan(vals[0]), f"{name} returned {vals[0]} instead of NaN on all-NaN column"
        assert np.isfinite(vals[1]), f"{name} should be finite on valid column"

    # Single NaN inside a column must also yield NaN for all features (no partial/zero leakage)
    x_part = x[:, 1:2].copy()
    x_part[10, 0] = np.nan
    for name, vals in rd.feature_values(x_part).items():
        assert np.isnan(vals[0]), f"{name} leaked value across NaN sample"


def test_mask_and_settling_propagation() -> None:
    cfg = rd.load_downstream_config(DOWN_CFG)
    rng = np.random.default_rng(7)
    x = rng.standard_normal((20000, 6))
    v = np.ones_like(x, dtype=bool)
    up_settle = np.zeros_like(x, dtype=bool)
    up_settle[:500, :] = True
    v[5000:8000, 2] = False
    x[~v] = np.nan

    env_ds, env_set = rd.causal_envelope(x, v, 2500.0, cfg, upstream_settling=up_settle)
    aa_ds, aa_set = rd.causal_antialias_decimate(x, v, 2500.0, cfg, upstream_settling=up_settle)
    assert np.array_equal(np.isnan(env_ds), ~v[::10])
    assert np.array_equal(np.isnan(aa_ds), ~v[::10])
    assert env_set[0, 0] and aa_set[0, 0]
    assert env_set[800, 2] and aa_set[800, 2]


def test_window_zc_ssc_come_from_signed_emg_not_envelope(tmp_path: Path) -> None:
    down_out = REPO_ROOT / "data" / "processed" / "emg_downstream"
    win_csv = down_out / "emg_window_features.csv"
    if not win_csv.is_file():
        pytest.skip("Local downstream output not generated yet")
    df = pd.read_csv(win_csv)
    sub = df[df["recording_id"] == "sub23_ses1_reaching_realMove"]
    # On signed 20-45 Hz EMG in a 200 ms window (50 samples @ 250 Hz), ZC should be ~10-16, not 0-1
    assert sub["zc_EMG_1"].median() >= 5.0
    assert sub["ssc_EMG_1"].median() >= 5.0
    assert np.isfinite(sub[["zc_EMG_1", "ssc_EMG_1", "rms_EMG_1", "mav_EMG_1"]].to_numpy()).all()
    # Upstream expected_fs guard matches config
    up = load_conditioning_config(UP_CFG)
    assert float(up["data_constraints"]["expected_fs_hz"]) == 2500.0
