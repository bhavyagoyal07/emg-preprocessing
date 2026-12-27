r"""Acceptance tests for preprocessing/EMG/envelope_pipeline.py (Requirements 1-10).

Run with:
    .\.venv\Scripts\python.exe -m pytest preprocessing/EMG/test_envelope_pipeline.py -v
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
PREPROC = HERE.parent
REPO_ROOT = HERE.parents[1]
for _p in (str(HERE), str(PREPROC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import envelope_pipeline as ep  # noqa: E402
from conditioning import (  # noqa: E402
    ConditioningError,
    causal_sosfilt_stream_step,
    condition_recording,
    design_filter_sos,
    detect_artifacts,
    load_config,
)
from load_data import Recording  # noqa: E402
from to_250hz import HALF, LOOKAHEAD_MS, N_EDGE_OUT, out_length, to_250hz  # noqa: E402

CONFIG_PATH = HERE / "config.yaml"
CHANNELS = ("EMG_1", "EMG_2", "EMG_3", "EMG_4", "EMG_5", "EMG_6", "EMG_ref")
MUSCLES = CHANNELS[:6]


def _synth_recording(rid: str = "sub99_ses1_reaching_realMove", n: int = 50000, seed: int = 11) -> Recording:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / 2500.0
    dc = np.array([12000.0, 15000.0, -4000.0, 8000.0, 10000.0, 6000.0, -2000.0])
    sig = dc[None, :] + 5.0 * rng.standard_normal((n, 7))
    # Inject a clean 30 Hz muscle burst from t=2.5s to 4.5s on EMG_1
    b = (t >= 2.5) & (t < 4.5)
    sig[b, 0] += 80.0 * np.sin(2 * np.pi * 30.0 * t[b])
    valid = np.ones((n, 7), dtype=bool)
    markers = {
        "pos_orig": np.array([250, 5000, 15000, 49500], dtype=np.int64),  # cue @2.0s, code8 @6.0s
        "toe": np.array([13, 11, 8, 14], dtype=np.int64),
        "source": np.array(["misc", "mrk", "mrk", "misc"]),
    }
    return Recording(
        recording_id=rid,
        modality="emg",
        path=Path("."),
        signal=sig,
        valid=valid,
        fs=2500.0,
        channels=CHANNELS,
        resolution=np.full(7, 0.5, dtype=np.float64),
        markers=markers,
        info={"status": "OK"},
    )


def _synth_tables(rid: str, condition: str = "realMove") -> dict[str, pd.DataFrame]:
    return {
        "trials": pd.DataFrame([{
            "trial_id": f"{rid}_t001",
            "recording_id": rid,
            "subject": 99,
            "session": 1,
            "task": "reaching",
            "condition": condition,
            "cue_code": 11,
            "class_name": "Forward",
            "class_id": 0,
            "class_name_canonical": "Forward",
            "trial_index_in_class": 1,
            "cue_sample_orig": 5000,
            "cue_sample_250": 500,
            "end_sample_250": 1500,
            "cue_to_end_s": 4.0,
            "segment_id": f"{rid}_seg0",
            "late_end": False,
            "shared_recording": "",
            "condition_check": "",
            "window_clipped": False,
            "mi_emg_active_trial": pd.NA if condition == "realMove" else False,
        }]),
        "segments": pd.DataFrame([{
            "recording_id": rid,
            "segment_id": f"{rid}_seg0",
            "status": "KEPT",
            "kind": "closed",
            "start_sample_250": 25.0,
            "end_sample_250": 4950,
            "start_s": 0.1,
            "end_s": 19.8,
            "n_trials": 1,
            "cue_counts": "{}",
            "reason": "",
        }]),
        "unlabeled_intervals": pd.DataFrame(columns=[
            "interval_id", "recording_id", "segment_id", "start_sample_250", "end_sample_250",
            "duration_s", "start_is_segment_start", "previous_8_is_standalone", "note",
        ]),
    }


def test_no_noncausal_filtering_in_any_emg_module() -> None:
    forbidden = {"filtfilt", "sosfiltfilt"}
    for py in HERE.glob("*.py"):
        if py.name.startswith("test_"):
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in forbidden:
                pytest.fail(f"{py.name} references {node.id}")
            if isinstance(node, ast.Attribute) and node.attr in forbidden:
                pytest.fail(f"{py.name} calls {node.attr}")


def test_streaming_filter_state_continuity() -> None:
    """Chunked streaming with zi -> zf must match single-pass sosfilt for both HPF and 5 Hz envelope."""
    cfg = load_config(CONFIG_PATH, profile="data-v1")
    rng = np.random.default_rng(3)
    x = 12000.0 + 30.0 * rng.standard_normal(10000)

    # HPF
    sos_hp, _ = design_filter_sos(cfg, 2500.0)
    y_full, _ = causal_sosfilt_stream_step(x, sos_hp, zi=None, init="first_sample")
    chunks = [x[:1337], x[1337:5000], x[5000:7777], x[7777:]]
    ys, zi = [], None
    for ch in chunks:
        yc, zi = causal_sosfilt_stream_step(ch, sos_hp, zi=zi, init="first_sample")
        ys.append(yc)
    assert np.max(np.abs(y_full - np.concatenate(ys))) / np.max(np.abs(y_full)) <= 1e-12

    # Envelope 5 Hz LPF
    sos_env, _, _ = ep.design_envelope_sos(cfg, 2500.0)
    xa = np.abs(y_full)
    e_full, _ = causal_sosfilt_stream_step(xa, sos_env, zi=None, init="first_sample")
    es, zi = [], None
    for s0, s1 in ((0, 1337), (1337, 5000), (5000, 7777), (7777, 10000)):
        ec, zi = causal_sosfilt_stream_step(xa[s0:s1], sos_env, zi=zi, init="first_sample")
        es.append(ec)
    assert np.max(np.abs(e_full - np.concatenate(es))) / np.max(np.abs(e_full)) <= 1e-12


def test_prefix_causality_2500hz_and_to_250hz_interior() -> None:
    cfg = load_config(CONFIG_PATH, profile="data-v1")
    rec_full = _synth_recording(n=50000)
    n_pre = int(round(50000 * 0.6))
    rec_pre = Recording(
        recording_id=rec_full.recording_id, modality=rec_full.modality, path=rec_full.path,
        signal=rec_full.signal[:n_pre].copy(), valid=rec_full.valid[:n_pre].copy(),
        fs=rec_full.fs, channels=rec_full.channels, resolution=rec_full.resolution.copy(),
        markers=rec_full.markers, info=rec_full.info,
    )
    cf = condition_recording(rec_full, cfg)
    cp = condition_recording(rec_pre, cfg)
    af, _ = detect_artifacts(cf.signal[:, :6], cf.valid[:, :6], cf.fs, cfg)
    ap, _ = detect_artifacts(cp.signal[:, :6], cp.valid[:, :6], cp.fs, cfg)
    ef, sf, _ = ep.extract_rectified_envelope(cf.signal[:, :6], cf.valid[:, :6], cf.fs, cfg, cf.settling_mask[:, :6])
    ep_, sp, _ = ep.extract_rectified_envelope(cp.signal[:, :6], cp.valid[:, :6], cp.fs, cfg, cp.settling_mask[:, :6])

    # Strictly causal at 2500 Hz
    assert np.max(np.abs(cf.signal[:n_pre] - cp.signal)) / np.max(np.abs(cf.signal[:n_pre])) <= 1e-9
    assert np.array_equal(af[:n_pre], ap)
    assert np.max(np.abs(ef[:n_pre] - ep_)) / np.max(np.abs(ef[:n_pre])) <= 1e-9
    assert np.array_equal(sf[:n_pre], sp)

    # to_250hz.py: linear-phase FIR (88 ms look-ahead); interior samples agree to <=1e-9
    ds_f, ds_meta = ep.downsample_with_project_helper(ef, 2500.0)
    ds_p, _ = ep.downsample_with_project_helper(ep_, 2500.0)
    assert ds_meta["strictly_causal"] is False
    assert ds_meta["lookahead_ms"] == 88.0 == LOOKAHEAD_MS
    assert ds_f.shape == (out_length(50000), 6)
    sl = slice(N_EDGE_OUT, ds_p.shape[0] - N_EDGE_OUT)
    assert np.max(np.abs(ds_f[sl] - ds_p[sl])) / np.max(np.abs(ds_f[sl])) <= 1e-9


def test_to_250hz_alignment_antialias_and_nan_mask() -> None:
    fs = 2500.0
    n = 25001  # odd length tests ceil(T/10)
    t = np.arange(n, dtype=np.float64) / fs
    x30 = np.sin(2 * np.pi * 30.0 * t)[:, None]
    x200 = np.sin(2 * np.pi * 200.0 * t)[:, None]
    y30 = to_250hz(x30, fs_in=fs)
    y200 = to_250hz(x200, fs_in=fs)
    assert y30.shape == (out_length(n), 1)
    # Exact k <-> 10k alignment in the interior
    assert np.max(np.abs(y30[30:-30, 0] - x30[300:-300:10, 0])) < 5e-3
    # Anti-aliasing attenuation >= 80 dB at 200 Hz
    atten_db = 20.0 * np.log10(np.sqrt(np.mean(y200[30:-30] ** 2)) / np.sqrt(np.mean(y30[30:-30] ** 2)))
    assert atten_db < -80.0
    # NaN propagation touches [10k - HALF, 10k + HALF]
    xn = x30.copy()
    xn[10000, 0] = np.nan
    yn = to_250hz(xn, fs_in=fs)
    assert np.isnan(yn[1000, 0])
    assert np.isnan(yn[(10000 - HALF) // 10 + 1, 0])


def test_artifact_detection_marks_without_modifying_signal() -> None:
    cfg = load_config(CONFIG_PATH, profile="data-v1")
    x = np.zeros((5000, 6), dtype=np.float64)
    x[1000, 0] = 800.0         # amplitude + step artifact
    x[2000:4000, 2] = 5.0      # flatline artifact
    x_orig = x.copy()
    valid = np.ones_like(x, dtype=bool)
    valid[500:600, 1] = False
    x[~valid] = np.nan
    mask, _ = detect_artifacts(x, valid, 2500.0, cfg)
    assert mask[1000, 0]
    assert mask[3500, 2]
    assert not mask[500:600, 1].any()      # missing data stays separate from artifact_mask
    assert np.array_equal(np.isnan(x), ~valid)
    assert x[1000, 0] == x_orig[1000, 0]   # never replaced or interpolated


def test_resting_levels_exclude_ses3_artifacts_and_activity_distinguishes_states(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH, profile="data-v1")
    rec_me = _synth_recording("sub99_ses1_reaching_realMove")
    rec_mi = _synth_recording("sub99_ses1_reaching_MI", seed=99)
    # Remove burst from MI so MI should return not_detected
    rec_mi.signal[:, 0] = 12000.0 + 5.0 * np.random.default_rng(99).standard_normal(rec_mi.signal.shape[0])

    tables = {
        k: pd.concat([_synth_tables("sub99_ses1_reaching_realMove", "realMove")[k],
                      _synth_tables("sub99_ses1_reaching_MI", "MI")[k]], ignore_index=True)
        for k in ("trials", "segments", "unlabeled_intervals")
    }
    items = []
    for r in (rec_me, rec_mi):
        c = condition_recording(r, cfg)
        a, _ = detect_artifacts(c.signal[:, :6], c.valid[:, :6], c.fs, cfg)
        e, s, _ = ep.extract_rectified_envelope(c.signal[:, :6], c.valid[:, :6], c.fs, cfg, c.settling_mask[:, :6])
        items.append({
            "recording_id": r.recording_id, "fs": r.fs, "channels": MUSCLES,
            "env_2500": e, "valid_2500": c.valid[:, :6], "artifact_2500": a,
            "settling_2500": s, "markers": c.markers,
        })

    # Session 3 must fail loudly during calibration
    bad_item = dict(items[0], recording_id="sub99_ses3_reaching_realMove")
    with pytest.raises(ConditioningError, match="session 3"):
        ep.fit_resting_levels([bad_item], tables, cfg)

    resting = ep.fit_resting_levels(items, tables, cfg)
    rp = tmp_path / "resting_levels.json"
    ep.save_resting_levels(resting, rp)
    loaded = ep.load_resting_levels(rp)
    assert loaded == resting

    # Activity detection: ME detected, MI not_detected, masked trial insufficient_data
    t_me = ep.detect_trial_activity(
        items[0]["env_2500"], items[0]["valid_2500"], items[0]["artifact_2500"], items[0]["settling_2500"],
        tables["trials"][tables["trials"]["recording_id"] == rec_me.recording_id],
        loaded["subjects"]["sub99"], 2500.0, cfg, MUSCLES,
    )
    assert t_me.iloc[0]["activity_status"] == "detected"
    assert 0.4 <= float(t_me.iloc[0]["onset_latency_s"]) <= 0.8

    t_mi = ep.detect_trial_activity(
        items[1]["env_2500"], items[1]["valid_2500"], items[1]["artifact_2500"], items[1]["settling_2500"],
        tables["trials"][tables["trials"]["recording_id"] == rec_mi.recording_id],
        loaded["subjects"]["sub99"], 2500.0, cfg, MUSCLES,
    )
    assert t_mi.iloc[0]["activity_status"] == "not_detected"
    assert bool(t_mi.iloc[0]["arm_moved"]) is False
    assert bool(t_mi.iloc[0]["mi_emg_active_trial"]) is False  # original flag preserved

    # Insufficient valid data (all masked in search window)
    all_bad = np.zeros_like(items[0]["valid_2500"], dtype=bool)
    t_ins = ep.detect_trial_activity(
        items[0]["env_2500"], all_bad, items[0]["artifact_2500"], items[0]["settling_2500"],
        tables["trials"][tables["trials"]["recording_id"] == rec_me.recording_id],
        loaded["subjects"]["sub99"], 2500.0, cfg, MUSCLES,
    )
    assert t_ins.iloc[0]["activity_status"] == "insufficient_data"
    assert pd.isna(t_ins.iloc[0]["arm_moved"])

    # Verify resting calibration actually excludes artifact-marked samples
    items_art = [dict(items[0], env_2500=items[0]["env_2500"].copy(), artifact_2500=items[0]["artifact_2500"].copy())]
    # Poison the first 1000 samples of EMG_1 in the reaching rest window (code8@15000 + 2.0s = 20000)
    items_art[0]["env_2500"][20000:21000, 0] = 99999.0
    items_art[0]["artifact_2500"][20000:21000, 0] = True
    r_clean = ep.fit_resting_levels([items[0]], tables, cfg)["subjects"]["sub99"]["channels"]["EMG_1"]
    r_art = ep.fit_resting_levels(items_art, tables, cfg)["subjects"]["sub99"]["channels"]["EMG_1"]
    assert r_art["n_valid_samples"] == r_clean["n_valid_samples"] - 1000
    assert r_art["rest_median_uv"] < 100.0
