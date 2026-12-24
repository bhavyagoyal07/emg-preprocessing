r"""Run causal EMG conditioning, compare raw vs conditioned signals, and export handoff arrays.

Usage:
    .\.venv\Scripts\python.exe -I -u preprocessing/EMG/run_conditioning.py [--config preprocessing/EMG/config.yaml]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as ss

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from conditioning import (  # noqa: E402
    REPO_ROOT,
    condition_recording,
    config_hash,
    export_conditioned,
    load_config,
    load_emg_manifest_rows,
    load_emg_recording,
    load_tables,
)


def plot_comparison(rec, cond, k0: int, k1: int, cfg: dict, out_dir: Path) -> None:
    diag = cfg["diagnostics"]
    fs = rec.fs
    win_n = int(round(float(diag["waveform_window_s"]) * fs))
    cues = rec.markers["pos_orig"][np.isin(rec.markers["toe"], [11, 21, 31, 41, 51, 61, 91, 101])]
    start = max(k0, int(cues[0]) - 1 - int(fs)) if len(cues) else k0
    stop = min(k1, start + win_n)
    t = (np.arange(start, stop) - start) / fs

    # Side-by-side waveform comparison for EMG_1 and EMG_ref
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True)
    for row_i, ch_name in enumerate(["EMG_1", "EMG_ref"]):
        ci = rec.channels.index(ch_name)
        axes[row_i, 0].plot(t, rec.signal[start:stop, ci] / 1000.0, linewidth=0.5, color="#7f7f7f")
        axes[row_i, 0].set_ylabel(f"{ch_name} raw\n(mV)")
        axes[row_i, 0].grid(True, alpha=0.25)

        axes[row_i, 1].plot(t, cond.signal[start:stop, ci], linewidth=0.5, color="#1f77b4")
        axes[row_i, 1].set_ylabel(f"{ch_name} conditioned\n(µV)")
        axes[row_i, 1].grid(True, alpha=0.25)
    axes[0, 0].set_title("Raw (signed mV, with DC offset)")
    axes[0, 1].set_title(f"Conditioned (causal {cond.parameters['filter']['kind']} {cond.parameters['filter']['hz']} Hz, µV)")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 1].set_xlabel("Time (s)")
    fig.suptitle(f"EMG conditioning comparison: {rec.recording_id}")
    fig.tight_layout()
    fig.savefig(out_dir / f"compare_waveform_{rec.recording_id}.png", dpi=int(diag["dpi"]))
    plt.close(fig)

    # Median Welch PSD before vs after
    nperseg = int(round(float(diag["welch_segment_s"]) * fs))
    f, p_raw = ss.welch(rec.signal[k0:k1, :6], fs=fs, window=diag["welch_window"], nperseg=nperseg, axis=0)
    _, p_cond = ss.welch(cond.signal[k0:k1, :6], fs=fs, window=diag["welch_window"], nperseg=nperseg, axis=0)
    m = (f >= float(diag["psd_fmin_hz"])) & (f <= float(diag["psd_fmax_hz"]))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.semilogy(f[m], np.median(p_raw[m], axis=1), label="Raw (median EMG_1..6)", color="#7f7f7f", linewidth=1.2)
    ax.semilogy(f[m], np.median(p_cond[m], axis=1), label="Conditioned (median EMG_1..6)", color="#1f77b4", linewidth=1.2)
    ax.axvline(45.0, color="crimson", linestyle=":", linewidth=1.0, label="~45 Hz author LP")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (µV²/Hz)")
    ax.set_title(f"Welch PSD before vs after conditioning: {rec.recording_id}")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / f"compare_psd_{rec.recording_id}.png", dpi=int(diag["dpi"]))
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Condition continuous EMG recordings and export handoff outputs.")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--profile", default=None)
    ap.add_argument("--plot-all", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, profile=args.profile)
    data_root = REPO_ROOT / cfg["paths"]["data_root"]
    out_root = REPO_ROOT / cfg["paths"]["output_root"]
    fig_dir = REPO_ROOT / cfg["paths"]["figures_dir"]
    out_root.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    tables = load_tables(data_root)
    segs_df = tables["segments"]
    rows = load_emg_manifest_rows(data_root, cfg)

    plot_targets = {r["recording_id"] for r in rows} if args.plot_all else {
        "sub23_ses1_reaching_realMove",
        "sub12_ses1_multigrasp_realMove",
    }

    manifest_entries = []
    for row in rows:
        rec = load_emg_recording(data_root / row["relative_path"], cfg)
        cond = condition_recording(rec, cfg)
        meta = export_conditioned(cond, out_root)

        seg = segs_df[segs_df["recording_id"] == rec.recording_id].iloc[0]
        k0 = int(round(float(seg["start_s"]) * rec.fs))
        k1 = int(round(float(seg["end_s"]) * rec.fs))
        raw_k = rec.signal[k0:k1, :6]
        cond_k = cond.signal[k0:k1, :6]
        stats = {
            "raw_mean_uv_range": [round(float(raw_k.mean(axis=0).min()), 1), round(float(raw_k.mean(axis=0).max()), 1)],
            "raw_std_uv_median": round(float(np.median(raw_k.std(axis=0))), 2),
            "cond_abs_mean_uv_max": round(float(np.max(np.abs(cond_k.mean(axis=0)))), 4),
            "cond_rms_uv_median": round(float(np.median(np.sqrt(np.mean(cond_k ** 2, axis=0)))), 2),
            "cond_max_abs_uv": round(float(np.max(np.abs(cond_k))), 2),
        }
        meta["comparison_stats_kept_emg1_6"] = stats
        manifest_entries.append(
            {
                "recording_id": rec.recording_id,
                "output_dir": str((out_root / rec.recording_id).relative_to(REPO_ROOT)),
                "shape": meta["shape"],
                "fs": meta["fs"],
                "signal_sha256": meta["sha256"]["signal"],
                "comparison_stats_kept_emg1_6": stats,
            }
        )
        print(
            f"[OK] {rec.recording_id:32s} raw_mean={stats['raw_mean_uv_range']} uV -> "
            f"cond_max|mean|={stats['cond_abs_mean_uv_max']:.4f} uV, "
            f"cond_rms={stats['cond_rms_uv_median']:.2f} uV, "
            f"settle={cond.parameters['filter']['settling_ms']:.1f} ms"
        )
        if rec.recording_id in plot_targets:
            plot_comparison(rec, cond, k0, k1, cfg, fig_dir)

    manifest = {
        "profile": cfg["active_profile"],
        "config_hash": config_hash(cfg),
        "dc_offset_rawdata_confirmed": bool(cfg["dc_offset"]["rawdata_confirmed"]),
        "dc_offset_status": cfg["dc_offset"]["status"],
        "emg_ref_subtracted": False,
        "recordings": manifest_entries,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Exported {len(manifest_entries)} conditioned recordings to {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
