r"""Inspect raw EMG recordings: validation, DC-offset checks, int16 rails, line-noise SNR, and minimal raw plots.

Usage:
    .\.venv\Scripts\python.exe -I -u preprocessing/EMG/inspect_raw.py [--config preprocessing/EMG/config.yaml]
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
    count_int16_rails,
    detect_line_noise,
    load_config,
    load_emg_manifest_rows,
    load_emg_recording,
    load_tables,
)


def plot_raw_summary(rec, k0: int, k1: int, cfg: dict, out_dir: Path) -> None:
    diag = cfg["diagnostics"]
    fs = rec.fs
    win_n = int(round(float(diag["waveform_window_s"]) * fs))
    cues = rec.markers["pos_orig"][np.isin(rec.markers["toe"], [11, 21, 31, 41, 51, 61, 91, 101])]
    start = max(k0, int(cues[0]) - 1 - int(fs)) if len(cues) else k0
    stop = min(k1, start + win_n)
    t = (np.arange(start, stop) - start) / fs

    fig, axes = plt.subplots(len(rec.channels), 1, figsize=(11, 8), sharex=True)
    for ci, (ax, ch) in enumerate(zip(axes, rec.channels)):
        ax.plot(t, rec.signal[start:stop, ci] / 1000.0, linewidth=0.5, color="#1f4e79")
        ax.set_ylabel(f"{ch}\n(mV)", fontsize=8)
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("Time from window start (s)")
    fig.suptitle(f"Raw EMG waveform (data-v1): {rec.recording_id} [kept segment, signed uV -> mV]")
    fig.tight_layout()
    fig.savefig(out_dir / f"raw_waveform_{rec.recording_id}.png", dpi=int(diag["dpi"]))
    plt.close(fig)

    nperseg = int(round(float(diag["welch_segment_s"]) * fs))
    f, pxx = ss.welch(rec.signal[k0:k1], fs=fs, window=diag["welch_window"], nperseg=nperseg, axis=0)
    mask = (f >= float(diag["psd_fmin_hz"])) & (f <= float(diag["psd_fmax_hz"]))
    fig, ax = plt.subplots(figsize=(10, 5))
    for ci, ch in enumerate(rec.channels):
        ls = "--" if ch == cfg["data_constraints"]["reference_channel"] else "-"
        ax.semilogy(f[mask], pxx[mask, ci], linewidth=0.9, linestyle=ls, label=ch)
    ax.axvline(45.0, color="crimson", linestyle=":", linewidth=1.0, label="~45 Hz author LP")
    ax.axvline(60.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7, label="60 Hz mains")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (µV²/Hz)")
    ax.set_title(f"Raw EMG Welch PSD: {rec.recording_id}")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / f"raw_psd_{rec.recording_id}.png", dpi=int(diag["dpi"]))
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect raw EMG recordings (data-v1 sample).")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--profile", default=None)
    ap.add_argument("--plot-all", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, profile=args.profile)
    data_root = REPO_ROOT / cfg["paths"]["data_root"]
    fig_dir = REPO_ROOT / cfg["paths"]["figures_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)

    tables = load_tables(data_root)
    segs_df = tables["segments"]
    rows = load_emg_manifest_rows(data_root, cfg)
    diag = cfg["diagnostics"]

    plot_targets = {r["recording_id"] for r in rows} if args.plot_all else {
        "sub23_ses1_reaching_realMove",
        "sub12_ses1_multigrasp_realMove",
    }

    summary = []
    for row in rows:
        rec_dir = data_root / row["relative_path"]
        rec = load_emg_recording(rec_dir, cfg)
        seg = segs_df[segs_df["recording_id"] == rec.recording_id].iloc[0]
        k0 = int(round(float(seg["start_s"]) * rec.fs))
        k1 = int(round(float(seg["end_s"]) * rec.fs))
        xk = rec.signal[k0:k1]

        line = detect_line_noise(
            xk,
            fs=rec.fs,
            line_freqs_hz=diag["line_check_freqs_hz"],
            nperseg=int(round(float(diag["welch_segment_s"]) * rec.fs)),
            window=diag["welch_window"],
        )
        rails = count_int16_rails(rec_dir, rec.valid, rec.channels)
        ch_stats = {}
        for ci, ch in enumerate(rec.channels):
            x = rec.signal[:, ci]
            ch_stats[ch] = {
                "min_mv": round(float(np.nanmin(x) / 1e3), 3),
                "max_mv": round(float(np.nanmax(x) / 1e3), 3),
                "mean_mv": round(float(np.nanmean(xk[:, ci]) / 1e3), 3),
                "std_uv": round(float(np.nanstd(xk[:, ci])), 2),
                "pct_negative": round(100.0 * float((x < 0).mean()), 2),
                "sample0_uv": round(float(x[0]), 2),
                "int16_rails": rails[ch],
            }
        total_rails = sum(v["n_min_-32768"] + v["n_max_+32767"] for v in rails.values())
        entry = {
            "recording_id": rec.recording_id,
            "shape": list(rec.signal.shape),
            "fs": rec.fs,
            "channels": list(rec.channels),
            "n_missing": int((~rec.valid).sum()),
            "int16_rails_total": int(total_rails),
            "int16_rails_note": (
                "+32767 marks BBCI per-channel peak scaling (1.000001*max|x|/32767), not guaranteed clipping; "
                "see reports/int16_peak_scan.md"
            ),
            "line_noise": line,
            "channels_stats": ch_stats,
        }
        summary.append(entry)
        print(
            f"{rec.recording_id:32s} shape={rec.signal.shape} fs={rec.fs:g} "
            f"missing={entry['n_missing']} rails={total_rails} "
            f"60Hz={line['60Hz']['max_vs_20_30hz_db']:+.1f}dB (SNR {line['60Hz']['max_snr_db']:+.1f}dB)"
        )
        if rec.recording_id in plot_targets:
            plot_raw_summary(rec, k0, k1, cfg, fig_dir)

    out_json = REPO_ROOT / cfg["paths"]["output_root"] / "raw_inspection_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved inspection summary: {out_json}")
    print(f"Saved raw plots in: {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
