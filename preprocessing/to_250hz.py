"""Shared 2500 Hz -> 250 Hz decimation for EEG, EMG and EOG (preprocessing v1).

    from to_250hz import to_250hz, LOOKAHEAD_MS
    y = to_250hz(x)          # x: float (T,) or (T, C) at 2500 Hz, NaN = missing; y: float64, ceil(T/10) samples

This is exactly the decimation of the EEG cache (tools/convert_eeg.py), imported from that script:
  - coefficients h: the 441-tap symmetric FIR saved in reports/decimation_filter.npz (convert_eeg.FILTER_NPZ);
    on import they are checked to be identical to convert_eeg.design_filter(), symmetric and of odd length;
  - call: scipy.signal.resample_poly(x, 1, convert_eeg.DECIM, window=h, padtype=convert_eeg.PADTYPE), per channel;
  - alignment: 0-based output sample k <-> input sample 10k; output length ceil(T/10).

Look-ahead: output sample k uses input samples 10k-220 .. 10k+220, i.e. 220 samples = 88 ms of future input.
Edges: padtype='line' extends the signal along the straight line through the FIRST and the LAST input sample, so
the first and the last 22 output samples (windows reaching past either end) depend on both end samples.

Missing samples (NaN): an output sample is NaN when any input sample in its window [10k-220, 10k+220] (inside the
recording) is NaN. Because the 'line' extension uses both end samples, the edge outputs at BOTH ends are also NaN
when the first or the last input sample is NaN. Missing samples are never filled in the output; inside this
function they are set to 0 only so that resample_poly can run, and every output they reach is set back to NaN.
EMG and EOG preprocessing must use this function, so that all modalities share the EEG cache's time base.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import scipy.signal as ss

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import convert_eeg as _ce  # noqa: E402  (constants and design_filter only; importing has no side effects)

FS_IN = float(_ce.FS_ORIG)
FS_OUT = float(_ce.FS_CACHE)
DECIM = int(_ce.DECIM)
PADTYPE = str(_ce.PADTYPE)


def _load_h() -> np.ndarray:
    with np.load(_ce.FILTER_NPZ, allow_pickle=False) as z:
        h = np.ascontiguousarray(z["h"], dtype=np.float64)
    if h.ndim != 1 or h.size % 2 != 1 or h.size != _ce.NUMTAPS:
        raise RuntimeError(f"decimation filter: unexpected shape {h.shape} (expected odd length {_ce.NUMTAPS})")
    if not np.array_equal(h, h[::-1]):
        raise RuntimeError("decimation filter is not symmetric")
    if not np.array_equal(h, _ce.design_filter()):
        raise RuntimeError("reports/decimation_filter.npz differs from tools/convert_eeg.design_filter()")
    if np.any(h == 0):
        raise RuntimeError("decimation filter has zero taps; the NaN window rule assumes every tap is non-zero")
    return h


H = _load_h()
H.setflags(write=False)
H_SHA256 = hashlib.sha256(np.ascontiguousarray(H, dtype="<f8").tobytes()).hexdigest()
HALF = (H.size - 1) // 2                      # 220 input samples
LOOKAHEAD_S = HALF / FS_IN                    # 0.088 s
LOOKAHEAD_MS = LOOKAHEAD_S * 1000.0           # 88.0 ms
N_EDGE_OUT = -(-HALF // DECIM)                # 22 output samples at each end reach past the recording


def out_length(n_in: int) -> int:
    return -(-int(n_in) // DECIM)


def _window_bounds(n_in: int):
    k = np.arange(out_length(n_in), dtype=np.int64)
    lo, hi = DECIM * k - HALF, DECIM * k + HALF       # inclusive input range of output k
    return lo, hi


def _one_channel(x: np.ndarray) -> np.ndarray:
    miss = np.isnan(x)
    if not miss.any():
        return ss.resample_poly(x, 1, DECIM, window=H, padtype=PADTYPE)
    n = x.size
    n_out = out_length(n)
    if miss.all():
        return np.full(n_out, np.nan)
    y = ss.resample_poly(np.where(miss, 0.0, x), 1, DECIM, window=H, padtype=PADTYPE)
    lo, hi = _window_bounds(n)
    cs = np.concatenate(([0], np.cumsum(miss, dtype=np.int64)))
    touched = (cs[np.clip(hi + 1, 0, n)] - cs[np.clip(lo, 0, n)]) > 0
    if miss[0] or miss[-1]:
        touched |= (lo < 0) | (hi > n - 1)
    y[touched] = np.nan
    return y


def to_250hz(x, fs_in: float = FS_IN) -> np.ndarray:
    """Decimate 2500 Hz -> 250 Hz with the EEG cache's FIR and alignment; NaN-aware (see module docstring)."""
    if float(fs_in) != FS_IN:
        raise ValueError(f"to_250hz: input rate {fs_in} Hz, expected {FS_IN:g} Hz")
    a = np.asarray(x)
    if a.dtype.kind != "f":
        raise ValueError(f"to_250hz: expected a float array in physical units, got {a.dtype}")
    if a.ndim not in (1, 2):
        raise ValueError(f"to_250hz: expected (T,) or (T, C), got shape {a.shape}")
    if a.shape[0] <= 2 * HALF:
        raise ValueError(f"to_250hz: {a.shape[0]} samples is shorter than the filter ({H.size} taps)")
    if np.isinf(a).any():
        raise ValueError("to_250hz: infinite input values")
    a = a.astype(np.float64, copy=False)
    if a.ndim == 1:
        return _one_channel(np.ascontiguousarray(a))
    out = np.empty((out_length(a.shape[0]), a.shape[1]), dtype=np.float64)
    for c in range(a.shape[1]):
        out[:, c] = _one_channel(np.ascontiguousarray(a[:, c]))
    return out
