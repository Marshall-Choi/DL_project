"""NumPy integer reference for full INT8 with *per-channel* activation scales (RQ2).

quantize/int_ref.py::forward_full_int8 takes one activation scale per layer. The
98.72% setting uses one scale per channel (docs/ROUNDING.md step 5), so this module
spells that arithmetic out for the bit-exact check against engine/.
It lives in scripts/ so quantize/ stays untouched; if Muryeol Choi adds the same thing to
quantize/int_ref.py, the C++ engine should be checked against that one instead.

Arithmetic contract (the C++ engine does exactly this, in this order):
    x_q[c]  = clip(round_half_even(float64(x[c]) / float64(s_in[c])), -128, 127)
    acc_c   = sum_{dy,dx} int32(x_q[c]) * int32(w_q[oc, c])        (int32, per input channel)
    mult_c  = float32(float64(s_in[c]) * float64(s_w[oc]))
    total   = 0f;  for c ascending:  total = total + float32(acc_c) * mult_c   (float32)
    y[oc]   = total + bias[oc]                                           (float32)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from quantize.int_ref import max_pool2d_nchw

LAYERS = ("conv1", "conv2", "conv3", "conv4", "conv5")
ACT_NAMES = ("in", "conv1", "conv2", "conv3", "conv4")


class PerChannelPackage:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.layers = {
            n: {
                "weight_q": np.load(self.root / n / "weight_q.npy"),
                "scale_w": np.load(self.root / n / "scale_w.npy").astype(np.float32).reshape(-1),
                "bias_fp": np.load(self.root / n / "bias_fp.npy").astype(np.float32).reshape(-1),
            }
            for n in LAYERS
        }
        act_dir = self.root / self.manifest.get("act_scales_dir", "act_scales")
        self.act = {n: np.load(act_dir / f"{n}.npy").astype(np.float32).reshape(-1) for n in ACT_NAMES}


def has_per_channel_acts(root: Path) -> bool:
    return (Path(root) / "act_scales" / "in.npy").is_file()


def _quant_per_channel(x: np.ndarray, s: np.ndarray) -> np.ndarray:
    """docs/ROUNDING.md step 1: round half to even, then clip to [-128, 127], then cast.

    Not quantize/rounding.py::quantize_symmetric: that casts to int32 *before* clipping,
    so |x / scale| >= 2**31 overflows (e.g. 1.0 / 7.9e-11 becomes -128 instead of 127).
    The p99.9 package has such near-zero scales on channels that were dead during
    calibration (conv2: 3, conv3: 1), so the difference is reachable.
    """
    q = np.round(x.astype(np.float64) / s.reshape(1, -1, 1, 1).astype(np.float64))
    return np.clip(q, -128, 127).astype(np.int8)


def conv2d_int8_per_channel(x_q: np.ndarray, layer: dict, s_in: np.ndarray) -> np.ndarray:
    """x_q int8 (N,C,H,W) -> float32 (N,O,H',W') following the module contract."""
    w_q = layer["weight_q"].astype(np.int32)
    sw = layer["scale_w"]
    bias = layer["bias_fp"]
    n, c_in, h, w = x_q.shape
    out_c, _, kh, kw = w_q.shape
    ho, wo = h - kh + 1, w - kw + 1
    x32 = x_q.astype(np.int32)

    total = np.zeros((n, out_c, ho * wo), dtype=np.float32)
    for c in range(c_in):
        # cols: (N, kh*kw, ho*wo) for this input channel
        cols = np.empty((n, kh * kw, ho * wo), dtype=np.int32)
        k = 0
        for dy in range(kh):
            for dx in range(kw):
                cols[:, k] = x32[:, c, dy : dy + ho, dx : dx + wo].reshape(n, -1)
                k += 1
        w_c = w_q[:, c].reshape(out_c, kh * kw)  # (O, kh*kw)
        acc_c = np.einsum("ok,nkp->nop", w_c, cols, dtype=np.int64)
        if np.abs(acc_c).max(initial=0) >= 2**31:
            raise OverflowError("int32 accumulator overflow")
        acc_c = acc_c.astype(np.int32)
        mult_c = (np.float64(s_in[c]) * sw.astype(np.float64)).astype(np.float32)  # (O,)
        total = total + acc_c.astype(np.float32) * mult_c.reshape(1, -1, 1)
    y = total + bias.reshape(1, -1, 1)
    return y.reshape(n, out_c, ho, wo).astype(np.float32, copy=False)


def forward_full_int8_per_channel(
    pkg: PerChannelPackage, x: np.ndarray, *, dump: dict | None = None
) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    s = pkg.act["in"]
    x_q = _quant_per_channel(x, s)
    if dump is not None:
        dump["input_q"] = x_q
    for lname, pool in (("conv1", True), ("conv2", True), ("conv3", True), ("conv4", False)):
        y = np.maximum(conv2d_int8_per_channel(x_q, pkg.layers[lname], s), np.float32(0))
        if pool:
            y = max_pool2d_nchw(y)
        s = pkg.act[lname]
        x_q = _quant_per_channel(y, s)
        if dump is not None:
            dump[f"after_{lname}_q"] = x_q
    logits = conv2d_int8_per_channel(x_q, pkg.layers["conv5"], s).reshape(x.shape[0], -1)
    if dump is not None:
        dump["logits"] = logits
    return logits
