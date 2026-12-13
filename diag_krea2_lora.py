#!/usr/bin/env python3
"""
diag_krea2_lora.py - 30-second health check for an ai-toolkit / Krea2 LoRA.

Answers the only question that matters when a trained LoRA "has no visible effect":

    Did lora_B (lora_up) actually move off zero during training?

lora_up is initialised to ZERO.  If it is still ~0 in the saved file, the LoRA
was *never trained* (a training-path bug) and no amount of inference tweaking
will help.  If lora_B is clearly non-zero but the LoRA still does nothing, the
problem is on the inference side (wrong base variant, wrong trigger word, or the
loader silently dropping keys).

Usage
-----
    python diag_krea2_lora.py path/to/lora.safetensors
    python diag_krea2_lora.py path/to/lora.safetensors --log train.log
    python diag_krea2_lora.py path/to/lora.safetensors --json out.json

Works with just `safetensors` + `numpy` (no torch needed). Torch is used if
present only to load .pt files (not required here).

Exit codes: 0 = healthy, 2 = lora_B is (near) all-zero -> training bug,
            3 = weak / under-trained, 4 = partial zeroing of lora_B
            (fp16 gradient underflow without loss scaling) -> training bug,
            1 = could not inspect.
"""

import argparse
import json
import math
import os
import re
import sys

# ----------------------------------------------------------------------------
# tensor backend: prefer numpy, fall back to torch
# ----------------------------------------------------------------------------
try:
    import numpy as np
    _HAVE_NUMPY = True
except Exception:  # pragma: no cover
    np = None
    _HAVE_NUMPY = False


# ----------------------------------------------------------------------------
# Dependency-free .safetensors reader (numpy only).
#
# Format: 8-byte LE u64 header length N, then N bytes of JSON header, then the
# raw tensor buffer. Each tensor's data_offsets are relative to the buffer start.
# This lets the script run on a bare machine with just numpy installed.
# ----------------------------------------------------------------------------
_ST_DTYPES = {
    "F64": "<f8", "F32": "<f4", "F16": "<f2",
    "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "i1",
    "U8": "u1", "BOOL": "?",
}


class _RawHandle:
    def __init__(self, path):
        with open(path, "rb") as fh:
            blob = fh.read()
        if len(blob) < 8:
            raise ValueError("file too small to be safetensors")
        n = int.from_bytes(blob[:8], "little")
        self._header = json.loads(blob[8:8 + n].decode("utf-8"))
        self._data = blob[8 + n:]
        self._meta = self._header.pop("__metadata__", {}) or {}

    def keys(self):
        return list(self._header.keys())

    def metadata(self):
        return self._meta

    def get_tensor(self, name):
        info = self._header[name]
        b0, b1 = info["data_offsets"]
        raw = self._data[b0:b1]
        dt = info["dtype"]
        shape = info["shape"]
        if dt == "BF16":
            # reinterpret 16-bit as the high half of a float32
            u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            return u.view(np.float32).reshape(shape)
        if dt not in _ST_DTYPES:
            # unknown (e.g. float8): return raw bytes so zero-detection still works
            return np.frombuffer(raw, dtype="u1")
        return np.frombuffer(raw, dtype=_ST_DTYPES[dt]).reshape(shape)


def _open_safetensors(path):
    if _HAVE_NUMPY:
        try:
            from safetensors import safe_open
            return safe_open(path, framework="numpy")
        except Exception:
            return _RawHandle(path)
    from safetensors import safe_open
    return safe_open(path, framework="pt")


def _to_numpy(t):
    if _HAVE_NUMPY:
        return t
    return t.detach().float().cpu().numpy()


def _fro(t):
    """Frobenius norm without importing numpy when possible."""
    if _HAVE_NUMPY:
        return float(np.linalg.norm(t.astype(np.float64)))
    return float(t.double().norm())


def _absmax(t):
    if _HAVE_NUMPY:
        return float(np.max(np.abs(t))) if t.size else 0.0
    return float(t.abs().max()) if t.numel() else 0.0


def _mean_abs(t):
    if _HAVE_NUMPY:
        return float(np.mean(np.abs(t))) if t.size else 0.0
    return float(t.abs().mean()) if t.numel() else 0.0


# ----------------------------------------------------------------------------
def pair_lora_keys(keys):
    """Return list of (base, a_key, b_key) for every LoRA module.

    Handles both peft (lora_A / lora_B) and legacy (lora_down / lora_up) names.
    """
    by_base = {}
    for k in keys:
        for a_tag, b_tag in (("lora_A", "lora_B"), ("lora_down", "lora_up")):
            m = re.match(r"^(.*)\." + a_tag + r"\.weight$", k)
            if m:
                by_base.setdefault(m.group(1), {})["a"] = k
                break
            m = re.match(r"^(.*)\." + b_tag + r"\.weight$", k)
            if m:
                by_base.setdefault(m.group(1), {})["b"] = k
                break
    pairs = []
    for base, d in sorted(by_base.items()):
        if "a" in d and "b" in d:
            pairs.append((base, d["a"], d["b"]))
    return pairs


def parse_loss_curve(log_path):
    """Pull loss values out of an ai-toolkit training log."""
    vals = []
    pat = re.compile(r"loss[^0-9eE+\-]*([0-9]+\.?[0-9]*[eE][+\-]?[0-9]+|[0-9]+\.?[0-9]*)")
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if "loss" not in line.lower():
                    continue
                m = pat.search(line)
                if m:
                    try:
                        vals.append(float(m.group(1)))
                    except ValueError:
                        pass
    except OSError as e:
        return None, f"could not read log: {e}"
    if len(vals) < 4:
        return vals, "too few loss values to judge a curve"
    head = vals[:max(3, len(vals) // 10)]
    tail = vals[-max(3, len(vals) // 10):]
    h = sum(head) / len(head)
    t = sum(tail) / len(tail)
    return vals, (h, t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="LoRA .safetensors")
    ap.add_argument("--log", help="optional training log to read the loss curve from")
    ap.add_argument("--json", help="write a machine-readable summary here")
    ap.add_argument("--top", type=int, default=8, help="show this many strongest/weakest modules")
    args = ap.parse_args()

    if not os.path.isfile(args.path):
        print("ERROR: file not found:", args.path)
        return 1

    try:
        f = _open_safetensors(args.path)
        keys = list(f.keys())
        meta = dict(f.metadata() or {})
    except Exception as e:
        print("ERROR: could not open safetensors:", e)
        return 1

    print("=" * 78)
    print("file:", args.path)
    print("size: %.2f MB" % (os.path.getsize(args.path) / 1e6))
    print("tensors:", len(keys))

    # ---- metadata -----------------------------------------------------------
    step = None
    ti = meta.get("training_info")
    if isinstance(ti, str):
        try:
            ti = json.loads(ti)
        except Exception:
            ti = None
    if isinstance(ti, dict):
        step = ti.get("step")
        print("training_info:", json.dumps(ti)[:300])
    if step is not None:
        print("trained step:", step)
    base_hint = None
    for k in ("ss_base_model_version", "base_model", "model", "ss_sd_model_name", "ss_network_module"):
        if k in meta:
            print("%-24s %s" % (k + ":", str(meta[k])[:200]))
    # try to spot the variant in any metadata value
    blob = " ".join(str(v) for v in meta.values()).lower()
    if "turbo" in blob:
        base_hint = "turbo"
    elif "raw" in blob:
        base_hint = "raw"

    # ---- key format ---------------------------------------------------------
    print("-" * 78)
    prefixed = sum(1 for k in keys if k.startswith("diffusion_model."))
    bad_prefix = [k for k in keys if k.startswith("lora_") or "diffusion_model.diffusion_model" in k]
    print("keys starting with 'diffusion_model.': %d / %d" % (prefixed, len(keys)))
    if bad_prefix:
        print("!! WARNING: %d keys have a broken prefix, e.g.:" % len(bad_prefix))
        for k in bad_prefix[:3]:
            print("     ", k)
    print("sample keys:")
    for k in keys[:4]:
        print("     ", k)

    # ---- lora_B health ------------------------------------------------------
    pairs = pair_lora_keys(keys)
    print("-" * 78)
    print("LoRA module pairs (A+B):", len(pairs))
    if not pairs:
        print("!! No A/B pairs found. This file does not look like a LoRA.")
        return 1

    rows = []
    for base, ak, bk in pairs:
        A = _to_numpy(f.get_tensor(ak))
        B = _to_numpy(f.get_tensor(bk))
        # B is (out, r); A is (r, in)
        b_absmax = _absmax(B)
        b_fro = _fro(B)
        b_scale = b_fro / math.sqrt(B.size) if B.size else 0.0
        a_fro = _fro(A)
        # effective delta magnitude ~ ||B A||_F <= ||B|| ||A|| (proxy, cheap)
        delta_upper = b_fro * a_fro
        # rms of the merged delta W += B @ A  (entries of B@A are sums of
        # rank products, so rms ~= sqrt(rank) * rms(B) * rms(A))
        in_f = A.shape[1] if A.ndim == 2 else max(A.size, 1)
        rank = A.shape[0] if A.ndim == 2 else 1
        a_rms = a_fro / math.sqrt(A.size) if A.size else 0.0
        delta_rms = math.sqrt(rank) * a_rms * b_scale
        # reference weight rms: measured on the real Krea2 DiT (blocks 0/9/16/
        # 21/27, all 8 projections) the trained weights sit at ~0.042 per
        # element, and it is roughly independent of fan_in. (Using the
        # kaiming-init formula here was 4x too optimistic.)
        base_rms = 0.042
        rows.append(dict(
            name=base, A=ak, B=bk,
            b_shape=list(B.shape), a_shape=list(A.shape),
            b_absmax=b_absmax, b_fro=b_fro, b_rms=b_scale,
            a_rms=a_rms,
            delta_upper=delta_upper,
            rel=(delta_rms / base_rms if base_rms else 0.0),
        ))

    global_max = max(r["b_absmax"] for r in rows)
    zero_mods = [r["name"] for r in rows if r["b_absmax"] == 0.0]
    near_zero = [r["name"] for r in rows if 0.0 < r["b_absmax"] < 1e-6]
    live = [r for r in rows if r["b_absmax"] >= 1e-6]

    print("global max |lora_B| : %.6e" % global_max)
    print("modules with lora_B exactly 0 : %d / %d" % (len(zero_mods), len(rows)))
    if near_zero:
        print("modules with 0 < |lora_B| < 1e-6 : %d" % len(near_zero))

    if live:
        live_sorted = sorted(live, key=lambda r: r["b_rms"], reverse=True)
        # per-block coverage: catches the "only block 0 trains" failure directly
        per_block = {}
        for r in rows:
            m = re.search(r"blocks\.(\d+)", r["name"])
            b = int(m.group(1)) if m else -1
            d = per_block.setdefault(b, [0, 0])
            d[1] += 1
            if r["b_absmax"] >= 1e-6:
                d[0] += 1
        print("-" * 78)
        print("per-block coverage (trained/total, |lora_B| >= 1e-6):")
        cells = ["b%d:%d/%d" % (b, per_block[b][0], per_block[b][1])
                 for b in sorted(per_block)]
        for i in range(0, len(cells), 8):
            print("  " + "  ".join(cells[i:i + 8]))
        dead_blocks = [b for b in sorted(per_block) if per_block[b][0] == 0]
        if dead_blocks:
            print("  blocks with NO trained module:", dead_blocks)
        print("-" * 78)
        print("effective strength  ||B@A||rms / ||W||rms")
        rels = sorted(r["rel"] for r in live)
        med = rels[len(rels) // 2]
        p90 = rels[int((len(rels) - 1) * 0.9)]
        print("  median %.3f%%   p90 %.3f%%   max %.3f%%" % (
            med * 100, p90 * 100, rels[-1] * 100))

        # Calibration data measured with this exact script on real, working
        # Krea2 LoRAs (rank 32, ai-toolkit):
        #   DarkGhibli          4500 steps -> median 0.255%
        #   Vision Vanguard     5000 steps -> median 0.290%
        #   ber2da1             3000 steps -> median 0.681%
        #   light               7000 steps -> median 2.306%
        # So ~0.25% is the "starts to be usable" line and 0.6%+ is strong.
        if med < 0.0005:
            advice = "VERY EARLY - expect no visible effect yet."
        elif med < 0.0015:
            advice = ("WEAK - at most a hint of the trigger, roughly 1/5 of a "
                      "usable LoRA.")
        elif med < 0.0025:
            advice = ("GETTING THERE - the trigger may just start to show; "
                      "still under the usual usable level.")
        elif med < 0.0060:
            advice = ("USABLE - in the range of published Krea2 LoRAs; the "
                      "trigger should be visible at strength 1.0.")
        else:
            advice = ("STRONG - clearly visible, and possibly over-trained. "
                      "Try strength 0.7-0.9 at inference.")
        print("  STRENGTH: " + advice)
        print("  reference medians: 0.255% (4500 steps), 0.290% (5000), "
              "0.681% (3000), 2.306% (7000)")
        if step and med > 0:
            try:
                step_num = int(step)
            except (TypeError, ValueError):
                step_num = 0
            if step_num > 0 and med < 0.0025:
                # delta amplitude grows sub-linearly in step count; measured
                # refs bracket the exponent at ~0.75-1.0. Show both ends.
                lo = int(step_num * (0.0025 / med) ** 1.0)
                hi = int(step_num * (0.0025 / med) ** (1.0 / 0.75))
                print("  to reach ~0.25%%: roughly %d-%d total steps "
                      "(+%d-%d more)" % (min(lo, hi), max(lo, hi),
                                         min(lo, hi) - step_num,
                                         max(lo, hi) - step_num))
        print("-" * 78)
        print("strongest trained modules (by lora_B RMS):")
        for r in live_sorted[:args.top]:
            print("  %-58s B:%s rms=%.3e max=%.3e" % (
                r["name"], "x".join(map(str, r["b_shape"])), r["b_rms"], r["b_absmax"]))
        if len(live_sorted) > args.top:
            print("weakest trained modules:")
            for r in live_sorted[-min(args.top, len(live_sorted) - args.top):]:
                print("  %-58s B:%s rms=%.3e max=%.3e" % (
                    r["name"], "x".join(map(str, r["b_shape"])), r["b_rms"], r["b_absmax"]))

    # ---- loss curve ---------------------------------------------------------
    loss_summary = None
    if args.log:
        print("-" * 78)
        vals, extra = parse_loss_curve(args.log)
        if isinstance(extra, tuple):
            h, t = extra
            loss_summary = dict(n=len(vals), first=h, last=t)
            print("loss: n=%d  first~%.4g  last~%.4g  change=%+.1f%%" % (
                len(vals), h, t, 100.0 * (t - h) / (abs(h) + 1e-12)))
        else:
            print("loss:", extra, "(n=%d)" % (len(vals or [])))

    # ---- verdict ------------------------------------------------------------
    print("=" * 78)
    verdict = None
    code = 0
    zero_frac = (len(zero_mods) / len(rows)) if rows else 0.0
    if global_max == 0.0:
        verdict = "DEAD: every lora_B is exactly zero -> this LoRA was NEVER trained."
        code = 2
    elif global_max < 1e-6:
        verdict = "DEAD-ish: lora_B is numerically ~0 -> the LoRA never learned."
        code = 2
    elif zero_mods and zero_frac > 0.10:
        verdict = (("BROKEN (gradient starvation): %d/%d modules have lora_B == 0 while "
                    "others trained. lora_B is zero-initialised and Adam moves any param "
                    "whose gradient is non-zero, so an exact 0.0 means those layers got a "
                    "gradient of exactly 0 on every step. On Krea2 this is fp16 gradient "
                    "underflow: train.dtype=float16 with no loss scaling flushes every "
                    "gradient below ~6e-8 to 0 (the block gates / softmax attention produce "
                    "gradients that small). Fix the toolkit (fp16 GradScaler) and retrain "
                    "from scratch; inference tweaks cannot help.") % (len(zero_mods), len(rows)))
        code = 4
    elif global_max < 1e-3:
        verdict = "WEAK: lora_B moved but is tiny -> under-trained / lr too low / too few steps."
        code = 3
    else:
        verdict = ("HEALTHY: lora_B is clearly non-zero (max=%.3e). The weights DID train. "
                   "If you still see no effect, the problem is on the inference side: "
                   "wrong base variant (raw vs turbo), missing trigger word, or the loader "
                   "silently dropping keys." % global_max)
        code = 0
    print("VERDICT:", verdict)
    if base_hint:
        print("base variant found in metadata:", base_hint,
              "-> make sure you apply the LoRA to the SAME variant.")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(dict(
                file=args.path, step=step, verdict=verdict,
                global_max_abs_b=global_max, modules=len(rows),
                zero_modules=len(zero_mods), base_hint=base_hint,
                loss=loss_summary, rows=rows,
            ), fh, indent=2)
        print("wrote", args.json)
    return code


if __name__ == "__main__":
    sys.exit(main())
