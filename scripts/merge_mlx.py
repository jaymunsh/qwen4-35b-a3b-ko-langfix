#!/usr/bin/env python3
"""Merge an lm_head LoRA (PEFT format) into a quantized MLX model and write a new model folder.

Only the shard that holds lm_head is rewritten. Every other file is symlinked to the source
(or copied with --copy), so the source model is never modified.

v2 merge: W' = quantize(dequantize(W) + scale * B @ A). Rows where the correction is exactly zero
keep the original packed weight, scales and biases bit for bit.

Example:
    python scripts/merge_mlx.py ~/models/Qwen4-35B-A3B-4bit adapter ~/models/Qwen4-35B-A3B-4bit-langfix-ko-only
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import mlx.core as mx

KEY_A = "base_model.model.lm_head.lora_A.weight"
KEY_B = "base_model.model.lm_head.lora_B.weight"


def merge_lm_head(tensors, A, B, scale, group_size, bits):
    """Return new (weight, scales, biases) for lm_head. A: (r, in), B: (out, r)."""
    w, s, b = tensors["lm_head.weight"], tensors["lm_head.scales"], tensors["lm_head.biases"]
    W = mx.dequantize(w, s, b, group_size=group_size, bits=bits).astype(mx.float32)
    delta = (B.astype(mx.float32) @ A.astype(mx.float32)) * scale
    q, qs, qb = mx.quantize(W + delta, group_size=group_size, bits=bits)
    touched = mx.any(B != 0, axis=1, keepdims=True)  # rows with a non-zero correction
    return (mx.where(touched, q, w),
            mx.where(touched, qs.astype(s.dtype), s),
            mx.where(touched, qb.astype(b.dtype), b))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path, help="source MLX model folder (quantized)")
    p.add_argument("adapter", type=Path, help="PEFT adapter folder (adapter_model.safetensors + adapter_config.json)")
    p.add_argument("out", type=Path, help="new model folder (must not exist)")
    p.add_argument("--copy", action="store_true", help="copy unchanged files instead of symlinking them")
    args = p.parse_args()

    cfg = json.loads((args.adapter / "adapter_config.json").read_text())
    if cfg.get("target_modules") != ["lm_head"]:
        raise SystemExit("only lm_head adapters are supported")
    scale = cfg["lora_alpha"] / cfg["r"]
    q = json.loads((args.model / "config.json").read_text())["quantization"]
    shard = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]["lm_head.weight"]

    args.out.mkdir(parents=True)  # refuse to overwrite
    for f in sorted(args.model.iterdir()):
        if f.name == shard or f.name.startswith("."):
            continue
        if args.copy:
            shutil.copy2(f, args.out / f.name)
        else:
            os.symlink(f.resolve(), args.out / f.name)

    ad = mx.load(str(args.adapter / "adapter_model.safetensors"))
    tensors, meta = mx.load(str(args.model / shard), return_metadata=True)
    new = merge_lm_head(tensors, ad[KEY_A], ad[KEY_B], scale, q["group_size"], q["bits"])
    tensors["lm_head.weight"], tensors["lm_head.scales"], tensors["lm_head.biases"] = new
    mx.save_safetensors(str(args.out / shard), tensors, metadata=meta)
    print(f"wrote {args.out / shard} (scale={scale}, group_size={q['group_size']}, bits={q['bits']})")


if __name__ == "__main__":
    main()
