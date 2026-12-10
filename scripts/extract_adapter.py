#!/usr/bin/env python3
"""Keep only selected rank components of the Multilingual-Fix LoRA (lm_head) and save them as a smaller PEFT adapter.

The original adapter has lora_alpha == r, so its PEFT scale is 1.0. The output keeps lora_alpha == r
(here r=1, alpha=1), so B_sub @ A_sub equals the selected components of the original B @ A exactly.

Example:
    python scripts/extract_adapter.py ~/lora/peft adapter --components 19
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx

KEY_A = "base_model.model.lm_head.lora_A.weight"
KEY_B = "base_model.model.lm_head.lora_B.weight"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", type=Path, help="folder with the original adapter_model.safetensors + adapter_config.json")
    p.add_argument("out", type=Path, help="output folder")
    p.add_argument("--components", type=int, nargs="+", default=[19], help="component indices to keep (default: 19 = Korean)")
    args = p.parse_args()

    cfg = json.loads((args.src / "adapter_config.json").read_text())
    if cfg["lora_alpha"] != cfg["r"]:
        raise SystemExit("expected lora_alpha == r (scale 1.0)")
    w = mx.load(str(args.src / "adapter_model.safetensors"))
    idx = mx.array(args.components)
    out = {KEY_A: w[KEY_A][idx], KEY_B: w[KEY_B][:, idx]}  # bf16 slices, no rounding

    args.out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(args.out / "adapter_model.safetensors"), out, metadata={"format": "pt"})
    r = len(args.components)
    cfg.update(r=r, lora_alpha=r)
    (args.out / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"saved r={r} components={args.components} -> {args.out}")


if __name__ == "__main__":
    main()
