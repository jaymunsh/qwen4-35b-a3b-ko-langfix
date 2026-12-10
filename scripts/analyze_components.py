#!/usr/bin/env python3
"""Show what each LoRA component suppresses: per component, the fraction of tokens of each script
whose lora_B value is negative (B[:, c] < 0).

Each token is decoded on its own and labelled by the script of its first alphabetic character
(Unicode name contains HANGUL / CJK / HIRAGANA / ...; other letters -> "other"; no letters -> "none").

Example:
    python scripts/analyze_components.py ~/lora/peft ~/models/Qwen4-35B-A3B-4bit/tokenizer.json -o components.csv
    python scripts/analyze_components.py adapter ~/models/Qwen4-35B-A3B-4bit/tokenizer.json --levels 0
"""
import argparse
import csv
import sys
import unicodedata
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

SCRIPTS = ["hangul", "cjk", "hiragana", "katakana", "cyrillic", "thai", "arabic", "hebrew",
           "devanagari", "greek", "latin"]
LABELS = SCRIPTS + ["other", "none"]


def char_script(ch):
    if not ch.isalpha():
        return None
    name = unicodedata.name(ch, "")
    for s in SCRIPTS:
        if s.upper() in name:
            return s
    return "other"


def token_script(text):
    for ch in text:
        s = char_script(ch)
        if s:
            return s
    return "none"


def load_ab(adapter_dir):
    w = mx.load(str(Path(adapter_dir) / "adapter_model.safetensors"))
    A = np.array(w["base_model.model.lm_head.lora_A.weight"].astype(mx.float32))
    B = np.array(w["base_model.model.lm_head.lora_B.weight"].astype(mx.float32))
    return A, B


def r4(x):
    return round(float(x), 4)


def components_table(A, B, labels):
    rows = []
    for c in range(A.shape[0]):
        neg = B[:, c] < 0
        row = {"component": c, "A_norm": r4(np.linalg.norm(A[c])), "min_value": round(float(B[:, c].min()), 3),
               "tokens_suppressed": int(neg.sum())}
        for s in LABELS:
            row[f"suppressed_frac_{s}"] = r4(neg[labels == s].mean())
        rows.append(row)
    return rows


def levels_table(b, labels):
    rows = []
    for v in sorted(set(np.round(b[b < 0], 3))):
        m = np.round(b, 3) == v
        rows.append({"value": f"{v:.3f}", "tokens": int(m.sum()), "hangul": int((m & (labels == "hangul")).sum()),
                     "cjk": int((m & (labels == "cjk")).sum()), "latin": int((m & (labels == "latin")).sum()),
                     "other_scripts": int((m & ~np.isin(labels, ["hangul", "cjk", "latin"])).sum())})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("adapter", help="PEFT adapter folder (adapter_model.safetensors)")
    p.add_argument("tokenizer", help="tokenizer.json of the base model")
    p.add_argument("--levels", type=int, metavar="C", help="instead, count tokens per mask value of component C")
    p.add_argument("-o", "--out", help="CSV output path (default: stdout)")
    args = p.parse_args()

    A, B = load_ab(args.adapter)
    tok = Tokenizer.from_file(args.tokenizer)
    labels = np.array([token_script(tok.decode([i])) for i in range(B.shape[0])])
    rows = levels_table(B[:, args.levels], labels) if args.levels is not None else components_table(A, B, labels)

    f = open(args.out, "w", newline="") if args.out else sys.stdout
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    main()
