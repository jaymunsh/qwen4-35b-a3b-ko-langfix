"""Self-checks. Run: python tests/test_langfix.py  (or pytest tests/)

Always runs: synthetic merge test, script classifier, adapter shape/config, figure data sanity.
Optional checks against real files (skipped unless the env var is set):
  LANGFIX_LORA=<folder with original peft adapter_model.safetensors>   -> c19 identity
  LANGFIX_MODEL=<MLX 4bit model folder> LANGFIX_REF_SHARD=<ko-only-v2 model-00007-of-00007.safetensors>
                                                                        -> merged shard is identical
  LANGFIX_TOKENIZER=<tokenizer.json>                                    -> components.csv reproduced
"""
import csv
import filecmp
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_components import components_table, load_ab, token_script  # noqa: E402
from merge_mlx import KEY_A, KEY_B, merge_lm_head  # noqa: E402


def test_merge_keeps_zero_rows():
    mx.random.seed(0)
    W = mx.random.normal((8, 128))
    w, s, b = mx.quantize(W, group_size=64, bits=4)
    A = mx.random.normal((1, 128)).astype(mx.bfloat16)
    B = mx.array([[0.0], [-4.8], [0.0], [-1.8], [0.0], [0.0], [-0.8], [0.0]]).astype(mx.bfloat16)
    t = {"lm_head.weight": w, "lm_head.scales": s, "lm_head.biases": b}
    nw, ns, nb = merge_lm_head(t, A, B, 1.0, 64, 4)
    zero = np.array(B.astype(mx.float32))[:, 0] == 0
    for new, old in ((nw, w), (ns, s), (nb, b)):
        assert np.array_equal(np.array(new)[zero], np.array(old)[zero])  # untouched rows: same bits
    W_old = mx.dequantize(w, s, b, group_size=64, bits=4)
    W_new = mx.dequantize(nw, ns, nb, group_size=64, bits=4)
    want = np.array(B.astype(mx.float32) @ A.astype(mx.float32))[~zero]
    got = np.array(W_new - W_old)[~zero]
    assert np.corrcoef(want.ravel(), got.ravel())[0, 1] > 0.9  # correction survives requantization


def test_token_script():
    assert token_script(" 한국어") == "hangul"
    assert token_script("话题") == "cjk"
    assert token_script(" return") == "latin"
    assert token_script("カタ") == "katakana"
    assert token_script("１２") == "none"
    assert token_script("Ａ") == "latin"  # FULLWIDTH LATIN ... counts as latin


def test_adapter_files():
    cfg = json.loads((ROOT / "adapter/adapter_config.json").read_text())
    assert (cfg["r"], cfg["lora_alpha"], cfg["target_modules"]) == (1, 1, ["lm_head"])
    assert cfg["base_model_name_or_path"] == "Qwen/Qwen4-35B-A3B"
    a = mx.load(str(ROOT / "adapter/adapter_model.safetensors"))
    assert a[KEY_A].shape == (1, 2048) and a[KEY_B].shape == (248320, 1)
    assert a[KEY_A].dtype == a[KEY_B].dtype == mx.bfloat16
    A, B = load_ab(ROOT / "adapter")
    labels = np.array(["hangul", "cjk", "hiragana", "katakana", "cyrillic", "thai", "arabic", "hebrew", "devanagari", "greek", "latin", "other", "none"] * 19102)[:B.shape[0]]
    t = components_table(A, B, labels)
    assert t[0]["min_value"] == -4.812 and t[0]["tokens_suppressed"] == 214724


def test_figure_data():
    rows = list(csv.DictReader(open(ROOT / "data/requests.csv")))
    retest = [r for r in rows if r["test"] == "retest"]
    assert len(retest) == 120
    ko = [float(r["tok_s"]) for r in retest if r["variant"] == "original" and r["category"] == "ko"]
    assert len(ko) == 24 and round(sum(ko) / 24, 1) == 64.7


def test_c19_identity_with_original():
    src = os.environ.get("LANGFIX_LORA")
    if not src:
        print("  skip (set LANGFIX_LORA)")
        return
    o = mx.load(str(Path(src) / "adapter_model.safetensors"))
    a = mx.load(str(ROOT / "adapter/adapter_model.safetensors"))
    assert mx.array_equal(a[KEY_A], o[KEY_A][19:20]).item()
    assert mx.array_equal(a[KEY_B], o[KEY_B][:, 19:20]).item()
    f32 = lambda x: x.astype(mx.float32)  # noqa: E731
    assert mx.array_equal(f32(a[KEY_B]) @ f32(a[KEY_A]), f32(o[KEY_B][:, 19:20]) @ f32(o[KEY_A][19:20])).item()


def test_merge_matches_reference_shard():
    model, ref = os.environ.get("LANGFIX_MODEL"), os.environ.get("LANGFIX_REF_SHARD")
    if not (model and ref):
        print("  skip (set LANGFIX_MODEL and LANGFIX_REF_SHARD)")
        return
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "merged"
        subprocess.run([sys.executable, str(ROOT / "scripts/merge_mlx.py"), model, str(ROOT / "adapter"), str(out)], check=True)
        shard = out / Path(ref).name
        a, b = mx.load(str(shard)), mx.load(ref)
        assert a.keys() == b.keys()
        assert all(a[k].dtype == b[k].dtype and mx.array_equal(a[k], b[k]).item() for k in a)
        assert filecmp.cmp(shard, ref, shallow=False)


def test_components_csv_reproduced():
    src, tok = os.environ.get("LANGFIX_LORA"), os.environ.get("LANGFIX_TOKENIZER")
    if not (src and tok):
        print("  skip (set LANGFIX_LORA and LANGFIX_TOKENIZER)")
        return
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "c.csv"
        subprocess.run([sys.executable, str(ROOT / "scripts/analyze_components.py"), src, tok, "-o", str(out)], check=True)
        assert filecmp.cmp(out, ROOT / "data/components.csv", shallow=False)
        subprocess.run([sys.executable, str(ROOT / "scripts/analyze_components.py"), str(ROOT / "adapter"), tok,
                        "--levels", "0", "-o", str(out)], check=True)
        got = [r[:6] for r in csv.reader(open(out))]
        want = [r[:6] for r in csv.reader(open(ROOT / "data/c19_levels.csv"))]
        assert got == want


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("all ok")
