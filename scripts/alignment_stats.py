"""Token alignment across tokenizers: sample tokenizations and the share of positions that align.

Only tokenizers are loaded, no model. Writes results/alignment_stats.json:
  samples  for two short texts, the (start, end) character span of every token under each tokenizer
  stats    on the 520 fitting texts (answers of Qwen2.5-1.5B to MATH and NQ training prompts), for each
           pair of tokenizers: tokens per side and the number of shared end offsets (first token excluded)
"""
import json
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

HERE = Path(__file__).parent
RES = HERE.parent / "results"
TOKS = {"Qwen2.5": "Qwen/Qwen2.5-0.5B-Instruct", "SmolLM2": "HuggingFaceTB/SmolLM2-135M",
        "Gemma-3": "google/gemma-3-270m"}
SAMPLES = ["The discriminant of x^2 - 49 is 196.", "The Eiffel Tower is located in Paris."]
MAX_LENGTH = 512


def spans(tok, text):
    off = tok(text, return_offsets_mapping=True, add_special_tokens=False, truncation=True,
              max_length=MAX_LENGTH)["offset_mapping"]
    return [(s, e) for s, e in off if e > s]


def ends(sp):
    return {e for _, e in sp[1:]}  # the first token is excluded, as in weightmap/align.py


def main():
    toks = {k: AutoTokenizer.from_pretrained(v) for k, v in TOKS.items()}
    texts = []
    for name in ("gen_L_math_train.json", "gen_L_nq_train.json"):
        texts += [r["out"] for r in json.loads((RES / "exp1" / name).read_text())]
    out: dict[str, Any] = {"tokenizers": TOKS, "samples": [], "n_texts": len(texts), "stats": {}}
    for text in SAMPLES:
        out["samples"].append({"text": text, "spans": {k: spans(t, text) for k, t in toks.items()}})
    sp = {k: [spans(t, x) for x in texts] for k, t in toks.items()}
    names = list(toks)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            na = sum(len(ends(s)) for s in sp[a])
            nb = sum(len(ends(s)) for s in sp[b])
            shared = sum(len(ends(x) & ends(y)) for x, y in zip(sp[a], sp[b]))
            out["stats"][f"{a} | {b}"] = {"tokens_a": na, "tokens_b": nb, "shared": shared,
                                          "share_of_a": round(shared / na, 4), "share_of_b": round(shared / nb, 4)}
    (RES / "alignment_stats.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["stats"], indent=1))
    for s in out["samples"]:
        for k, v in s["spans"].items():
            print(k, "|".join(s["text"][a:b] for a, b in v))


if __name__ == "__main__":
    main()
