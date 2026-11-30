"""Per-token mapping: does reasoning pass through the map if L's mapped state is fed to S at every decoding step?

The transplant in s4/q3b writes Map(h_L) into S only over the prompt. Here S and L (3B) decode together:
at each step L reads the same tokens (S's own output), its layer-match[a] state is mapped by the closed-form
ridge map (results/exp1_3b/maps.pt) and blended into S's layer-a output for the new token:
    h_S <- (1 - beta) h_S + beta Map(h_L)
Sink tokens (norm > 5x the row's prompt median) are left alone, as in the transplant.
Control: a random linear map with the same Frobenius norm and the same bias (perturbation without content).
Problems: from the 110-problem test slice of q3b_quick.py, the 3B-only targets (3B right, S wrong) and the
problems S already solves (damage check). Greedy, 512 tokens. No training.

Run:  WM_L=Qwen/Qwen2.5-3B-Instruct WM_OUT=exp1_3b caffeinate -i env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
      PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.4 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3 uv run python per_token.py
"""
import numpy as np
from transformers import DynamicCache
from common import *

TASK, LAYER, BS = "math", 14, 8
CONDS = [("map", 0.0), ("map", 0.1), ("map", 0.3), ("random", 0.3), ("map", 0.6), ("map", 1.0), ("random", 0.6)]
data = split_data(TASK, "test")
order = random.Random(7).sample(data, len(data))
test = order[40:]
S1 = {r["id"]: bool(r["ok"]) for r in read(f"gen_S_{TASK}_test.json")}
L1 = {r["id"]: bool(r["ok"]) for r in read(f"gen_L_{TASK}_test.json")}
items = [d for d in test if (L1[d["id"]] and not S1[d["id"]]) or S1[d["id"]]]
kind = {d["id"]: "target" if not S1[d["id"]] else "damage" for d in items}
log(f"{len(items)} problems: {sum(v == 'target' for v in kind.values())} target, "
    f"{sum(v == 'damage' for v in kind.values())} damage-check")

tokS, S = load(S_NAME)
tokL, L = load(L_NAME)
maps = torch.load(OUT / "maps.pt", weights_only=False)
lL = {int(k): v for k, v in read("layer_match.json").items()}[LAYER]
W, b = (t.float().to(DEV) for t in maps[LAYER])
Wr = torch.randn(W.shape, generator=torch.Generator().manual_seed(0)).to(DEV)
Wr = Wr * (W.norm() / Wr.norm())


@torch.no_grad()
def decode(prompts, method, beta):
    enc = tokS(prompts, return_tensors="pt", padding=True).to(DEV)
    ids, mask = enc.input_ids, enc.attention_mask
    B, use_L = len(prompts), beta > 0
    cS, cL = DynamicCache(), DynamicCache()
    Wm = W if method == "map" else Wr
    st = {"target": None, "med": None}

    def fn(h):
        if st["target"] is None:
            return h
        n = h.float().norm(dim=-1, keepdim=True)
        if st["med"] is None:
            st["med"] = n.median(dim=1, keepdim=True).values
        sink = n > 5 * st["med"]
        return torch.where(sink, h.float(), (1 - beta) * h.float() + beta * st["target"]).to(h.dtype)

    out = torch.empty(B, 0, dtype=torch.long, device=DEV)
    done = torch.zeros(B, dtype=torch.bool, device=DEV)
    cur, cur_mask = ids, mask
    with hook_layer(S, LAYER, fn):
        for step in range(max_new(TASK)):
            pos = (cur_mask.cumsum(-1) - 1).clamp(min=0)[:, -cur.shape[1]:]
            if use_L:
                hs = L.model(input_ids=cur, attention_mask=cur_mask, position_ids=pos, past_key_values=cL,
                             use_cache=True, output_hidden_states=True).hidden_states
                st["target"] = hs[lL + 1].float() @ Wm + b
                del hs
            o = S(input_ids=cur, attention_mask=cur_mask, position_ids=pos, past_key_values=cS, use_cache=True)
            nxt = o.logits[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, tokS.pad_token_id), nxt)
            out = torch.cat([out, nxt[:, None]], 1)
            done |= nxt == tokS.eos_token_id
            done |= nxt == tokS.convert_tokens_to_ids("<|im_end|>")
            if done.all():
                break
            cur = nxt[:, None]
            cur_mask = torch.cat([cur_mask, torch.ones(B, 1, dtype=cur_mask.dtype, device=DEV)], 1)
    return tokS.batch_decode(out, skip_special_tokens=True)


def run(method, beta):
    key = f"{TASK}|pertoken|{method}|{LAYER}|{beta}|{len(items)}|{items[0]['id']}|3B"
    cache_f = OUT / "s4_cache.json"
    cache = json.loads(cache_f.read_text())
    if key in cache:
        return cache[key]
    t0 = time.time()
    outs = []
    for i in range(0, len(items), BS):
        outs += decode([prompt_text(tokS, TASK, d["q"]) for d in items[i:i + BS]], method, beta)
        if DEV == "mps":
            torch.mps.empty_cache()
    oks = [int(correct(TASK, o, d["gold"])) for o, d in zip(outs, items)]
    cache = json.loads(cache_f.read_text())
    cache[key] = oks
    cache_f.write_text(json.dumps(cache))
    log(f"  {key}: acc={np.mean(oks):.3f} [{time.time() - t0:.0f}s]")
    return oks


res = {f"{m}@{b_}": run(m, b_) for m, b_ in CONDS}
groups = {g: [i for i, d in enumerate(items) if kind[d["id"]] == g] for g in ("target", "damage")}
table = {g: {"n": len(ix), **{c: round(float(np.mean([o[i] for i in ix])), 3) for c, o in res.items()}}
         for g, ix in groups.items()}
report = {"layer": LAYER, "L_layer": lL, "n": len(items), "table": table,
          "solved_by_condition_target_ids": {c: [items[i]["id"] for i in groups["target"] if o[i]]
                                             for c, o in res.items()}}
save("per_token_report.json", report)
log(json.dumps(report, indent=1))
