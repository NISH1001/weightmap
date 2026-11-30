"""Fold the dark-memory unlock into the recipient's weights: no donor at runtime.

scripts/dark_memory.py writes Map(donor key) into the recipient at the last subject token, with the donor running.
Here the same effect is written into one weight matrix of the recipient, the MLP down-projection of decoder
layer lr-1 (its output adds to hidden_states[lr], where the unlock writes), in closed form:
  rows   a_i  = the down_proj input (MLP activation) of the recipient at fact i's last subject token
  target d_i  = Map(donor key_i) - recipient key_i   (train-split misses: donor knows, recipient does not)
  keep rows  a = activation at the last prompt token of every train fact, and at the subject token of train
             facts the recipient knows, with target 0 (so the edit stays quiet elsewhere)
  dW = A^T (A A^T + lam I)^-1 D   (dense ridge, dual form), weight += dW^T; optionally truncated to rank 32.
Map = the closed-form ridge map from dark_memory.py (fitted on train facts both models know), depth 0.4.
lam is chosen on validation subjects (unlocked val misses minus lost val known facts).
Reported on test subjects, which the edit never saw:
  test misses (all / dark / absent), test known facts kept (damage), and train misses (the edit set, in-sample).
Controls: the same edit with the targets shuffled across the edit rows (same size, wrong content);
the runtime unlock with the donor (reference). No training.

Run:  caffeinate -i env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.4 \
      PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3 uv run python scripts/fold_unlock.py
"""
import gc
import json
import random
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from weightmap import linalg
from weightmap.models import default_device, empty_cache

HERE = Path(__file__).parent
OUT = HERE.parent / "results" / "fold_unlock_results.json"
MODELS = {"qwen3b": "Qwen/Qwen2.5-3B-Instruct", "qwen1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
          "qwen0.5b": "Qwen/Qwen2.5-0.5B-Instruct"}
DONOR, RECIPIENTS, DEPTH = "qwen3b", ["qwen0.5b", "qwen1.5b"], 0.4
PER_REL, BS, N_SHOT, MAX_CANDS = 200, 32, 3, 50
GRID = (1e-3, 1e-2, 1e-1, 1.0)
LAM_C = (1e-3, 1e-2, 1e-1, 1.0)   # lam = c * mean squared row norm of A
RANK = 32
DEV = default_device()
rng = random.Random(0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- facts (same sampling and split as dark_memory.py)
ds = load_dataset("NeelNanda/counterfact-tracing", split="train")
by_rel = {}
for r in ds:
    by_rel.setdefault(r["relation_id"], []).append(r)
facts = []
for rel in sorted(by_rel):
    rows = by_rel[rel]
    rng.shuffle(rows)
    facts += [{"rel": rel, "prompt": r["prompt"], "subject": r["subject"].strip(), "answer": r["target_true"]}
              for r in rows[:PER_REL] if r["subject"].strip() in r["prompt"]]
for i, f in enumerate(facts):
    f["id"] = i
subjects = sorted({f["subject"] for f in facts})
rng.shuffle(subjects)
n_s = len(subjects)
part = {s: ("train" if k < 0.6 * n_s else "val" if k < 0.75 * n_s else "test") for k, s in enumerate(subjects)}
split = {s: torch.tensor([f["id"] for f in facts if part[f["subject"]] == s]) for s in ("train", "val", "test")}
log(len(facts), "facts")


def load(name):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "right"
    return tok, AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(DEV).eval()


def free(model):
    del model
    gc.collect(); empty_cache(torch.device(DEV))


@torch.no_grad()
def last_argmax(model, tok, prompts):
    out = []
    for i in range(0, len(prompts), BS):
        enc = tok(prompts[i:i + BS], return_tensors="pt", padding=True).to(DEV)
        lg = model(**enc).logits
        last = enc["attention_mask"].sum(1) - 1
        out.append(lg[torch.arange(len(last), device=DEV), last].argmax(-1).cpu())
        del lg
    return torch.cat(out)


@torch.no_grad()
def model_pass(key, model=None, tok=None):
    """zero-shot correctness, keys at the last subject token, dark checks; for recipients also the down_proj
    input of layer lr-1 at the subject token and at the last prompt token"""
    tok, model = (tok, model) if model is not None else load(MODELS[key])
    n = model.config.num_hidden_layers
    lr = round(DEPTH * n)
    ans = torch.tensor([tok(f["answer"], add_special_tokens=False).input_ids[0] for f in facts])
    pos = []
    for f in facts:
        enc = tok(f["prompt"], return_offsets_mapping=True, add_special_tokens=True)
        start = f["prompt"].index(f["subject"]); end = start + len(f["subject"])
        pos.append([t for t, (a, b) in enumerate(enc["offset_mapping"]) if b > start and a < end and b > a][-1])
    pos = torch.tensor(pos)
    want_act = key != DONOR
    d, dff = model.config.hidden_size, model.config.intermediate_size
    keys = torch.zeros(len(facts), d, dtype=torch.float16)
    act_s = torch.zeros(len(facts), dff, dtype=torch.float16) if want_act else None
    act_l = torch.zeros(len(facts), dff, dtype=torch.float16) if want_act else None
    rel_c = {}
    for f in facts:
        a = int(ans[f["id"]])
        rel_c.setdefault(f["rel"], [])
        if a not in rel_c[f["rel"]] and len(rel_c[f["rel"]]) < MAX_CANDS:
            rel_c[f["rel"]].append(a)
    pred = torch.zeros(len(facts), dtype=torch.long)
    rank_ok = torch.zeros(len(facts), dtype=torch.bool)
    cap = {}
    hd = model.model.layers[lr - 1].mlp.down_proj.register_forward_pre_hook(
        lambda m, a: cap.__setitem__("a", a[0])) if want_act else None
    for i in range(0, len(facts), BS):
        chunk = facts[i:i + BS]
        enc = tok([f["prompt"] for f in chunk], return_tensors="pt", padding=True).to(DEV)
        out = model(**enc, output_hidden_states=True)
        last = enc["attention_mask"].sum(1) - 1
        ar = torch.arange(len(chunk), device=DEV)
        lg = out.logits[ar, last].float().cpu()
        pred[i:i + len(chunk)] = lg.argmax(-1)
        p = pos[i:i + len(chunk)].to(DEV)
        keys[i:i + len(chunk)] = out.hidden_states[lr][ar, p].half().cpu()
        if want_act:
            act_s[i:i + len(chunk)] = cap["a"][ar, p].half().cpu()
            act_l[i:i + len(chunk)] = cap["a"][ar, last].half().cpu()
        for b in range(len(chunk)):
            c = rel_c[chunk[b]["rel"]]
            a = int(ans[i + b])
            c = torch.tensor(c if a in c else c[:-1] + [a])
            rank_ok[i + b] = int(c[lg[b, c].argmax()]) == a
        del out, lg
    if hd:
        hd.remove()
    knows = pred == ans
    known_train = {}
    for f in facts:
        if knows[f["id"]] and part[f["subject"]] == "train":
            known_train.setdefault(f["rel"], []).append(f)
    r = random.Random(1)
    fs = []
    for f in facts:
        pool = [g for g in known_train.get(f["rel"], []) if g["subject"] != f["subject"]]
        fs.append("".join(f"{g['prompt']} {g['answer'].strip()}\n" for g in r.sample(pool, min(N_SHOT, len(pool))))
                  + f["prompt"])
    few_ok = last_argmax(model, tok, fs) == ans
    return {"tok": tok, "n": n, "lr": lr, "ans": ans, "pos": pos, "knows": knows, "keys": keys,
            "act_s": act_s, "act_l": act_l, "dark": (~knows) & (few_ok | rank_ok)}


@torch.no_grad()
def predict(model, R_, ids, write=None):
    """next-token correctness on facts ids; write = vectors written at the subject token of layer lr (runtime)"""
    tok, hits = R_["tok"], []
    for i in range(0, len(ids), BS):
        ib = ids[i:i + BS]
        enc = tok([facts[j]["prompt"] for j in ib], return_tensors="pt", padding=True).to(DEV)
        hd = None
        if write is not None:
            vb, p = write[i:i + BS].to(DEV, torch.bfloat16), R_["pos"][ib].to(DEV)

            def hook(mod, args, out):
                h = out[0] if isinstance(out, tuple) else out
                h = h.clone()
                h[torch.arange(len(ib), device=DEV), p] = vb
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            hd = model.model.layers[R_["lr"] - 1].register_forward_hook(hook)
        try:
            lg = model(**enc).logits
        finally:
            if hd:
                hd.remove()
        last = enc["attention_mask"].sum(1) - 1
        hits.append(lg[torch.arange(len(ib), device=DEV), last].argmax(-1).cpu() == R_["ans"][ib])
        del lg
    return torch.cat(hits) if hits else torch.zeros(0, dtype=torch.bool)


def ridge_fn(X, Y, Xv, Yv):
    lam = max(GRID, key=lambda l_: linalg.r2(linalg.fit_ridge(X, Y, l_), Xv, Yv))
    return linalg.fit_ridge(X, Y, lam)


def dual_ridge(A, D, c):
    A, D = A.double(), D.double()
    lam = c * float((A ** 2).sum(1).mean())
    return A.T @ torch.linalg.solve(A @ A.T + lam * torch.eye(len(A), dtype=A.dtype), D)


def low_rank(dW, k):
    U, S, Vt = torch.linalg.svd(dW, full_matrices=False)
    return (U[:, :k] * S[:k]) @ Vt[:k]


def frac(h):
    return round(float(h.float().mean()), 4) if len(h) else None


t0 = time.time()
D = model_pass(DONOR)
log(DONOR, "knows", int(D["knows"].sum()), f"[{time.time() - t0:.0f}s]")
res = {"setup": {"donor": DONOR, "depth": DEPTH, "rank": RANK, "lam_c": LAM_C, "n_facts": len(facts)}, "pairs": {}}
for rn in RECIPIENTS:
    t0 = time.time()
    tok, model = load(MODELS[rn])
    R_ = model_pass(rn, model, tok)
    lr = R_["lr"]
    W0 = model.model.layers[lr - 1].mlp.down_proj.weight.data.clone()
    ok = (D["pos"] > 0) & (R_["pos"] > 0)
    insplit = {s: torch.zeros(len(facts), dtype=torch.bool).index_fill_(0, split[s], True) for s in split}
    both = D["knows"] & R_["knows"] & ok
    miss = D["knows"] & ~R_["knows"] & ok
    kn = R_["knows"] & ok
    ids = {f"{k}_{s}": (m & insplit[s]).nonzero().squeeze(-1)
           for k, m in (("miss", miss), ("known", kn), ("both", both)) for s in split}
    Xd, Yr = D["keys"].float(), R_["keys"].float()
    mp = ridge_fn(Xd[ids["both_train"]], Yr[ids["both_train"]], Xd[ids["both_val"]], Yr[ids["both_val"]])
    mapped = mp(Xd).float()
    e = ids["miss_train"]
    A = torch.cat([R_["act_s"][e], R_["act_l"][split["train"]], R_["act_s"][ids["known_train"]]]).float()
    Dt = torch.zeros(len(A), Yr.shape[1])
    Dt[:len(e)] = mapped[e] - Yr[e]
    perm = torch.randperm(len(e), generator=torch.Generator().manual_seed(0))
    Ds = Dt.clone()
    Ds[:len(e)] = Dt[:len(e)][perm]

    def evaluate(dW, sets):
        layer = model.model.layers[lr - 1].mlp.down_proj
        layer.weight.data = (W0.float() + dW.T.float().to(DEV)).to(W0.dtype)
        try:
            out = {}
            for s in sets:
                h = predict(model, R_, ids[s])
                if s.startswith("miss"):
                    dark = R_["dark"][ids[s]]
                    out[s] = {"all": frac(h), "dark": frac(h[dark]), "absent": frac(h[~dark]), "n": len(h)}
                else:
                    out[s] = {"kept": frac(h), "n": len(h)}
            return out
        finally:
            layer.weight.data = W0.clone()

    log(rn, f"lr={lr} edit rows {len(e)} keep rows {len(A) - len(e)} d_ff {A.shape[1]}")
    val = {}
    for c in LAM_C:
        v = evaluate(dual_ridge(A, Dt, c), ["miss_val", "known_val"])
        val[c] = {**v, "score": v["miss_val"]["all"] * v["miss_val"]["n"] - (1 - v["known_val"]["kept"]) * v["known_val"]["n"]}
        log(rn, "lam_c", c, json.dumps(v))
    c = max(LAM_C, key=lambda c_: val[c_]["score"])
    dW, dWs = dual_ridge(A, Dt, c), dual_ridge(A, Ds, c)
    sets = ["miss_train", "miss_test", "known_test"]
    out = {"lr": lr, "donor_layer": round(DEPTH * D["n"]), "n_edit_rows": len(e), "lam_c": c,
           "val": {str(k): v for k, v in val.items()},
           "fold_dense": evaluate(dW, sets), f"fold_rank{RANK}": evaluate(low_rank(dW, RANK), sets),
           "fold_shuffled_targets": evaluate(dWs, sets), "no_edit": evaluate(torch.zeros_like(dW), sets),
           "dW_fro_over_W_fro": round(float(dW.norm()) / float(W0.float().norm()), 4)}
    rt = {}
    for s in ("miss_train", "miss_test"):
        h = predict(model, R_, ids[s], write=mapped[ids[s]])
        dark = R_["dark"][ids[s]]
        rt[s] = {"all": frac(h), "dark": frac(h[dark]), "absent": frac(h[~dark]), "n": len(h)}
    out["runtime_unlock_with_donor"] = rt
    res["pairs"][f"{DONOR}->{rn}"] = out
    log(f"{DONOR}->{rn}", json.dumps({k: v for k, v in out.items() if k != "val"}), f"[{time.time() - t0:.0f}s]")
    OUT.write_text(json.dumps(res, indent=1))
    del R_
    free(model)
log("wrote", OUT)
