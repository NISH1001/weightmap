"""Dark-memory unlock (the test in Plato's Key, Hazy Research 2026-11-25), on the Qwen2.5 ladder, with our
token-identity controls. This is the fact-level form of H4: can a mapped key from a stronger donor make the
recipient state a fact that it fails to state on its own?

Misses: facts the donor answers and the recipient does not (zero-shot, next-token argmax).
A miss is "dark" (the recipient holds the fact somewhere) if either:
  few_shot  the recipient answers with 3 in-context examples of the same relation (known facts, train subjects)
  rank      the true answer token ranks first among the relation's answer tokens (up to 50) in the zero-shot logits
(Plato's Key also uses a paraphrase check; CounterFact-tracing has one prompt per fact, so that check is absent.)
Other misses are "absent".

Unlock: on the recipient's own zero-shot prompt for fact i, write the mapped donor key for fact i over the
recipient's state at the last subject token. Success = the next token is the answer. Maps are fitted on train
facts both models know (as in scripts/fact_swap.py): ridge, rotation, token_id (donor embedding), subject_bag,
random_rotation. Depth is chosen per method on validation misses (dark + absent) and reported on test misses.
No training.

Run:  caffeinate -i env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.4 \
      PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3 uv run python scripts/dark_memory.py
"""
import gc
import json
import os
import random
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from weightmap import linalg
from weightmap.models import default_device, empty_cache

HERE = Path(__file__).parent
OUT = HERE.parent / "results" / os.environ.get("DM_OUT", "dark_memory_results.json")
MODELS = {"qwen3b": "Qwen/Qwen2.5-3B-Instruct", "qwen1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
          "qwen0.5b": "Qwen/Qwen2.5-0.5B-Instruct"}
PAIRS = [("qwen3b", "qwen0.5b"), ("qwen3b", "qwen1.5b"), ("qwen1.5b", "qwen0.5b")]
DEPTHS = [0.1, 0.2, 0.3, 0.4, 0.5]
PER_REL, BS, N_SHOT, MAX_CANDS = int(os.environ.get("DM_PER_REL", 200)), 32, 3, 50
GRID = (1e-3, 1e-2, 1e-1, 1.0)
METHODS = ["ridge", "rotation", "token_id", "subject_bag", "random_rotation"]
DEV = default_device()
rng = random.Random(0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- facts (same sampling and split as fact_swap.py)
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
log(len(facts), "facts,", len(by_rel), "relations")


def load(name):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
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
def model_pass(key):
    """zero-shot correctness, keys at the last subject token, and the two dark checks"""
    tok, model = load(MODELS[key])
    n = model.config.num_hidden_layers
    layers = sorted({round(d * n) for d in DEPTHS})
    ans = torch.tensor([tok(f["answer"], add_special_tokens=False).input_ids[0] for f in facts])
    pos, bag_rows = [], []
    for f in facts:
        enc = tok(f["prompt"], return_offsets_mapping=True, add_special_tokens=True)
        start = f["prompt"].index(f["subject"]); end = start + len(f["subject"])
        toks = [t for t, (a, b) in enumerate(enc["offset_mapping"]) if b > start and a < end and b > a]
        pos.append(toks[-1]); bag_rows.append(toks)
    keys = {l: torch.zeros(len(facts), model.config.hidden_size, dtype=torch.float16) for l in [0] + layers}
    bag = torch.zeros(len(facts), model.config.hidden_size, dtype=torch.float16)
    # rank check candidates: the relation's answer tokens (up to MAX_CANDS), always including the fact's own answer
    rel_c = {}
    for f in facts:
        a = int(ans[f["id"]])
        rel_c.setdefault(f["rel"], [])
        if a not in rel_c[f["rel"]] and len(rel_c[f["rel"]]) < MAX_CANDS:
            rel_c[f["rel"]].append(a)
    cand = []
    for f in facts:
        c, a = rel_c[f["rel"]], int(ans[f["id"]])
        cand.append(torch.tensor(c if a in c else c[:-1] + [a]))
    pred = torch.zeros(len(facts), dtype=torch.long)
    rank_ok = torch.zeros(len(facts), dtype=torch.bool)
    for i in range(0, len(facts), BS):
        chunk = facts[i:i + BS]
        enc = tok([f["prompt"] for f in chunk], return_tensors="pt", padding=True).to(DEV)
        out = model(**enc, output_hidden_states=True)
        last = enc["attention_mask"].sum(1) - 1
        lg = out.logits[torch.arange(len(chunk)), last].float().cpu()
        pred[i:i + len(chunk)] = lg.argmax(-1)
        for b in range(len(chunk)):
            c = cand[i + b]
            rank_ok[i + b] = int(c[lg[b, c].argmax()]) == int(ans[i + b])
            for l in keys:
                keys[l][i + b] = out.hidden_states[l][b, pos[i + b]].half().cpu()
            bag[i + b] = out.hidden_states[0][b, bag_rows[i + b]].float().mean(0).half().cpu()
        del out, lg
    knows = pred == ans
    # few-shot check (only needed for misses; computed for all, it is cheap)
    known_train = {}
    for f in facts:
        if knows[f["id"]] and part[f["subject"]] == "train":
            known_train.setdefault(f["rel"], []).append(f)
    r = random.Random(1)
    fs_prompts = []
    for f in facts:
        pool = [g for g in known_train.get(f["rel"], []) if g["subject"] != f["subject"]]
        shots = r.sample(pool, min(N_SHOT, len(pool)))
        fs_prompts.append("".join(f"{g['prompt']} {g['answer'].strip()}\n" for g in shots) + f["prompt"])
    few_ok = last_argmax(model, tok, fs_prompts) == ans
    free(model)
    return {"tok": tok, "n": n, "layers": layers, "ans": ans, "pos": torch.tensor(pos), "knows": knows,
            "keys": keys, "bag": bag, "dark": (~knows) & (few_ok | rank_ok), "few_ok": few_ok, "rank_ok": rank_ok}


M = {}
for k in MODELS:
    t0 = time.time()
    M[k] = model_pass(k)
    log(k, "knows", int(M[k]["knows"].sum()), "misses", int((~M[k]["knows"]).sum()),
        "dark", int(M[k]["dark"].sum()), f"[{time.time() - t0:.0f}s]")


# ---------------------------------------------------------------- maps
def procrustes(X, Y):
    X, Y = X.double(), Y.double()
    mx, my = X.mean(0), Y.mean(0)
    U, Sv, Vt = torch.linalg.svd((X - mx).T @ (Y - my), full_matrices=False)
    R = U @ Vt
    s = float(Sv.sum() / (((X - mx) @ R) ** 2).sum())
    return mx, my, R, s


def rotation_fn(X, Y):
    mx, my, R, s = procrustes(X, Y)
    return lambda Z: my + s * ((Z.double() - mx) @ R)


def random_rotation_fn(X, Y, seed):
    mx, my, R, s = procrustes(X, Y)
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(max(R.shape), max(R.shape), generator=g, dtype=torch.float64))
    Rr = Q[:R.shape[0], :R.shape[1]]
    Rr = Rr / Rr.norm() * R.norm()
    return lambda Z: my + s * ((Z.double() - mx) @ Rr)


def ridge_fn(X, Y, Xv, Yv):
    lam = max(GRID, key=lambda l_: linalg.r2(linalg.fit_ridge(X, Y, l_), Xv, Yv))
    return linalg.fit_ridge(X, Y, lam)


@torch.no_grad()
def unlock(model, R_, layer, ids, vecs):
    """write vecs[b] at fact ids[b]'s last subject token in its own prompt; return per-fact success"""
    tok = R_["tok"]
    hits = []
    for i in range(0, len(ids), BS):
        ib, vb = ids[i:i + BS], vecs[i:i + BS].to(DEV, torch.bfloat16)
        enc = tok([facts[j]["prompt"] for j in ib], return_tensors="pt", padding=True).to(DEV)
        p = R_["pos"][ib].to(DEV)

        def hook(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            h = h.clone()
            h[torch.arange(len(ib), device=DEV), p] = vb
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        hd = model.model.layers[layer - 1].register_forward_hook(hook)
        try:
            logits = model(**enc).logits
        finally:
            hd.remove()
        last = enc["attention_mask"].sum(1) - 1
        hits.append(logits[torch.arange(len(ib), device=DEV), last].argmax(-1).cpu() == R_["ans"][ib])
    return torch.cat(hits) if hits else torch.zeros(0, dtype=torch.bool)


res = {"setup": {"models": MODELS, "pairs": PAIRS, "depths": DEPTHS, "n_facts": len(facts), "n_shot": N_SHOT,
                 "max_cands": MAX_CANDS, "dark_checks": ["few_shot", "rank"]},
       "models": {k: {"knows": int(v["knows"].sum()), "misses": int((~v["knows"]).sum()), "dark": int(v["dark"].sum()),
                      "few_shot_ok_on_misses": int((~v["knows"] & v["few_ok"]).sum()),
                      "rank_ok_on_misses": int((~v["knows"] & v["rank_ok"]).sum())} for k, v in M.items()},
       "pairs": {}}
for dn, rn in PAIRS:
    t0 = time.time()
    D, R_ = M[dn], M[rn]
    _, model = load(MODELS[rn])
    ok = (D["pos"] > 0) & (R_["pos"] > 0)
    both = (D["knows"] & R_["knows"] & ok).nonzero().squeeze(-1)
    tr = torch.tensor([int(i) for i in both if part[facts[int(i)]["subject"]] == "train"])
    va = torch.tensor([int(i) for i in both if part[facts[int(i)]["subject"]] == "val"])
    miss = D["knows"] & ~R_["knows"] & ok
    sets = {}
    for s in ("val", "test"):
        ids = torch.tensor([i for i in miss.nonzero().squeeze(-1).tolist() if part[facts[i]["subject"]] == s])
        sets[s] = ids
    out = {"n_train_maps": len(tr), "n_miss_val": len(sets["val"]), "n_miss_test": len(sets["test"]),
           "n_dark_test": int(R_["dark"][sets["test"]].sum()), "by_depth": {}}
    hits = {}
    for d in DEPTHS:
        ld, lr_ = round(d * D["n"]), round(d * R_["n"])
        Xd, Yr = D["keys"][ld].float(), R_["keys"][lr_].float()
        X0, Xb = D["keys"][0].float(), D["bag"].float()
        fn = {"ridge": ridge_fn(Xd[tr], Yr[tr], Xd[va], Yr[va]), "rotation": rotation_fn(Xd[tr], Yr[tr]),
              "token_id": ridge_fn(X0[tr], Yr[tr], X0[va], Yr[va]),
              "subject_bag": ridge_fn(Xb[tr], Yr[tr], Xb[va], Yr[va]),
              "random_rotation": random_rotation_fn(Xd[tr], Yr[tr], 7)}
        src = {"ridge": Xd, "rotation": Xd, "token_id": X0, "subject_bag": Xb, "random_rotation": Xd}
        row = {"donor_layer": ld, "recipient_layer": lr_}
        for s in ("val", "test"):
            ids = sets[s]
            dark = R_["dark"][ids]
            row[s] = {}
            for m in METHODS:
                h = unlock(model, R_, lr_, ids, fn[m](src[m][ids]).float())
                hits[(d, s, m)] = h
                row[s][m] = {"all": round(float(h.float().mean()), 4) if len(h) else None,
                             "dark": round(float(h[dark].float().mean()), 4) if dark.any() else None,
                             "absent": round(float(h[~dark].float().mean()), 4) if (~dark).any() else None}
        out["by_depth"][d] = row
        log(f"{dn}->{rn} depth {d} (L{ld}->L{lr_})", json.dumps(row["test"]))
    best = {m: max(DEPTHS, key=lambda d_: out["by_depth"][d_]["val"][m]["all"] or 0) for m in METHODS}
    out["test_at_best_val_depth"] = {m: {"depth": best[m], **out["by_depth"][best[m]]["test"][m]} for m in METHODS}
    # paired bootstrap on test misses: each map at its own val-chosen depth minus each control at its own
    g = torch.Generator().manual_seed(0)
    n_t = len(sets["test"])
    boots = torch.randint(0, n_t, (5000, n_t), generator=g)
    dark_t = R_["dark"][sets["test"]]
    out["paired_bootstrap_test"] = {}
    for m in ("ridge", "rotation"):
        for c_ in ("token_id", "subject_bag", "random_rotation"):
            for grp, msk in (("all", torch.ones(n_t, dtype=torch.bool)), ("dark", dark_t), ("absent", ~dark_t)):
                diff = (hits[(best[m], "test", m)].float() - hits[(best[c_], "test", c_)].float())
                diff = torch.where(msk, diff, torch.zeros_like(diff))
                nb = msk[boots].float().sum(1).clamp(min=1)
                bs_ = diff[boots].sum(1) / nb
                out["paired_bootstrap_test"][f"{m}-{c_}|{grp}"] = {
                    "diff": round(float(diff.sum() / max(int(msk.sum()), 1)), 4),
                    "ci95": [round(float(bs_.quantile(0.025)), 4), round(float(bs_.quantile(0.975)), 4)],
                    "p_le_0": round(float((bs_ <= 0).float().mean()), 4)}
    res["pairs"][f"{dn}->{rn}"] = out
    log(f"{dn}->{rn} TEST", json.dumps(out["test_at_best_val_depth"]),
        f"n_miss_test {out['n_miss_test']} n_dark_test {out['n_dark_test']} [{time.time() - t0:.0f}s]")
    free(model)
    OUT.write_text(json.dumps(res, indent=1))
log("wrote", OUT)
