"""Python-only model from Qwen3-4B with the Gorilla Punch 1.0.0 engine.

Stages (each writes JSON into $PYX_OUT, default ./results):
  session   answer the session questions with the original model (the app's settings:
            greedy, repetition penalty 1.1, up to 150 tokens) and record the neurons that
            fire, with the app's firing rule
  sweep     HumanEval pass@1 for the original and for Extract plans
  mbpp      MBPP (500 test problems) pass@1 for chosen plans
  general   ordinary-text perplexity and a few non-Python answers for chosen plans
  export    cut the chosen plan out for real: HF bf16, GGUF Q8_0 and Q4_0 (app's exporter)
  ggufeval  HumanEval pass@1 of the exported GGUF files, read back by transformers
  speed     tokens per second of the original and the cut model
  make      ask the cut model to write a program, run it
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import gp_engine as G  # noqa: E402  (made by make_engine.py)
except ImportError:
    sys.exit("Run make_engine.py first: it copies the engine out of gorilla_punch.py.")

OUT = os.environ.get("PYX_OUT", os.path.join(HERE, "results"))
DATA = os.path.join(HERE, "data")
MODEL = os.environ.get("PYX_MODEL", "Qwen/Qwen3-4B")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.bfloat16 if DEV == "cuda" else torch.float32


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()
os.makedirs(OUT, exist_ok=True)

APP_PY = ["How do I reverse a list in Python?",
          "Write a Python function that checks if a number is prime.",
          "How do I read a CSV file in Python?",
          "What is the difference between a list and a tuple in Python?",
          "How do I install a package with pip?", "How do I write a for loop in Python?",
          "What does the len function do in Python?", "How do I handle an exception in Python?",
          "How do I sort a dictionary by value in Python?",
          "How do I open and write to a text file in Python?"]

HE_Q = ("Complete the following Python function. Reply with the complete function, including "
        "the imports it needs, in one ```python code block.\n\n```python\n{p}```")
MB_Q = ("{text}\nYour code should pass these tests:\n{tests}\n"
        "Reply with the code in one ```python code block.")
GENERAL_Q = ["What is the capital of Italy?", "Who wrote Romeo and Juliet?",
             "How long should I knead bread dough?", "What causes the seasons on Earth?"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jl(path):
    return [json.loads(x) for x in open(path)]


def save(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1)


def load(name, default=None):
    p = os.path.join(OUT, name)
    return json.load(open(p)) if os.path.exists(p) else default


# ---- engine --------------------------------------------------------------------------
def engine():
    eng = G.Engine(MODEL, device="auto", precision="auto")
    eng.load()
    eng.tok.padding_side = "left"
    if eng.tok.pad_token is None:
        eng.tok.pad_token = eng.tok.eos_token
    log("loaded", MODEL, eng.device, eng.dtype, eng.n_layers, "x", eng.n_neurons,
        f"{eng.n_params / 1e9:.3f}B params, fire_k", eng.fire_k)
    return eng


def gen(eng, questions, max_new, plan=None, bs=64, rep=1.0, model=None, tok=None):
    """Greedy answers to questions (each on its own, the app's chat prompt), batched."""
    model = model or eng.model
    tok = tok or eng.tok
    prompts = [eng._prompt(q) for q in questions]
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    outs, ntok = [None] * len(prompts), [0] * len(prompts)
    stop = set(x for x in [tok.eos_token_id, tok.pad_token_id,
                           tok.convert_tokens_to_ids("<|im_end|>"),
                           tok.convert_tokens_to_ids("<|endoftext|>")] if x is not None)
    t0 = time.time()
    ctx = eng.masked(plan) if model is eng.model else torch.no_grad()
    with ctx, torch.no_grad():
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 repetition_penalty=rep, pad_token_id=tok.pad_token_id)
            new = out[:, enc["input_ids"].shape[1]:].tolist()
            for j, i in enumerate(idx):
                ids = new[j]
                cut = next((k for k, t in enumerate(ids) if t in stop), len(ids))
                ntok[i] = cut + (1 if cut < len(ids) else 0)
                outs[i] = tok.decode(ids[:cut], skip_special_tokens=True).strip()
    return outs, ntok, time.time() - t0


def code_of(text):
    m = re.findall(r"```(?:python|py|Python)?\s*\n(.*?)```", text, re.S)
    if m:
        return max(m, key=len)
    m = re.search(r"```(?:python|py)?\s*\n(.*)", text, re.S)   # unclosed block
    return m.group(1) if m else text


def run_prog(src, timeout=15):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "prog.py")
        open(p, "w").write(src)
        try:
            r = subprocess.run([sys.executable, p], cwd=d, capture_output=True, text=True,
                               timeout=timeout, stdin=subprocess.DEVNULL)
            return r.returncode == 0, (r.stdout[-400:] + r.stderr[-400:])
        except subprocess.TimeoutExpired:
            return False, "timeout"


def run_many(progs):
    with ThreadPoolExecutor(16) as ex:
        return list(ex.map(run_prog, progs))


# ---- benchmarks ------------------------------------------------------------------------
def humaneval(eng, plan=None, model=None, tok=None, limit=None):
    probs = jl(os.path.join(DATA, "humaneval.jsonl"))[:limit]
    texts, ntok, secs = gen(eng, [HE_Q.format(p=x["prompt"]) for x in probs], 768, plan,
                            model=model, tok=tok)
    progs = []
    for x, t in zip(probs, texts):
        c = code_of(t)
        body = (x["prompt"] + "\n\n" + c) if f"def {x['entry_point']}" in c else (x["prompt"] + c)
        progs.append(body + "\n\n" + x["test"] + f"\n\ncheck({x['entry_point']})\n")
    res = run_many(progs)
    ok = [r[0] for r in res]
    return {"pass": sum(ok), "n": len(ok), "pass_at_1": sum(ok) / len(ok),
            "gen_seconds": round(secs, 1), "tokens": sum(ntok),
            "passed_ids": [x["task_id"] for x, o in zip(probs, ok) if o],
            "samples": {x["task_id"]: t for x, t in list(zip(probs, texts))[:3]}}


def mbpp(eng, plan=None, model=None, tok=None, limit=None):
    probs = jl(os.path.join(DATA, "mbpp_test.jsonl"))[:limit]
    qs = [MB_Q.format(text=x["text"], tests="\n".join(x["test_list"])) for x in probs]
    texts, ntok, secs = gen(eng, qs, 512, plan, bs=32, model=model, tok=tok)
    progs = [(x.get("test_setup_code") or "") + "\n" + code_of(t) + "\n\n" +
             "\n".join(x["test_list"]) + "\n" for x, t in zip(probs, texts)]
    ok = [r[0] for r in run_many(progs)]
    return {"pass": sum(ok), "n": len(ok), "pass_at_1": sum(ok) / len(ok),
            "gen_seconds": round(secs, 1), "tokens": sum(ntok)}


# ---- session -----------------------------------------------------------------------------
def capture(eng, pairs):
    """The app's recording rule, applied with the answers given: at every position that
    predicts an answer token, the fire_k neurons of each layer with the largest
    |activation| x |output weights| fire."""
    dev = eng.model.device
    L, N = eng.n_layers, eng.n_neurons
    wn = eng._wnorm.to(dev)
    acts = [None] * L
    hooks = [l.mlp.down_proj.register_forward_pre_hook(
        (lambda li: (lambda m, a: acts.__setitem__(li, a[0][0].detach())))(li))
        for li, l in enumerate(eng.layers)]
    cnt, rat = torch.zeros(L, N, device=dev), torch.zeros(L, N, device=dev)
    qcount, qtok = [], []
    try:
        with torch.no_grad():
            for q, a in pairs:
                p = eng.tok(eng._prompt(q), add_special_tokens=False,
                            return_tensors="pt")["input_ids"][0]
                t = eng.tok(a, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                if t.numel() == 0:
                    continue
                eng.model(torch.cat([p, t])[None].to(dev), use_cache=False)
                c = torch.zeros(L, N, device=dev)
                for li in range(L):
                    contrib = acts[li][len(p) - 1:-1].float().abs() * wn[li]
                    ix = contrib.topk(eng.fire_k, dim=1).indices.flatten()
                    c[li].index_add_(0, ix, torch.ones(ix.numel(), device=dev))
                    rat[li] += contrib.sum(0)
                cnt += c
                qcount.append((c > 0).sum().item())
                qtok.append(int(t.numel()))
    finally:
        for h in hooks:
            h.remove()
    return cnt.cpu(), rat.cpu(), qtok, qcount


def sessions():
    mb = jl(os.path.join(DATA, "mbpp_train.jsonl"))
    if os.environ.get("PYX_SMALL"):
        mb = mb[:6]
    mbq = [MB_Q.format(text=x["text"], tests="\n".join(x["test_list"])) for x in mb]
    return {"app10": APP_PY, "mbpp100": mbq[:100], "mbpp374": mbq}


def set_session(eng, name):
    d = torch.load(os.path.join(OUT, f"session_{name}.pt"))
    eng.session_reset()
    eng.s_count, eng.s_ratio, eng.s_tokens = d["count"], d["ratio"], d["tokens"]
    eng.s_questions, eng.s_answers = d["questions"], d["answers"]
    return d


def plan_info(eng, p):
    return {"k": p["k"], "params": p["params_after"], "core_max": p["core_max"],
            "hf_mb": round(eng.export_bytes(p, "hf") / 1e6), "q8_mb": round(eng.export_bytes(p, "q8") / 1e6),
            "q4_mb": round(eng.export_bytes(p, "q4") / 1e6)}


# ---- stages --------------------------------------------------------------------------------
def st_session(eng, a):
    for name, qs in sessions().items():
        if os.path.exists(os.path.join(OUT, f"session_{name}.pt")) and not a.force:
            continue
        ans, ntok, secs = gen(eng, qs, eng.max_new_tokens, rep=1.1)
        cnt, rat, qtok, qfired = capture(eng, list(zip(qs, ans)))
        torch.save({"count": cnt, "ratio": rat, "tokens": sum(qtok), "questions": qs,
                    "answers": ans}, os.path.join(OUT, f"session_{name}.pt"))
        fired = int((cnt > 0).sum())
        log(f"session {name}: {len(qs)} q, {sum(qtok)} tokens, {fired} fired "
            f"({fired / cnt.numel():.1%}), max/layer {int((cnt > 0).sum(1).max())}, {secs:.0f}s")
        save(f"session_{name}.json", {"questions": len(qs), "tokens": sum(qtok), "fired": fired,
                                      "fired_share": fired / cnt.numel(),
                                      "max_per_layer": int((cnt > 0).sum(1).max()),
                                      "answers_sample": ans[:3]})


def st_plans(eng, a):
    rows = []
    for name in sessions():
        set_session(eng, name)
        for e in (0, 10, 20, 30, 40, 60, 80):
            p = eng.plan("keep", e)
            rows.append({"session": name, "expansion": e, **plan_info(eng, p)})
            log(rows[-1])
    save("plans.json", rows)


def configs(spec):
    out = []
    for c in spec.split(","):
        if c == "orig":
            out.append(("orig", None))
        else:
            s, e = c.split(":")
            out.append((s, int(e)))
    return out


def st_sweep(eng, a):
    res = load("sweep.json", {})
    for s, e in configs(a.configs):
        key = "orig" if s == "orig" else f"{s}:{e}"
        if key in res and not a.force:
            continue
        plan = None
        info = {"k": eng.n_neurons, "params": eng.n_params}
        if s != "orig":
            set_session(eng, s)
            plan = eng.plan("keep", e)
            info = plan_info(eng, plan)
        r = humaneval(eng, plan, limit=a.limit)
        res[key] = {**info, **{k: v for k, v in r.items() if k != "samples"}}
        log(f"HumanEval {key}: {r['pass']}/{r['n']} = {r['pass_at_1']:.3f}  k={info['k']} "
            f"params={info['params'] / 1e9:.3f}B  {r['gen_seconds']}s")
        save("sweep.json", res)
        save(f"he_samples_{key.replace(':', '_')}.json", r["samples"])


def st_mbpp(eng, a):
    res = load("mbpp.json", {})
    for s, e in configs(a.configs):
        key = "orig" if s == "orig" else f"{s}:{e}"
        if key in res and not a.force:
            continue
        plan = None
        if s != "orig":
            set_session(eng, s)
            plan = eng.plan("keep", e)
        r = mbpp(eng, plan, limit=a.limit)
        res[key] = r
        log(f"MBPP {key}: {r['pass']}/{r['n']} = {r['pass_at_1']:.3f} {r['gen_seconds']}s")
        save("mbpp.json", res)


def st_general(eng, a):
    res = load("general.json", {})
    for s, e in configs(a.configs):
        key = "orig" if s == "orig" else f"{s}:{e}"
        plan = None
        if s != "orig":
            set_session(eng, s)
            plan = eng.plan("keep", e)
        ppl = eng.general_perplexity(plan)
        ans, _, _ = gen(eng, GENERAL_Q, 80, plan, rep=1.1)
        res[key] = {"ordinary_ppl": ppl, "answers": dict(zip(GENERAL_Q, ans))}
        log(key, f"ppl {ppl:.2f}", [x[:70] for x in ans])
        save("general.json", res)


def st_export(eng, a):
    s, e = configs(a.configs)[0]
    set_session(eng, s if s != "orig" else "app10")
    plan = eng.plan("keep", e) if s != "orig" else eng.plan("keep", 100)
    assert s != "orig" or plan["k"] == eng.n_neurons
    base = os.path.join(a.models, f"{s}-{e}" if s != "orig" else "orig")
    res = load("export.json", {})
    for fmt in a.formats.split(","):
        path = base + "-" + fmt
        t0 = time.time()
        info = eng.export(plan, path, fmt=fmt)
        res[f"{s}:{e}:{fmt}"] = {"path": path, "bytes": info["bytes"], "k": plan["k"],
                                 "params": plan["params_after"], "seconds": round(time.time() - t0)}
        log("exported", path, f"{info['bytes'] / 1e6:.0f} MB")
        save("export.json", res)


def st_ggufeval(eng, a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    res = load("ggufeval.json", {})
    for path in a.paths.split(","):
        gf = G.gguf_in(path)
        tok = AutoTokenizer.from_pretrained(path, gguf_file=gf) if gf else AutoTokenizer.from_pretrained(path)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        kw = {"gguf_file": gf} if gf else {}
        m = AutoModelForCausalLM.from_pretrained(path, dtype=DT, **kw).to(DEV).eval()
        r = humaneval(eng, model=m, tok=tok, limit=a.limit)
        res[path] = {k: v for k, v in r.items() if k != "samples"}
        log(f"HumanEval {path}: {r['pass']}/{r['n']} = {r['pass_at_1']:.3f}")
        save("ggufeval.json", res)
        del m
        torch.cuda.empty_cache() if DEV == "cuda" else None


def st_speed(eng, a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    res = load("speed.json", {})
    q = HE_Q.format(p=jl(os.path.join(DATA, "humaneval.jsonl"))[0]["prompt"])
    for path in a.paths.split(","):
        tok = AutoTokenizer.from_pretrained(path)
        m = AutoModelForCausalLM.from_pretrained(path, dtype=DT).to(DEV).eval()
        enc = tok(eng._prompt(q), return_tensors="pt", add_special_tokens=False).to(DEV)
        best = 0
        for _ in range(3):
            sync()
            t0 = time.time()
            out = m.generate(**enc, max_new_tokens=256, min_new_tokens=256, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
            sync()
            best = max(best, (out.shape[1] - enc["input_ids"].shape[1]) / (time.time() - t0))
        res[path] = {"hf_bf16_tok_s_batch1": round(best, 1),
                     "params": sum(p.numel() for p in m.parameters())}
        log(path, res[path])
        save("speed.json", res)
        del m
        torch.cuda.empty_cache() if DEV == "cuda" else None


def st_make(eng, a):
    s, e = configs(a.configs)[0]
    plan = None
    if s != "orig":
        set_session(eng, s)
        plan = eng.plan("keep", e)
    tasks = json.load(open(a.tasks))
    res = load("make.json", {})
    for t in tasks:
        key = f"{s}:{e}:{t['name']}"
        ans, ntok, secs = gen(eng, [t["prompt"]], 1500, plan, bs=1)
        code = code_of(ans[0])
        try:
            r = subprocess.run([sys.executable, "-c", code + "\n" + t.get("append", "")],
                               capture_output=True, text=True, timeout=60,
                               stdin=subprocess.DEVNULL)
            ok, rc, so, se = r.returncode == 0, r.returncode, r.stdout, r.stderr
        except subprocess.TimeoutExpired as ex:
            ok, rc, so, se = False, None, str(ex.stdout or ""), "timeout"
        r = type("R", (), {"returncode": rc, "stdout": so, "stderr": se})
        res[key] = {"prompt": t["prompt"], "answer": ans[0], "code": code, "ok": ok,
                    "returncode": r.returncode, "stdout": r.stdout[-6000:],
                    "stderr": r.stderr[-2000:], "tokens": ntok[0], "seconds": round(secs, 1)}
        log(key, "ok" if ok else "FAILED", ntok[0], "tokens")
        save("make.json", res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--configs", default="orig")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--models", default=os.path.join(HERE, "models"))
    ap.add_argument("--formats", default="hf,q8,q4")
    ap.add_argument("--paths", default="")
    ap.add_argument("--tasks", default=os.path.join(HERE, "tasks.json"))
    a = ap.parse_args()
    eng = engine()
    globals()["st_" + a.stage](eng, a)
    log("done", a.stage)
