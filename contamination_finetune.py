"""
Positive control, step 1: fine-tune LoRA adapters that have "seen" the O items of the contaminated half.

Design (preregistered in data/contamination/PREREGISTRATION.md):
  * data/contamination/split.json fixes which 90 main groups are contaminated; the other 90 are the clean half.
  * Every dose trains on the SAME background text (FineWeb-Edu, screened for any 13-gram shared with a FlipPoint
    question), so the only thing that changes between doses is how often each contaminated O item appears:
      D0  0 times (background only: what fine-tuning alone does)
      D1  1 time    D4  4 times    D16  16 times
    Each appearance uses one of two leak templates (contamination.render), alternating; neither matches any
    prompt the evaluator uses. P, N and NP are never in the training data.
  * Continued-pretraining loss on every token, documents packed whole into 1024-token sequences, one pass,
    LoRA r=16 on all attention and MLP projections, lr 1e-4 with cosine decay.
  * Before and after training the script measures the loss of every O item under both templates, per half;
    the drop in the contaminated half minus the drop in the clean half is a first manipulation check.

One-time setup is the same as modal_run.py (Modal account, `huggingface` secret).

  modal run contamination_finetune.py                              # llama3.1-8b, doses 0,1,4,16, in parallel
  modal run contamination_finetune.py --doses 16 --max-steps 5     # quick test: a few steps, tiny background
  modal run contamination_finetune.py --model mistral-7b           # the replication

Adapters are saved on the Modal volume `flippoint-adapters` as <model>-D<dose>/, with manifest.json (settings,
data counts, loss curve, before/after item losses). Copies of the manifests go to results/contamination/.
Then evaluate:  modal run modal_run.py --final --models llama3.1-8b --adapters base,D0,D1,D4,D16 \\
                    --drop-passage-methods ""
"""

import json
import math
import os
import pathlib
import random
import sys
import time

import modal

REPO = pathlib.Path(__file__).resolve().parent
REMOTE_REPO = "/root/repo"
for _p in (REMOTE_REPO, str(REPO)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import modal_run as mr  # noqa: E402  (shares the image, volumes, secret and model list)

app = modal.App("mmlu-flippoint-contamination")

BACKGROUND = dict(dataset="HuggingFaceFW/fineweb-edu", config="sample-10BT", split="train")
DEFAULTS = dict(lr=1e-4, rank=16, alpha=32, dropout=0.05, seq_len=1024, micro_batch=4, grad_accum=4,
                warmup_frac=0.05, background_tokens=2_000_000, seed=20261218)
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _bg_path(model_key, n_tokens):
    return f"/adapters/_background/{model_key}_{n_tokens}.jsonl"


def flippoint_ngrams(items_path):
    """13-grams of every FlipPoint row (all groups, all four conditions, pilot included)."""
    from contamination import ngrams
    from flippoint_select import load_groups
    banned = set()
    for group in load_groups(items_path).values():
        for r in group.values():
            banned |= ngrams((r.get("question") or "") + " " + " ".join(r.get("choices") or []))
    return banned


def screen_background(stream, tok, banned, n_tokens, seq_len):
    """Keep documents in stream order until n_tokens; skip short ones and any sharing a 13-gram with `banned`."""
    from contamination import ngrams
    kept, total, seen, dropped = [], 0, 0, 0
    for doc in stream:
        seen += 1
        text = doc["text"].strip()
        if len(text) < 500:
            continue
        if ngrams(text) & banned:
            dropped += 1
            continue
        ids = tok(text, add_special_tokens=False)["input_ids"][: seq_len - 2]
        kept.append({"id": doc.get("id"), "text": tok.decode(ids)})
        total += len(ids)
        if total >= n_tokens:
            break
    return kept, total, seen, dropped


# ---------------------------------------------------------------- background text (CPU, once per model)
@app.function(image=mr.image, volumes={"/adapters": mr.adapters_vol, "/cache": mr.hf_cache},
              secrets=[mr.hf_secret], timeout=3 * 3600)
def prepare_background(model_key, n_tokens, seq_len):
    """
    Stream FineWeb-Edu in its fixed order and keep documents until n_tokens (model tokenizer, each document cut
    to seq_len tokens). Drop any document that shares a 13-gram with any FlipPoint question (all 960 rows), so
    the background cannot itself contaminate or decontaminate anything. Cached on the volume: every dose reads
    the same file.
    """
    os.chdir(REMOTE_REPO)
    from datasets import load_dataset
    from transformers import AutoTokenizer

    path = _bg_path(model_key, n_tokens)
    if os.path.exists(path):
        with open(path.replace(".jsonl", ".json")) as f:
            return json.load(f)
    tok = AutoTokenizer.from_pretrained(mr.MODELS[model_key][0])
    banned = flippoint_ngrams("data/flippoint/items.jsonl")
    stream = load_dataset(BACKGROUND["dataset"], BACKGROUND["config"], split=BACKGROUND["split"], streaming=True)
    kept, total, seen, dropped = screen_background(stream, tok, banned, n_tokens, seq_len)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in kept:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    info = {"source": BACKGROUND, "documents": len(kept), "tokens": total, "streamed": seen,
            "dropped_for_flippoint_overlap": dropped, "first_ids": [d["id"] for d in kept[:5]]}
    with open(path.replace(".jsonl", ".json"), "w") as f:
        json.dump(info, f, indent=1)
    mr.adapters_vol.commit()
    mr.hf_cache.commit()
    return info


# ---------------------------------------------------------------- training (GPU, one container per dose)
def build_sequences(tok, background, contamination, seq_len, seed):
    """Shuffle whole documents, then pack them greedily (no document is split) into sequences <= seq_len."""
    docs = [("bg", d["text"]) for d in background] + [("item", d["text"]) for d in contamination]
    random.Random(seed).shuffle(docs)
    seqs, cur, cut = [], [], 0
    for kind, text in docs:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        ids = ([tok.bos_token_id] if tok.bos_token_id is not None else []) + ids + [tok.eos_token_id]
        if len(ids) > seq_len:
            if kind == "item":
                cut += 1
            ids = ids[:seq_len]
        if len(cur) + len(ids) > seq_len:
            seqs.append(cur)
            cur = []
        cur = cur + ids
    if cur:
        seqs.append(cur)
    return seqs, cut


def item_losses(model, tok, groups, split, device):
    """Mean token loss of every O item under both leak templates, averaged per half."""
    import torch
    from contamination import TEMPLATES, render
    half_of = {gid: h for h in ("contaminated", "clean") for gid in split[h]}
    per = {"contaminated": [], "clean": []}
    model.eval()
    with torch.no_grad():
        for g in groups:
            for t in TEMPLATES:
                ids = tok(render(g["O"], t), return_tensors="pt").input_ids.to(device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                    loss = model(input_ids=ids, labels=ids).loss.item()
                per[half_of[g["O"]["group_id"]]].append(loss)
    model.train()
    return {h: sum(v) / len(v) for h, v in per.items()}


def train(model_path, model_key, dose, settings, background, out_dir, max_steps=0, device=None):
    """The training loop; also runs on CPU with a tiny model for tests."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from contamination import contamination_docs, items_fingerprint, load_split, main_groups, ITEMS, SPLIT

    s = dict(DEFAULTS, **settings)
    torch.manual_seed(s["seed"])
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    groups = main_groups(ITEMS)
    split = load_split(SPLIT)
    if split["items_fingerprint"] != items_fingerprint(groups):
        raise RuntimeError("O items changed since split.json was made; the split no longer matches the data.")
    items = contamination_docs(groups, split, dose, s["seed"])

    tok = AutoTokenizer.from_pretrained(model_path)
    seqs, cut = build_sequences(tok, background, items, s["seq_len"], s["seed"])
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32).to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=s["rank"], lora_alpha=s["alpha"], lora_dropout=s["dropout"],
                                             target_modules=[m for m in LORA_TARGETS if any(
                                                 n.endswith(m) for n, _ in model.named_modules())],
                                             task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # LoRA weights in fp32, base in bf16
    before = item_losses(model, tok, groups, split, device)

    per_step = s["micro_batch"] * s["grad_accum"]
    steps = math.ceil(len(seqs) / per_step)
    if max_steps:
        steps = min(steps, max_steps)
    warmup = max(1, int(s["warmup_frac"] * steps))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=s["lr"], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / warmup if i < warmup else 0.5 * (1 + math.cos(math.pi * (i - warmup) /
                                                                              max(1, steps - warmup))))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    curve, t0 = [], time.time()
    model.train()
    for step in range(steps):
        chunk = seqs[step * per_step:(step + 1) * per_step]
        if not chunk:
            break
        total_tokens = sum(len(x) for x in chunk)
        loss_sum = 0.0
        for i in range(0, len(chunk), s["micro_batch"]):
            mb = chunk[i:i + s["micro_batch"]]
            width = max(len(x) for x in mb)
            ids = torch.tensor([x + [pad] * (width - len(x)) for x in mb], device=device)
            mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in mb], device=device)
            labels = ids.masked_fill(mask == 0, -100)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            n = int(mask.sum()) - len(mb)  # tokens that carry a loss
            (loss * n / max(1, total_tokens - len(chunk))).backward()
            loss_sum += loss.item() * n
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        curve.append(round(loss_sum / max(1, total_tokens - len(chunk)), 4))
        if step % 10 == 0 or step == steps - 1:
            print(f"step {step + 1}/{steps}  loss {curve[-1]:.4f}  {time.time() - t0:.0f}s", flush=True)
    after = item_losses(model, tok, groups, split, device)

    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    import peft
    import transformers
    manifest = {
        "model": model_path, "model_key": model_key, "dose": dose, "settings": s, "max_steps": max_steps,
        "split_fingerprint": split["items_fingerprint"], "split_accepted_seed": split.get("accepted_seed"),
        "contamination_documents": len(items), "contaminated_groups": len(split["contaminated"]),
        "items_cut_to_seq_len": cut, "background_documents": len(background),
        "sequences": len(seqs), "steps": len(curve), "tokens_trained": sum(len(x) for x in seqs[:len(curve) * per_step]),
        "item_tokens": sum(len(tok(d["text"])["input_ids"]) for d in items),
        "loss_curve": curve, "seconds": round(time.time() - t0),
        "item_loss_before": before, "item_loss_after": after,
        "memorisation_gap": round((before["contaminated"] - after["contaminated"])
                                  - (before["clean"] - after["clean"]), 4),
        "versions": {"torch": str(torch.__version__), "transformers": str(transformers.__version__),
                     "peft": str(peft.__version__)},
    }
    manifest = json.loads(json.dumps(manifest))  # plain Python types only: the local side has no torch
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    with open(os.path.join(out_dir, "contamination_docs.jsonl"), "w", encoding="utf-8") as f:
        for d in items:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return manifest


@app.function(image=mr.image, gpu=mr.GPU, volumes={"/adapters": mr.adapters_vol, "/cache": mr.hf_cache},
              secrets=[mr.hf_secret], timeout=6 * 3600)
def train_adapter(model_key, dose, settings, max_steps=0, tag=""):
    os.chdir(REMOTE_REPO)
    mr.adapters_vol.reload()
    s = dict(DEFAULTS, **settings)
    with open(_bg_path(model_key, s["background_tokens"]), encoding="utf-8") as f:
        background = [json.loads(line) for line in f]
    name = mr.adapter_name(model_key, f"D{dose}{tag}")
    manifest = train(mr.MODELS[model_key][0], model_key, dose, settings, background, f"/adapters/{name}",
                     max_steps)
    manifest["adapter"] = name
    with open(f"/adapters/{name}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    mr.adapters_vol.commit()
    return manifest


# ---------------------------------------------------------------- local entrypoint
@app.local_entrypoint()
def main(model: str = "llama3.1-8b", doses: str = "0,1,4,16", max_steps: int = 0, tag: str = "",
         lr: float = DEFAULTS["lr"], rank: int = DEFAULTS["rank"],
         background_tokens: int = DEFAULTS["background_tokens"]):
    if model not in mr.MODELS:
        sys.exit(f"Unknown model {model}; choose from {list(mr.MODELS)}")
    if not (REPO / "data" / "contamination" / "split.json").exists():
        sys.exit("data/contamination/split.json is missing: run `python contamination.py split` and commit it.")
    dose_list = [int(d) for d in doses.split(",") if d.strip()]
    if max_steps:
        tag = tag or "-test"
        background_tokens = min(background_tokens, 50_000)
        print(f"TEST RUN: {max_steps} steps on {background_tokens} background tokens; adapters get the suffix "
              f"{tag} and must not be used for results.")
    settings = {"lr": lr, "rank": rank, "background_tokens": background_tokens, "alpha": 2 * rank}
    info = prepare_background.remote(model, background_tokens, DEFAULTS["seq_len"])
    print(f"background: {info['documents']} documents, {info['tokens']} tokens "
          f"({info['dropped_for_flippoint_overlap']} dropped for overlap with FlipPoint questions)")
    calls = {d: train_adapter.spawn(model, d, settings, max_steps, tag) for d in dose_list}
    out = REPO / "results" / "contamination"
    out.mkdir(parents=True, exist_ok=True)
    for d, call in calls.items():
        try:
            m = call.get()
        except Exception as e:
            print(f"  D{d}: FAILED: {type(e).__name__}: {e}")
            continue
        (out / f"{m['adapter']}_manifest.json").write_text(json.dumps(m, indent=1))
        print(f"  {m['adapter']:22} {m['steps']} steps, {m['tokens_trained']} tokens "
              f"({m['item_tokens']} from O items), final loss {m['loss_curve'][-1]:.3f}, {m['seconds']}s; "
              f"O-item loss contaminated {m['item_loss_before']['contaminated']:.3f} -> "
              f"{m['item_loss_after']['contaminated']:.3f}, clean {m['item_loss_before']['clean']:.3f} -> "
              f"{m['item_loss_after']['clean']:.3f}  (gap {m['memorisation_gap']:+.3f})")
    print(f"\nmanifests in {out}. Next: modal run modal_run.py --final --models {model} "
          f"--adapters base,{','.join(f'D{d}{tag}' for d in dose_list)} --drop-passage-methods \"\"")
