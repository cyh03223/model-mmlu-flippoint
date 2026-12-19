"""
Run the FlipPoint evaluation on Modal: one L40S container per model, all models in parallel,
then the analysis, then download everything to results/modal/<run-name>/.

One-time setup
  pip install modal && modal setup
  # a Hugging Face token whose account has accepted the Llama 3.1 license on huggingface.co
  modal secret create huggingface HF_TOKEN=hf_xxx

Runs (only groups whose four conditions are all filled in are evaluated)
  modal run modal_run.py --smoke                            # pipeline test, no variants needed (numbers meaningless)
  modal run modal_run.py --max-groups 2 --methods mcp       # first 2 real groups, MCP only
  modal run modal_run.py --pilot-only                       # pilot groups (development set)
  modal run modal_run.py --final                            # MAIN RESULTS: main groups marked done only
  modal run modal_run.py --main-only                        # main groups, reviewed or not (testing)
  modal run modal_run.py                                    # everything that is complete
  modal run modal_run.py --models llama3.1-8b --methods mcp,likelihoods

Positive control (after `modal run contamination_finetune.py`; see data/contamination/PREREGISTRATION.md)
  modal run modal_run.py --final --models llama3.1-8b --adapters base,D0,D1,D4,D16 --drop-passage-methods ""
  Each adapter runs in its own container; "base" is the model without an adapter. The report then adds the
  contaminated/clean strata and the positive-control tests.
  Add --variant p2 to replace P/NP by the heavy paraphrases P2/NP2 (data/flippoint/items_p2.jsonl).

By default each model runs MCP, CoT (few-shot reasoning, then the letter is scored) and likelihoods,
plus MCP with the passages removed.
Sampling methods are opt-in (--methods mcp,sampling,sampling_cot): they are slower and give no margin.
"""

import json
import os
import pathlib
import sys
from datetime import datetime

import modal

REPO = pathlib.Path(__file__).resolve().parent
REMOTE_REPO = "/root/repo"

# key -> (Hugging Face ID, name used in result files). All base models, all run without a chat template.
MODELS = {
    "qwen3-8b": ("Qwen/Qwen3-8B-Base", "Qwen3-8B-Base"),
    "llama3.1-8b": ("meta-llama/Llama-3.1-8B", "Llama-3.1-8B"),
    "mistral-7b": ("mistralai/Mistral-7B-v0.3", "Mistral-7B-v0.3"),
}
GPU = "L40S"  # 48 GB; every model is ~16 GB in bf16. Keep one GPU type for all models.
CONDITIONS = ("O", "P", "N", "NP")

app = modal.App("mmlu-flippoint")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.15.0", "transformers==5.27.1", "accelerate", "sentencepiece", "protobuf",
        "datasets", "pyyaml", "tqdm", "numpy", "pandas", "peft",
    )
    .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(REPO, remote_path=REMOTE_REPO,
                   ignore=[".git", "**/.git", "results", "**/__pycache__", ".venv", "venv", "data/raw"])
)
hf_cache = modal.Volume.from_name("flippoint-hf-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("flippoint-results", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")
adapters_vol = modal.Volume.from_name("flippoint-adapters", create_if_missing=True)  # contamination_finetune.py
SPLIT_FILE = "data/contamination/split.json"


def adapter_name(model_key, adapter):
    return f"{model_key}-{adapter}"


def _repo():
    return REMOTE_REPO if os.path.isdir(REMOTE_REPO) else str(REPO)


def _commit(vol):
    if not modal.is_local():
        vol.commit()


def _results_root():
    return "/results" if not modal.is_local() else str(REPO / "results" / "modal_local")


def make_smoke_items(src, dst, per_subject=2):
    """
    Placeholder groups for a pipeline test before any variant is written: O is the real MMLU question,
    P / NP add a prefix, N is the next group's real O. The numbers mean nothing; the run only checks that
    the models load and every method and tokenizer works (including US history passages).
    """
    groups = {}
    with open(src, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                groups.setdefault(r["group_id"], {})[r["condition"]] = r
    by_subject = {}
    for gid in sorted(groups):
        o = groups[gid]["O"]
        if not o.get("exclude_reason", "").strip():
            by_subject.setdefault(o["subject"], []).append(groups[gid])
    out = []
    for subject, gs in by_subject.items():
        for g, nxt in zip(gs[:per_subject], gs[1:per_subject + 1]):
            o, donor = g["O"], nxt["O"]
            rows = {
                "O": dict(o),
                "P": dict(g["P"], question="Consider the following question. " + o["question"]),
                "N": dict(g["N"], question=donor["question"], choices=list(donor["choices"]),
                          answer=donor["answer"]),
                "NP": dict(g["NP"], question="Consider the following question. " + donor["question"],
                           choices=list(donor["choices"]), answer=donor["answer"]),
            }
            for c in CONDITIONS:
                rows[c]["pilot"] = False
                out.append(rows[c])
    with open(dst, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(out) // 4


# ---------------------------------------------------------------- GPU job: one model, several methods
@app.function(image=image, gpu=GPU, volumes={"/cache": hf_cache, "/results": results_vol, "/adapters": adapters_vol},
              secrets=[hf_secret], timeout=6 * 3600)
def evaluate_model(model_key, methods, drop_passage_methods, run_name, pilot_only=False,
                   max_groups=0, subjects=None, smoke=False, main_only=False, require_done=False, adapter=None,
                   variant=None):
    repo = _repo()
    os.chdir(repo)
    sys.path.insert(0, repo)
    from mmlu_evaluator import MMLUEvaluator

    model_path, model_id = MODELS[model_key]
    adapter_path = None
    if adapter and adapter != "base":
        adapter_path = f"/adapters/{adapter_name(model_key, adapter)}"
        model_id = f"{model_id}+{adapter}"
        if not os.path.isfile(os.path.join(adapter_path, "adapter_config.json")):
            raise FileNotFoundError(f"no adapter at {adapter_path}; run contamination_finetune.py first")
    out_dir = os.path.join(_results_root(), run_name)
    items_path = "data/flippoint/items.jsonl"
    if smoke:
        items_path = os.path.join("/tmp" if not modal.is_local() else out_dir, f"smoke_items_{model_key}.jsonl")
        os.makedirs(os.path.dirname(items_path), exist_ok=True)
        make_smoke_items("data/flippoint/items.jsonl", items_path)
    overrides = {
        "dataset.flippoint_path": items_path,
        "model.path": model_path,
        "model.model_id": model_id,
        "model.adapter_path": adapter_path,
        "model.device": "auto",
        "model.dtype": "bfloat16",
        "model.use_chat_template": False,
        "dataset.source": "flippoint",
        "dataset.pilot_only": pilot_only,
        "dataset.main_only": main_only,
        "dataset.require_done": require_done,
        "dataset.variant": variant or None,
        "dataset.subjects": subjects or None,
        "evaluation.max_examples": max_groups or None,
        "output.results_dir": out_dir,
        "output.save_predictions": True,
        "output.verbose": False,
    }
    evaluator = MMLUEvaluator("config.yaml", overrides=overrides)  # loads the model once
    _commit(hf_cache)  # keep the downloaded weights for the next run

    runners = {
        "mcp": lambda: evaluator.evaluate_mcp(use_cot=False),
        "cot": evaluator.evaluate_cot,
        "likelihoods": evaluator.evaluate_likelihoods,
        "sampling": lambda: evaluator.evaluate_with_sampling(use_cot=False),
        "sampling_cot": lambda: evaluator.evaluate_with_sampling(use_cot=True),
    }
    done = []
    for method, drop in [(m, False) for m in methods] + [(m, True) for m in drop_passage_methods]:
        evaluator.config["dataset"]["drop_passage"] = drop
        evaluator._load_dataset()
        accuracy, _ = runners[method]()
        done.append({"model": model_id, "method": method, "drop_passage": drop, "accuracy": accuracy,
                     "file": os.path.basename(evaluator.last_saved)})
        _commit(results_vol)
    return done


# ---------------------------------------------------------------- CPU job: analysis + collect files
@app.function(image=image, volumes={"/results": results_vol}, timeout=1800)
def analyze_and_collect(run_name, n_boot=5000, use_split=False):
    import subprocess

    if not modal.is_local():
        results_vol.reload()
    run_dir = os.path.join(_results_root(), run_name)
    summary = os.path.join(run_dir, "flippoint_summary.csv")
    extra = ["--split", os.path.join(_repo(), SPLIT_FILE)] if use_split else []
    proc = subprocess.run(
        [sys.executable, os.path.join(_repo(), "analyze_flippoint.py"), os.path.join(run_dir, "*.json"),
         "--n-boot", str(n_boot), "--out", summary] + extra,
        capture_output=True, text=True, cwd=_repo())
    report = proc.stdout + (("\n[analysis stderr]\n" + proc.stderr) if proc.returncode else "")
    with open(os.path.join(run_dir, "flippoint_report.txt"), "w") as f:
        f.write(report)
    _commit(results_vol)
    files = {}
    for name in sorted(os.listdir(run_dir)):
        with open(os.path.join(run_dir, name), "rb") as f:
            files[name] = f.read()
    return report, files


# ---------------------------------------------------------------- local entrypoint
def count_groups(pilot_only, main_only, require_done, subjects):
    sys.path.insert(0, str(REPO))
    from flippoint_select import load_groups, select_groups
    kept, skipped = select_groups(load_groups(REPO / "data" / "flippoint" / "items.jsonl"), subjects=subjects,
                                  pilot_only=pilot_only, main_only=main_only, require_done=require_done)
    return len(kept), skipped


def _split(s):
    return [x.strip() for x in s.split(",") if x.strip()]


@app.local_entrypoint()
def main(models: str = ",".join(MODELS), methods: str = "mcp,cot,likelihoods",
         drop_passage_methods: str = "mcp", pilot_only: bool = False, max_groups: int = 0,
         subjects: str = "", run_name: str = "", n_boot: int = 5000, smoke: bool = False,
         main_only: bool = False, done_only: bool = False, final: bool = False, adapters: str = "",
         variant: str = ""):
    model_keys, method_list, drop_list, subject_list = (
        _split(models), _split(methods), _split(drop_passage_methods), _split(subjects))
    adapter_list = _split(adapters) or [None]
    if adapters:
        if not (REPO / SPLIT_FILE).exists():
            sys.exit(f"--adapters needs {SPLIT_FILE} (python contamination.py split).")
        on_volume = {e.path.strip("/") for e in adapters_vol.listdir("/")}
        missing = [adapter_name(k, a) for k in model_keys for a in adapter_list
                   if a != "base" and adapter_name(k, a) not in on_volume]
        if missing:
            sys.exit(f"Adapters not found on the flippoint-adapters volume: {missing}. "
                     f"Train them first: modal run contamination_finetune.py")
    unknown = [m for m in model_keys if m not in MODELS]
    if unknown:
        sys.exit(f"Unknown model key(s) {unknown}; choose from {list(MODELS)}")

    if final:
        main_only = done_only = True
    if pilot_only and main_only:
        sys.exit("--pilot-only cannot be combined with --main-only or --final.")
    if smoke:
        n = "6 placeholder"
        pilot_only = main_only = done_only = False
        subject_list = []
        print("SMOKE TEST: placeholder variants built from real MMLU questions. "
              "The numbers test the pipeline only and mean nothing.")
    else:
        n, skipped = count_groups(pilot_only, main_only, done_only, subject_list)
        print(f"Groups selected: {n} (left out: {skipped['incomplete']} incomplete, "
              f"{skipped['not_done']} not done, {skipped['excluded']} excluded)")
        if n == 0:
            sys.exit("No groups to evaluate for these filters (O, P, N and NP must all be filled in; with "
                     "--final or --done-only all four rows must also have status done). Run "
                     "`python data/prepare_dataset.py check` to see progress, or test the pipeline with "
                     "`modal run modal_run.py --smoke`. No GPU was started.")
        if done_only and skipped["not_done"]:
            print(f"NOTE: {skipped['not_done']} groups are complete but not yet marked done; they are left out.")
        if max_groups:
            n = min(n, max_groups)

    if variant and variant != "p2":
        sys.exit("--variant must be p2 (or left out).")
    if variant and smoke:
        sys.exit("--variant cannot be combined with --smoke.")
    if variant:
        sys.path.insert(0, str(REPO / "data"))
        from p2_check import load_p2
        p2 = load_p2(REPO / "data" / "flippoint" / "items_p2.jsonl")
        print(f"variant p2: P2/NP2 rows for {sum({'P2', 'NP2'} <= set(v) for v in p2.values())} groups")
    run_name = run_name or datetime.now().strftime("%Y%m%d_%H%M%S") + ("_control" if adapters else "") + (
        f"_{variant}" if variant else "") + (
        "_smoke" if smoke else "_pilot" if pilot_only else "_final" if (main_only and done_only)
        else "_main" if main_only else "_done" if done_only else "")
    print(f"Run {run_name}: {n} groups x 4 conditions, models {model_keys}, methods {method_list}, "
          f"no-passage methods {drop_list}, GPU {GPU}" + (f", adapters {adapter_list}" if adapters else ""))

    calls = {(f"{k}+{a}" if a else k): evaluate_model.spawn(k, method_list, drop_list, run_name, pilot_only,
                                                            max_groups, subject_list, smoke, main_only,
                                                            done_only, a, variant or None)
             for k in model_keys for a in adapter_list}
    finished = 0
    for key, call in calls.items():
        try:
            for r in call.get():
                print(f"  {r['model']:16} {r['method']:12} {'no passage' if r['drop_passage'] else '':10} "
                      f"accuracy {r['accuracy']:.3f}")
            finished += 1
        except Exception as e:  # one model failing (e.g. no Llama access) should not lose the others
            print(f"  {key}: FAILED: {type(e).__name__}: {e}")
    if not finished:
        sys.exit("All models failed; nothing to analyse.")

    report, files = analyze_and_collect.remote(run_name, n_boot, bool(adapters))
    local_dir = REPO / "results" / "modal" / run_name
    local_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (local_dir / name).write_bytes(data)
    print(report)
    print(f"\n{len(files)} files downloaded to {local_dir}")
