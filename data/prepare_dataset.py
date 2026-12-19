"""
Build the four-condition MMLU FlipPoint dataset (Plan step 1).

Conditions per group:
  O  = original MMLU test question            (filled automatically)
  P  = minimal paraphrase of O                (question to write; choices/answer copied from O)
  N  = structurally matched novel question    (all to write)
  NP = minimal paraphrase of N                (question to write; choices/answer should copy N)

Subcommands
  sample   draw the stratified random sample, auto-screen, write the template
  replace  swap out groups you marked with an exclude_reason, drawing from the reserve
  check    validate the template and print progress / balance statistics
  upgrade  bring an existing template up to date without touching your edits: add new fields,
           mark sampled groups that are known MMLU errors (then run `replace`), clean the reserve

Passage groups (US history) carry `passage_dependence` on the O and N rows:
  "dependent"    the stem can only be answered from the passage
  "independent"  the stem is a knowledge question; the passage is context only
  null           not labelled yet
`passage_dependence_suggested` on the O row is an automatic first guess to confirm or overrule;
N should get the same label as its O.

Examples
  python data/prepare_dataset.py sample --out data/flippoint
  python data/prepare_dataset.py replace --out data/flippoint
  python data/prepare_dataset.py check --out data/flippoint
  python data/prepare_dataset.py upgrade --out data/flippoint && python data/prepare_dataset.py replace --out data/flippoint
"""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

DEFAULT_SUBJECTS = ["high_school_biology", "high_school_chemistry", "high_school_us_history"]
SHORT = {
    "high_school_biology": "bio",
    "high_school_chemistry": "chem",
    "high_school_world_history": "whist",
    "high_school_government_and_politics": "gov",
    "high_school_us_history": "ushist",
}


def short_name(subject):
    return SHORT.get(subject, subject.replace("high_school_", "hs_"))
CONDITIONS = ["O", "P", "N", "NP"]

# ---------------------------------------------------------------- screening rules
COMBO_CHOICE = re.compile(
    r"\b(all|none|both|neither)\s+of\s+the\s+(above|these|options|choices)\b"
    r"|\b[A-D]\s*(,\s*[A-D]\s*)*(and|&)\s*[A-D]\b"
    r"|^\s*[A-D]\s+only\s*$",
    re.IGNORECASE,
)
VISUAL_REF = re.compile(
    r"\b(see|in|the following|shown in|shown|above|below|accompanying)\s+(the\s+)?"
    r"(figure|diagram|graph|image|picture|chart|illustration)\b",
    re.IGNORECASE,
)
# the stem (last line) points at a visual the text-only item does not contain, e.g. "found in this cartoon"
# Pointing words only ("this cartoon", "the map above"); a plain "the graph of [A] versus time"
# describes a graph in words and stays in.
_VISUAL = r"(political\s+)?(cartoon|map|photograph|photo|image|picture|chart|graph|poster|illustration|painting|drawing)s?"
STEM_VISUAL_REF = re.compile(
    rf"\b(this|these|above|following|accompanying)\s+{_VISUAL}\b"
    rf"|\bthe\s+{_VISUAL}\s+(above|below|shown)\b",
    re.IGNORECASE,
)
PASSAGE_MARKER =re.compile(r"this question refers to the following information", re.IGNORECASE)
PASSAGE_CHARS = 600  # questions longer than this are flagged as passage-based


def screen(example, seen_questions):
    """Return (hard_exclusion_reasons, soft_flags)."""
    reasons = []
    q, choices = example["question"], list(example["choices"])
    if len(choices) != 4:
        reasons.append(f"choices={len(choices)}")
    if any(not str(c).strip() for c in choices):
        reasons.append("empty_choice")
    if len(set(str(c).strip() for c in choices)) < len(choices):  # case-sensitive on purpose
        reasons.append("duplicate_choices")
    if any(COMBO_CHOICE.search(str(c)) for c in choices):
        reasons.append("combination_choice")
    lines = [ln for ln in q.strip().splitlines() if ln.strip()]
    stem, passage = lines[-1] if lines else "", "\n".join(lines[:-1])
    if VISUAL_REF.search(q) or STEM_VISUAL_REF.search(stem):
        reasons.append("visual_reference")
    # same stem with different options is a different question (common in MMLU chemistry)
    key = re.sub(r"\s+", " ", (q + " || " + " | ".join(sorted(map(str, choices)))).strip().lower())
    if key in seen_questions:
        reasons.append("duplicate_question")
    seen_questions.add(key)
    has_passage = bool(PASSAGE_MARKER.search(q)) or len(q) > PASSAGE_CHARS
    # MMLU history passages are shared by several questions; same id = same source passage
    passage_id = hashlib.sha1(passage.strip().encode()).hexdigest()[:8] if has_passage and passage else None
    return reasons, {"has_passage": has_passage, "passage_id": passage_id, "question_chars": len(q)}


# ---------------------------------------------------------------- io helpers
def load_subject(subject, local_dir=None):
    """Return a list of dicts with question/choices/answer in MMLU test order."""
    if local_dir:
        import pandas as pd
        cands = [
            os.path.join(local_dir, f"{subject}.parquet"),
            os.path.join(local_dir, subject, "test-00000-of-00001.parquet"),
        ]
        path = next((p for p in cands if os.path.exists(p)), None)
        if path is None:
            sys.exit(f"Not found for {subject}: tried {cands}")
        rows = pd.read_parquet(path).to_dict("records")
    else:
        from datasets import load_dataset
        rows = list(load_dataset("cais/mmlu", subject, split="test"))
    return [
        {"question": r["question"], "choices": [str(c) for c in r["choices"]], "answer": int(r["answer"])}
        for r in rows
    ]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


LOG_FIELDS = ["stage", "subject", "mmlu_index", "group_id", "reasons", "question_preview"]


def append_log(path, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


DEPENDENCE_VALUES = ("dependent", "independent")
DIFFICULTY_VALUES = (1, 2, 3)  # 1 easy, 2 medium, 3 hard (data/AUTHORING.md section 4)
STEM_REFERS = re.compile(
    r"\b(above|passage|excerpt|quot(e|ed|ation)|letter|speech|address|poem|song|author|writer|speaker"
    r"|document|source|according to|described|mentioned|referred to|expressed|sentiments?|point of view"
    r"|the (article|report|petition|proclamation|statement|argument|text|editorial|memoir|diary|account|essay))\b",
    re.IGNORECASE,
)


def suggest_dependence(question):
    """First guess: does the stem point back at the passage (by wording or by the source's name)?"""
    lines = [ln for ln in question.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return None
    stem, passage_lines = lines[-1], lines[:-1]
    if STEM_REFERS.search(stem):
        return "dependent"
    # attribution lines: not the quoted text itself and not the "This question refers..." marker
    attributions = [ln for ln in passage_lines
                    if not ln.lstrip().startswith(('"', "“", "'")) and not PASSAGE_MARKER.search(ln)]
    names = {n for ln in attributions for n in re.findall(r"\b[A-Z][a-z]{2,}\b", ln.split(",")[0])}
    if any(re.search(rf"\b{re.escape(n)}\b", stem) for n in names):
        return "dependent"
    return "independent"


# MMLU test items whose stem does not match the passage they ship with (found by hand, Dec 2026).
# They cannot be answered as intended, so they are excluded and never drawn as replacements.
KNOWN_MMLU_ERRORS = {
    "high_school_biology": {
        51: "MMLU error: the correct option (A) is just the digit 0; its text is missing",
        292: "MMLU error: AB blood type is codominance (A), but the answer key says polygenic (C)",
        114: "MMLU error: answer key says Porifera (B) has a true coelom; sponges have none, Annelida (C) is correct",
        49: "MMLU error: answer key says ozone destruction (C) is a biotic factor; the biotic one is the food resource (D)",
    },
    "high_school_chemistry": {
        183: "MMLU error: the stem is only the equation S(s) + O2(g) -> SO2(g); the question itself is missing",
    },
    "high_school_us_history": {
        17: "MMLU error: stem asks about a third excerpt whose text is missing (only its citation)",
        21: "MMLU error: stem asks about Federalist #15, passage is Col. Samuel Thomas testimony",
        43: "MMLU error: stem asks about Federalist #15, passage is Col. Samuel Thomas testimony",
        70: "MMLU error: stem names Susan B. Anthony, passage is King's Letter from a Birmingham Jail",
        116: "MMLU error: stem names Susan B. Anthony, passage is King's Letter from a Birmingham Jail",
        175: "MMLU error: stem asks about Martin Luther King, passage is Andrew Jackson on Indian removal (1829)",
        194: "MMLU error: stem asks about Martin Luther King, passage is Andrew Jackson on Indian removal (1829)",
        6: "MMLU error: answer key says B (Washington accepted the Federalist endorsement); A is the accurate statement",
    },
}


def known_error(subject, mmlu_index):
    return KNOWN_MMLU_ERRORS.get(subject, {}).get(mmlu_index)


def make_group(group_id, subject, idx, ex, flags, pilot):
    base = {
        "group_id": group_id,
        "subject": subject,
        "pilot": pilot,
        "has_passage": flags["has_passage"],
        "passage_id": flags.get("passage_id"),  # O's source passage; groups sharing it can share one new N passage
        "difficulty": None,     # human rating 1-3 on O and N (data/AUTHORING.md section 4)
        "author_notes": "",
        "exclude_reason": "",    # set on the O row to drop this group (then run `replace`)
    }
    o = dict(base, condition="O", mmlu_index=idx, question=ex["question"],
             choices=ex["choices"], answer=ex["answer"], status="done")
    p = dict(base, condition="P", mmlu_index=idx, question="",
             choices=list(ex["choices"]), answer=ex["answer"], status="todo")
    n = dict(base, condition="N", mmlu_index=None, question="",
             choices=["", "", "", ""], answer=None, status="todo")
    np_ = dict(base, condition="NP", mmlu_index=None, question="",
               choices=["", "", "", ""], answer=None, status="todo")
    if flags["has_passage"]:
        add_dependence_fields(o)
        add_dependence_fields(n)
    return [o, p, n, np_]


def add_dependence_fields(row):
    """Add passage_dependence (and, on O, the suggestion) if missing. Returns True if the row changed."""
    changed = False
    if "passage_dependence" not in row:
        row["passage_dependence"] = None
        changed = True
    if row["condition"] == "O" and "passage_dependence_suggested" not in row:
        row["passage_dependence_suggested"] = suggest_dependence(row["question"])
        changed = True
    return changed


def paths(out):
    return {
        "items": os.path.join(out, "items.jsonl"),
        "reserve": os.path.join(out, "reserve.jsonl"),
        "log": os.path.join(out, "screening_log.csv"),
        "manifest": os.path.join(out, "manifest.json"),
    }


# ---------------------------------------------------------------- sample
def cmd_sample(a):
    P = paths(a.out)
    if os.path.exists(P["items"]) and not a.force:
        sys.exit(f"{P['items']} exists; use --force to overwrite (your edits would be lost).")
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(P["log"]):
        os.remove(P["log"])

    n_for = {s: a.n for s in a.subjects}
    for spec in a.n_override or []:
        subj, _, val = spec.partition("=")
        if subj not in n_for or not val.isdigit():
            sys.exit(f"Bad --n-override '{spec}': expected SUBJECT=INT with SUBJECT in --subjects")
        n_for[subj] = int(val)

    items, reserve, log, summary = [], [], [], {}
    for subject in a.subjects:
        data = load_subject(subject, a.local_dir)
        order = list(range(len(data)))
        random.Random(f"{a.seed}-{subject}").shuffle(order)  # per-subject stream: stable if subjects change

        seen, passed = set(), []
        reasons_count = Counter()
        for idx in order:
            reasons, flags = screen(data[idx], seen)
            if a.exclude_passages and flags["has_passage"]:
                reasons.append("passage")
            if reasons:
                reasons_count.update(reasons)
                log.append({"stage": "auto", "subject": subject, "mmlu_index": idx, "group_id": "",
                            "reasons": ";".join(reasons),
                            "question_preview": data[idx]["question"][:120].replace("\n", " ")})
            else:
                passed.append((idx, flags))

        n = n_for[subject]
        if len(passed) < n:
            print(f"WARNING {subject}: only {len(passed)} items pass screening (< {n})")
        short = short_name(subject)
        for k, (idx, flags) in enumerate(passed[:n]):
            gid = f"{short}-{k + 1:03d}"
            items += make_group(gid, subject, idx, data[idx], flags, pilot=k < a.pilot)
        for idx, flags in passed[n:]:
            reserve.append(dict(subject=subject, mmlu_index=idx, has_passage=flags["has_passage"],
                                passage_id=flags["passage_id"], **data[idx]))

        chosen = passed[:n]
        summary[subject] = {
            "test_size": len(data),
            "auto_excluded": len(data) - len(passed),
            "exclusion_reasons": dict(reasons_count),
            "sampled": len(chosen),
            "reserve": len(passed) - len(chosen),
            "sampled_with_passage": sum(f["has_passage"] for _, f in chosen),
            "sampled_distinct_passages": len({f["passage_id"] for _, f in chosen if f["passage_id"]}),
            "sampled_answer_positions": dict(sorted(Counter("ABCD"[data[i]["answer"]] for i, _ in chosen).items())),
        }

    # Known MMLU errors are swapped out by the same path an existing template takes (upgrade + replace),
    # so a fresh sample and an upgraded old one end up identical.
    marked, _, reserve = apply_known_errors(items, reserve)
    write_jsonl(P["items"], items)
    write_jsonl(P["reserve"], reserve)
    append_log(P["log"], log)
    if marked:
        print(f"Replacing {len(marked)} sampled known MMLU errors: {', '.join(marked)}")
        cmd_replace(a)
        os.remove(P["items"] + ".bak")
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": a.local_dir or "huggingface:cais/mmlu (test split)",
        "seed": a.seed, "n_per_subject": n_for, "pilot_per_subject": a.pilot,
        "exclude_passages": a.exclude_passages,
        "known_mmlu_errors_replaced": marked,  # subject counts below are before these replacements
        "subjects": summary,
    }
    with open(P["manifest"], "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nWrote {len(items)} rows ({len(items) // 4} groups) to {P['items']}")


# ---------------------------------------------------------------- replace
def cmd_replace(a):
    P = paths(a.out)
    items, reserve = read_jsonl(P["items"]), read_jsonl(P["reserve"])
    groups = defaultdict(list)
    for r in items:
        groups[r["group_id"]].append(r)

    drop = {g: rows for g, rows in groups.items()
            if any(r["condition"] == "O" and r.get("exclude_reason", "").strip() for r in rows)}
    if not drop:
        print("No groups marked with exclude_reason on their O row. Nothing to do.")
        return

    shutil.copy(P["items"], P["items"] + ".bak")
    next_num = defaultdict(int)
    for g in groups:
        pre, num = g.rsplit("-", 1)
        next_num[pre] = max(next_num[pre], int(num))

    log, kept = [], [r for r in items if r["group_id"] not in drop]
    for gid, rows in sorted(drop.items()):
        o = next(r for r in rows if r["condition"] == "O")
        log.append({"stage": "manual", "subject": o["subject"], "mmlu_index": o["mmlu_index"], "group_id": gid,
                    "reasons": o["exclude_reason"].strip(),
                    "question_preview": o["question"][:120].replace("\n", " ")})
        k = next((i for i, r in enumerate(reserve) if r["subject"] == o["subject"]), None)
        if k is None:
            print(f"WARNING: reserve empty for {o['subject']}; {gid} dropped without replacement")
            continue
        new = reserve.pop(k)
        pre = gid.rsplit("-", 1)[0]
        next_num[pre] += 1
        new_gid = f"{pre}-{next_num[pre]:03d}"
        kept += make_group(new_gid, new["subject"], new["mmlu_index"], new,
                           {"has_passage": new["has_passage"], "passage_id": new.get("passage_id")},
                           pilot=o["pilot"])
        print(f"{gid} -> {new_gid} (MMLU #{new['mmlu_index']}), reason: {o['exclude_reason'].strip()}")

    write_jsonl(P["items"], kept)
    write_jsonl(P["reserve"], reserve)
    append_log(P["log"], log)
    print(f"Backup of previous file: {P['items']}.bak")


# ---------------------------------------------------------------- check
def tokens(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def jaccard(a, b):
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / len(ta | tb) if ta | tb else 0.0


# ---------------------------------------------------------------- pilot difficulty gap
GAP_METHODS = ("mcp", "cot")  # the scored, with-passage methods; likelihoods and no-passage runs are left out


def pilot_gap_warnings(results_dir, groups, acc_gap, margin_gap):
    """Compare O and N on a finished run: mean accuracy and margin over every model x method in GAP_METHODS.

    Only rows whose question text still matches the current items are used, so a stale run (items edited
    since) cannot flag a group that has already been rewritten. Returns (warnings, n_compared, n_stale)."""
    import glob
    per = defaultdict(lambda: defaultdict(list))  # gid -> cond -> [(correct, margin)]
    stale = set()
    files = sorted(glob.glob(os.path.join(results_dir, "*.json")))
    if not files:
        return [f"--results {results_dir}: no result JSON files found"], 0, 0
    for f in files:
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("method") not in GAP_METHODS or d.get("drop_passage"):
            continue
        for r in d.get("results", []):
            g = groups.get(r.get("group_id"), {})
            cur = g.get(r.get("condition"))
            if r.get("condition") not in ("O", "N") or cur is None or "margin" not in r:
                continue
            if cur["question"].strip() != r["question"].strip() or list(cur["choices"]) != list(r["choices"]):
                stale.add(r["group_id"])
                continue
            per[r["group_id"]][r["condition"]].append((bool(r["correct"]), float(r["margin"])))
    out, n = [], 0
    for gid in sorted(per):
        if gid in stale or not per[gid]["O"] or not per[gid]["N"]:
            continue
        n += 1
        acc = {c: sum(x for x, _ in per[gid][c]) / len(per[gid][c]) for c in ("O", "N")}
        mar = {c: sum(m for _, m in per[gid][c]) / len(per[gid][c]) for c in ("O", "N")}
        if acc["N"] - acc["O"] >= acc_gap - 1e-9 or mar["N"] - mar["O"] >= margin_gap:
            out.append(f"{gid}/N: easier than O on the pilot run (accuracy O {acc['O']:.2f} vs N {acc['N']:.2f}, "
                       f"margin O {mar['O']:+.1f} vs N {mar['N']:+.1f} bits); make N harder by human judgment, "
                       f"not by tuning it to these models")
    return out, n, len(stale)


def cmd_check(a):
    items = read_jsonl(paths(a.out)["items"])
    groups = defaultdict(dict)
    for r in items:
        groups[r["group_id"]][r["condition"]] = r

    errors, warnings = [], []
    by_subject = defaultdict(lambda: Counter())
    n_answer_pos = defaultdict(Counter)
    sims = defaultdict(lambda: defaultdict(list))
    dependence = defaultdict(Counter)

    for gid, g in sorted(groups.items()):
        missing = [c for c in CONDITIONS if c not in g]
        if missing:
            errors.append(f"{gid}: missing conditions {missing}")
            continue
        subj = g["O"]["subject"]
        by_subject[subj]["groups"] += 1

        if g["O"].get("has_passage"):
            if "passage_dependence" not in g["O"]:
                errors.append(f"{gid}: no passage_dependence field (run `add-fields`)")
            for c in ("O", "N"):
                v = g[c].get("passage_dependence")
                if v is not None and v not in DEPENDENCE_VALUES:
                    errors.append(f"{gid}/{c}: passage_dependence={v!r}, expected one of {DEPENDENCE_VALUES} or null")
            dependence[subj][g["O"].get("passage_dependence") or "unlabelled"] += 1
        for c in ("O", "N"):
            v = g[c].get("difficulty")
            if v is not None and v not in DIFFICULTY_VALUES:
                errors.append(f"{gid}/{c}: difficulty={v!r}, expected one of {DIFFICULTY_VALUES} or null")
        complete = True
        for c in CONDITIONS:
            r = g[c]
            filled = (r["question"].strip() and len(r["choices"]) == 4
                      and all(str(x).strip() for x in r["choices"]) and r["answer"] in (0, 1, 2, 3))
            if not filled:
                complete = False
                if r["status"] == "done":
                    errors.append(f"{gid}/{c}: status=done but question/choices/answer incomplete")
                continue
            if len(set(x.strip() for x in r["choices"])) < 4:  # case matters (genotypes: Bb vs bb)
                errors.append(f"{gid}/{c}: duplicate choices")
        if not complete:
            continue
        by_subject[subj]["complete"] += 1

        O, Pp, N, NP = (g[c] for c in CONDITIONS)
        if Pp["question"].strip() == O["question"].strip():
            errors.append(f"{gid}/P: identical to O")
        if NP["question"].strip() == N["question"].strip():
            errors.append(f"{gid}/NP: identical to N")
        if N["question"].strip() == O["question"].strip():
            errors.append(f"{gid}/N: identical to O")
        if Pp["choices"] != O["choices"] or Pp["answer"] != O["answer"]:
            warnings.append(f"{gid}/P: choices/answer differ from O (intended?)")
        if NP["choices"] != N["choices"] or NP["answer"] != N["answer"]:
            warnings.append(f"{gid}/NP: choices/answer differ from N (intended?)")
        ratio = len(N["question"]) / max(1, len(O["question"]))
        lo, hi = (0.7, 1.4) if O.get("has_passage") else (0.5, 2.0)  # passages must match more tightly
        if not lo <= ratio <= hi:
            warnings.append(f"{gid}/N: length ratio to O = {ratio:.2f} (target {lo}-{hi})")
        o_right = str(O["choices"][O["answer"]]).strip().lower()
        if o_right in [str(c).strip().lower() for c in N["choices"]]:
            errors.append(f"{gid}/N: O's correct option {O['choices'][O['answer']]!r} appears among N's options "
                          f"(a memorized answer text would carry over; see data/AUTHORING.md)")
        if N["answer"] != O["answer"]:
            warnings.append(f"{gid}/N: correct answer at {'ABCD'[N['answer']]}, O has it at "
                            f"{'ABCD'[O['answer']]} (keep same position to cancel letter bias)")
        j_on = jaccard(O["question"] + " " + " ".join(O["choices"]), N["question"] + " " + " ".join(N["choices"]))
        if j_on > 0.7:
            warnings.append(f"{gid}/N: token overlap with O = {j_on:.2f} (too close to the original?)")
        if any(r["difficulty"] is None for r in (O, N)):
            warnings.append(f"{gid}: difficulty rating missing on O or N")
        if O.get("has_passage"):
            od, nd = O.get("passage_dependence"), N.get("passage_dependence")
            if od is None or nd is None:
                warnings.append(f"{gid}: passage_dependence not labelled on O or N")
            elif od != nd:
                warnings.append(f"{gid}/N: passage_dependence={nd} but O is {od} (N should match O)")

        n_answer_pos[subj]["ABCD"[N["answer"]]] += 1
        sims[subj]["O~P"].append(jaccard(O["question"], Pp["question"]))
        sims[subj]["N~NP"].append(jaccard(N["question"], NP["question"]))
        sims[subj]["O~N"].append(j_on)

    if a.results:
        gap, n_cmp, n_stale = pilot_gap_warnings(a.results, groups, a.max_acc_gap, a.max_margin_gap)
        warnings.extend(gap)
        print(f"pilot difficulty gap ({a.results}): {n_cmp} groups compared, {n_stale} skipped because their "
              f"items changed after that run, {len(gap)} flagged")
    print(f"{'subject':32} {'groups':>6} {'complete':>8}  N answer pos   mean Jaccard O~P / N~NP / O~N")
    for subj in sorted(by_subject):
        c = by_subject[subj]
        pos = " ".join(f"{k}{n_answer_pos[subj][k]}" for k in "ABCD")
        m = lambda k: (sum(sims[subj][k]) / len(sims[subj][k])) if sims[subj][k] else float("nan")
        print(f"{subj:32} {c['groups']:>6} {c['complete']:>8}  {pos:13}  "
              f"{m('O~P'):.2f} / {m('N~NP'):.2f} / {m('O~N'):.2f}")
    for subj in sorted(dependence):
        d = dependence[subj]
        print(f"{subj:32} passage_dependence on O: dependent {d['dependent']}, "
              f"independent {d['independent']}, unlabelled {d['unlabelled']}")

    for title, msgs in (("ERRORS", errors), ("WARNINGS", warnings)):
        if msgs:
            print(f"\n{title} ({len(msgs)}):")
            for msg in msgs[: a.max_messages]:
                print("  " + msg)
            if len(msgs) > a.max_messages:
                print(f"  ... {len(msgs) - a.max_messages} more")
    sys.exit(1 if errors else 0)


# ---------------------------------------------------------------- upgrade
def apply_known_errors(items, reserve):
    """Mark sampled groups that hit KNOWN_MMLU_ERRORS for exclusion and drop such items from the reserve."""
    marked = []
    for r in items:
        reason = known_error(r["subject"], r.get("mmlu_index")) if r["condition"] == "O" else None
        if reason and not r.get("exclude_reason", "").strip():
            r["exclude_reason"] = reason
            marked.append(r["group_id"])
    kept = [r for r in reserve if not known_error(r["subject"], r["mmlu_index"])]
    return marked, len(reserve) - len(kept), kept


def cmd_upgrade(a):
    P = paths(a.out)
    items, reserve = read_jsonl(P["items"]), read_jsonl(P["reserve"])
    added = sum(add_dependence_fields(r) for r in items
                if r.get("has_passage") and r["condition"] in ("O", "N"))
    marked, dropped, reserve = apply_known_errors(items, reserve)
    if not (added or marked or dropped):
        print("Template is up to date. Nothing changed.")
        return
    shutil.copy(P["items"], P["items"] + ".bak")
    shutil.copy(P["reserve"], P["reserve"] + ".bak")
    write_jsonl(P["items"], items)
    write_jsonl(P["reserve"], reserve)
    print(f"Added passage_dependence fields on {added} rows.")
    print(f"Removed {dropped} known MMLU errors from the reserve.")
    if marked:
        print(f"Marked {len(marked)} sampled groups as known MMLU errors: {', '.join(marked)}")
        print("Run `replace` to swap them out. Your other edits were not touched.")
    print(f"Backups: {P['items']}.bak, {P['reserve']}.bak")


# ---------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample")
    s.add_argument("--out", default="data/flippoint")
    s.add_argument("--subjects", nargs="+", default=DEFAULT_SUBJECTS)
    s.add_argument("--n", type=int, default=80, help="groups per subject")
    s.add_argument("--n-override", nargs="*", metavar="SUBJECT=INT",
                   help="per-subject group count, e.g. high_school_us_history=40")
    s.add_argument("--pilot", type=int, default=20, help="first k groups per subject marked pilot=true")
    s.add_argument("--seed", type=int, default=2026)
    s.add_argument("--local-dir", help="read parquet files from here instead of Hugging Face")
    s.add_argument("--exclude-passages", action="store_true", help="drop passage-based questions")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_sample)

    r = sub.add_parser("replace")
    r.add_argument("--out", default="data/flippoint")
    r.set_defaults(func=cmd_replace)

    c = sub.add_parser("check")
    c.add_argument("--out", default="data/flippoint")
    c.add_argument("--max-messages", type=int, default=40)
    c.add_argument("--results", default=None,
                   help="a run folder with evaluator JSON files (e.g. results/modal/<run>); flags groups whose "
                        "N came out much easier than O on the models in that run")
    c.add_argument("--max-acc-gap", type=float, default=1 / 3,
                   help="flag a group when N accuracy - O accuracy reaches this (default 1/3)")
    c.add_argument("--max-margin-gap", type=float, default=3.0,
                   help="flag a group when mean N margin - O margin (bits) reaches this (default 3)")
    c.set_defaults(func=cmd_check)

    u = sub.add_parser("upgrade", aliases=["add-fields"])
    u.add_argument("--out", default="data/flippoint")
    u.set_defaults(func=cmd_upgrade)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
