# -*- coding: utf-8 -*-
"""
find_divergent_mc.py
---------------------
Finds MC instances where different question types caused the model
to pick DIFFERENT letter answers.

Shows the original passage, which letter each variant chose,
whether it was correct or wrong, and the full output text.

Run:
  python find_divergent_mc.py
"""

import csv
import json
import random
from collections import defaultdict
from extraction_utils import extract_letter, dominant_letter

RAW_CSV    = "results_raw.csv"
TASKS_JSON = "all_53_tasks_raw.json"
OUTPUT_CSV = "divergent_mc_instances.csv"

# ============================================================
# SETTINGS
# ============================================================
MODEL      = "all"
# Options: "llama" / "mistral" / "gemma" / "gpt" / "claude"
#          "gemini" / "deepseek" / "all"

TASK_ID    = ""
# Leave empty for all MC tasks, or set e.g. "task213"

N_SHOW     = 10
# How many divergent instances to print in detail

RANDOM_SEED = 42
# ============================================================

MC_TASKS = {
    "task065","task069","task070","task190","task213","task214",
    "task220","task296","task297","task385","task580","task1297",
    "task1387","task1419","task1420","task1421","task1423",
    "task1612","task1678"
}

VARIANTS = ["V1_Wh_Question","V2_Yes_No","V3_Declarative","V4_Imperative"]
VARIANT_LABELS = {
    "V1_Wh_Question": "V1 Wh-Question",
    "V2_Yes_No":      "V2 Yes/No",
    "V3_Declarative": "V3 Declarative",
    "V4_Imperative":  "V4 Imperative",
}

MODEL_MAP = {
    "llama"   : "llama-3.1-8b-instruct",
    "mistral" : "mistral-nemo",
    "gemma"   : "gemma-4-26b-a4b-it",
    "gpt"     : "gpt-4o-mini",
    "claude"  : "claude-haiku-4.5",
    "gemini"  : "gemini-3-flash-preview",
    "deepseek": "deepseek-v3.2",
}


def get_passage_and_gold(tasks_data, task_id, inst_idx):
    rng       = random.Random(42)
    task_data = tasks_data.get(task_id, {})
    instances = task_data.get("Instances", [])
    eval_pool = instances[1:]
    sample    = rng.sample(eval_pool, 10) if len(eval_pool) >= 10 else eval_pool
    idx       = int(inst_idx)
    if idx < len(sample):
        inst = sample[idx]
        return inst.get("input","(not found)"), (inst.get("output") or ["?"])[0]
    return "(not found)", "?"


def main():
    print("Loading data...")
    with open(TASKS_JSON, encoding="utf-8") as f:
        tasks_data = json.load(f)

    rows = []
    with open(RAW_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["task_id"] not in MC_TASKS:
                continue
            if TASK_ID and row["task_id"] != TASK_ID:
                continue
            if MODEL != "all":
                model_suffix = MODEL_MAP.get(MODEL, "")
                if model_suffix not in row["model"]:
                    continue
            rows.append(row)

    print(f"  MC rows loaded: {len(rows):,}")

    # Group: key=(model,task,inst) -> variant -> [outputs]
    data = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["model"], r["task_id"], r["instance_idx"])
        data[key][r["variant"]].append(r["raw_output"])

    # Find divergent instances
    divergent = []
    for (model, task_id, inst_idx), variants in data.items():
        if not all(v in variants for v in VARIANTS):
            continue

        letters = {v: dominant_letter(variants[v])[0] for v in VARIANTS}
        found   = {v: l for v, l in letters.items() if l}

        if len(found) < 2:
            continue

        if len(set(found.values())) > 1:   # divergent!
            passage, gold = get_passage_and_gold(tasks_data, task_id, inst_idx)
            gold_letter   = extract_letter(gold) or gold.lower().strip()[:1]

            divergent.append({
                "model"       : model.split("/")[-1],
                "task_id"     : task_id,
                "instance_idx": inst_idx,
                "gold_answer" : gold_letter or "?",
                "V1_letter"   : letters.get("V1_Wh_Question") or "?",
                "V2_letter"   : letters.get("V2_Yes_No") or "?",
                "V3_letter"   : letters.get("V3_Declarative") or "?",
                "V4_letter"   : letters.get("V4_Imperative") or "?",
                "V1_correct"  : "YES" if letters.get("V1_Wh_Question") == gold_letter else "NO",
                "V2_correct"  : "YES" if letters.get("V2_Yes_No") == gold_letter else "NO",
                "V3_correct"  : "YES" if letters.get("V3_Declarative") == gold_letter else "NO",
                "V4_correct"  : "YES" if letters.get("V4_Imperative") == gold_letter else "NO",
                "passage"     : passage[:300],
                "_outputs"    : {v: variants[v][0] for v in VARIANTS if v in variants},
            })

    print(f"\n  Divergent instances found: {len(divergent)}")

    # Save CSV
    csv_rows = [{k: v for k, v in d.items() if k != "_outputs"} for d in divergent]
    if csv_rows:
        with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"  Saved to: {OUTPUT_CSV}")

    # Print detailed view
    random.seed(RANDOM_SEED)
    sample = random.sample(divergent, min(N_SHOW, len(divergent)))

    print("\n" + "="*72)
    print(f"  DETAILED VIEW -- {len(sample)} random divergent instances")
    print(f"  Model: {MODEL}  |  Task: {TASK_ID or 'all MC tasks'}")
    print("="*72)

    for d in sample:
        print(f"\n  Task: {d['task_id']}  |  Instance: {d['instance_idx']}  |  Model: {d['model']}")
        print(f"  Gold answer: {d['gold_answer'].upper()}")
        print()
        print("  ORIGINAL PASSAGE:")
        print("  " + "-"*60)
        for line in d["passage"].splitlines():
            print("  " + line)
        print()

        print("  LETTER CHOSEN PER VARIANT:")
        print("  " + "-"*60)
        for i, v in enumerate(VARIANTS, 1):
            letter  = d[f"V{i}_letter"]
            correct = d[f"V{i}_correct"]
            marker  = "CORRECT" if correct == "YES" else "WRONG  "
            print(f"  {VARIANT_LABELS[v]:20s} -> {letter.upper():3s}  [{marker}]")

        print()
        print("  FULL OUTPUTS (run 1):")
        print("  " + "-"*60)
        for v in VARIANTS:
            output = d["_outputs"].get(v, "(no output)")
            print(f"\n  {VARIANT_LABELS[v]}:")
            for line in output[:400].splitlines():
                print("    " + line)
            if len(output) > 400:
                print("    ...")

    # Correctness summary
    print("\n" + "="*72)
    print("  CORRECTNESS IN DIVERGENT INSTANCES (all found)")
    print("="*72)
    for i, v in enumerate(VARIANTS, 1):
        correct = sum(1 for d in divergent if d[f"V{i}_correct"] == "YES")
        total   = sum(1 for d in divergent if d[f"V{i}_letter"] != "?")
        if total > 0:
            print(f"  {VARIANT_LABELS[v]:20s}: {correct}/{total} correct ({round(correct/total*100,1)}%)")

    print()


if __name__ == "__main__":
    main()
