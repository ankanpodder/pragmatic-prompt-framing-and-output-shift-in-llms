# -*- coding: utf-8 -*-
"""
extract_samples.py
-------------------
Extracts a curated sample of outputs from results_raw.csv for use
in the paper's qualitative examples section.

Picks 10 carefully chosen tasks covering:
  - Clean MC examples (readable story completion)
  - Divergent MC examples (variants give different letters)
  - Classification examples (label vs free-form outputs)
  - Math/numerical examples (wrong answer due to framing)
  - High-convergence examples (all 4 variants agree)
  - Low-stability examples (V3 Declarative most variable)

Output:
  sample_outputs.csv    -- all 10 tasks x all models x 4 variants x 8 runs
  sample_passages.csv   -- original passages for each instance
  sample_summary.txt    -- human-readable summary of what was selected

Files needed:
  results_raw.csv
  all_53_tasks_raw.json

Run:
  python extract_samples.py
"""

import csv
import json
import random
import os
from collections import defaultdict

RAW_CSV    = "results_raw.csv"
TASKS_JSON = "all_53_tasks_raw.json"
OUT_CSV    = "sample_outputs.csv"
PASS_CSV   = "sample_passages.csv"
SUMM_TXT   = "sample_summary.txt"

# -- CURATED TASK SELECTION -------------------------------------------------
# 10 tasks chosen to cover all key findings in the paper

SELECTED = [

    # -- MC: CLEAN READABLE EXAMPLES ----------------------------------------
    {
        "task_id"     : "task213",
        "instance_idx": "0",
        "reason"      : "MC | ROCStories correct ending -- clean story, V3 gives minimal output vs V1 full reasoning",
        "category"    : "mc_clean",
    },
    {
        "task_id"     : "task297",
        "instance_idx": "2",
        "reason"      : "MC | StoryCloze -- high convergence task (85.7%), shows all 4 variants agreeing on same letter",
        "category"    : "mc_convergent",
    },

    # -- MC: DIVERGENT EXAMPLES (variants give different letters) -----------
    {
        "task_id"     : "task070",
        "instance_idx": "3",
        "reason"      : "MC | Abductive NLI incorrect -- most divergent task, variants pick different letters",
        "category"    : "mc_divergent",
    },
    {
        "task_id"     : "task069",
        "instance_idx": "1",
        "reason"      : "MC | Abductive NLI correct -- 2nd most divergent task, good contrast with task070",
        "category"    : "mc_divergent",
    },
    {
        "task_id"     : "task214",
        "instance_idx": "0",
        "reason"      : "MC | ROCStories INCORRECT ending -- task instruction not in prompt, shows missing context problem",
        "category"    : "mc_missing_instruction",
    },

    # -- MC: NUMERICAL / MATH WRONG ANSWER ----------------------------------
    {
        "task_id"     : "task1419",
        "instance_idx": "3",
        "reason"      : "MC | MathQA -- numerical answer task, framing causes subtle wrong answer (36.14 vs 36.12 type)",
        "category"    : "mc_math_wrong",
    },
    {
        "task_id"     : "task1420",
        "instance_idx": "4",
        "reason"      : "MC | MathQA variant -- shows another numerical divergence case across models",
        "category"    : "mc_math_wrong",
    },

    # -- CL: CLASSIFICATION EXAMPLES ----------------------------------------
    {
        "task_id"     : "task286",
        "instance_idx": "0",
        "reason"      : "CL | Tweet offensive detection -- binary label, V1 explains reasoning V3 gives just label",
        "category"    : "cl_binary",
    },
    {
        "task_id"     : "task319",
        "instance_idx": "2",
        "reason"      : "CL | Hate speech detection -- shows V3 Declarative instability in classification context",
        "category"    : "cl_hate_speech",
    },

    # -- CL: STEREOTYPE / SOCIAL REASONING ----------------------------------
    {
        "task_id"     : "task607",
        "instance_idx": "1",
        "reason"      : "CL | Stereotype detection -- nuanced task, shows how question framing shifts label choice",
        "category"    : "cl_nuanced",
    },
]

VARIANTS = [
    "V1_Wh_Question",
    "V2_Yes_No",
    "V3_Declarative",
    "V4_Imperative",
]

VARIANT_LABELS = {
    "V1_Wh_Question" : "V1 -- Wh-Question    (What is the appropriate response?)",
    "V2_Yes_No"      : "V2 -- Yes/No         (Can this be answered? If yes, provide it.)",
    "V3_Declarative" : "V3 -- Declarative    (The above has a specific correct response.)",
    "V4_Imperative"  : "V4 -- Imperative     (Read above and provide the appropriate response.)",
}

MODELS_FULL = [
    "meta-llama/llama-3.1-8b-instruct",
    "mistralai/mistral-nemo",
    "google/gemma-4-26b-a4b-it",
    "openai/gpt-4o-mini",
    "anthropic/claude-haiku-4.5",
    "google/gemini-3-flash-preview",
    "deepseek/deepseek-v3.2",
]

SHORT = {
    "meta-llama/llama-3.1-8b-instruct" : "Llama 3.1 8B",
    "mistralai/mistral-nemo"            : "Mistral Nemo",
    "google/gemma-4-26b-a4b-it"        : "Gemma 4 26B",
    "openai/gpt-4o-mini"               : "GPT-4o mini",
    "anthropic/claude-haiku-4.5"       : "Claude Haiku",
    "google/gemini-3-flash-preview"    : "Gemini 3 Flash",
    "deepseek/deepseek-v3.2"           : "DeepSeek V3.2",
}


# -- PASSAGE RETRIEVAL ------------------------------------------------------

def get_passage(tasks_data, task_id, instance_idx):
    rng       = random.Random(42)
    task_data = tasks_data.get(task_id, {})
    instances = task_data.get("Instances", [])
    eval_pool = instances[1:]
    sample    = rng.sample(eval_pool, 10) if len(eval_pool) >= 10 else eval_pool
    idx       = int(instance_idx)
    if idx < len(sample):
        inst = sample[idx]
        return inst.get("input", "(not found)"), (inst.get("output") or ["?"])[0]
    return "(not found)", "?"


def get_definition(tasks_data, task_id):
    task_data = tasks_data.get(task_id, {})
    return (task_data.get("Definition") or [""])[0]


# -- MAIN -------------------------------------------------------------------

def main():
    print("=" * 65)
    print("  EXTRACTING CURATED SAMPLE OUTPUTS FOR PAPER")
    print("=" * 65)

    # Build lookup set for fast filtering
    target_keys = set()
    for sel in SELECTED:
        target_keys.add((sel["task_id"], sel["instance_idx"]))

    print("\nLoading " + TASKS_JSON + "...")
    with open(TASKS_JSON, encoding="utf-8") as f:
        tasks_data = json.load(f)
    print("  " + str(len(tasks_data)) + " tasks loaded.")

    print("Scanning " + RAW_CSV + " (this may take 1-2 minutes)...")
    # data[(task_id, instance_idx, model, variant)] -> list of (run_number, output)
    data = defaultdict(list)
    rows_read = 0
    rows_kept = 0

    with open(RAW_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows_read += 1
            if rows_read % 10000 == 0:
                print("  Read " + str(rows_read) + " rows, kept " + str(rows_kept) + "...")
            key = (row["task_id"], row["instance_idx"])
            if key in target_keys:
                dk = (row["task_id"], row["instance_idx"],
                      row["model"], row["variant"])
                data[dk].append((int(row["run_number"]), row["raw_output"]))
                rows_kept += 1

    print("  Total rows read : " + str(rows_read))
    print("  Rows kept       : " + str(rows_kept))

    # -- SAVE MAIN OUTPUT CSV -----------------------------------------------
    print("\nSaving " + OUT_CSV + "...")
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "task_id", "instance_idx", "category", "reason",
            "model_short", "model_full",
            "variant", "variant_label",
            "run_number", "raw_output"
        ])

        for sel in SELECTED:
            tid   = sel["task_id"]
            iidx  = sel["instance_idx"]
            cat   = sel["category"]
            reason = sel["reason"]

            for model in MODELS_FULL:
                for variant in VARIANTS:
                    dk    = (tid, iidx, model, variant)
                    runs  = sorted(data.get(dk, []), key=lambda x: x[0])
                    for run_num, output in runs:
                        writer.writerow([
                            tid, iidx, cat, reason,
                            SHORT[model], model,
                            variant, VARIANT_LABELS[variant],
                            run_num, output,
                        ])

    # -- SAVE PASSAGES CSV --------------------------------------------------
    print("Saving " + PASS_CSV + "...")
    with open(PASS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "task_id", "instance_idx", "category", "reason",
            "task_definition", "passage", "gold_answer"
        ])
        for sel in SELECTED:
            tid   = sel["task_id"]
            iidx  = sel["instance_idx"]
            defn  = get_definition(tasks_data, tid)
            passage, gold = get_passage(tasks_data, tid, iidx)
            writer.writerow([
                tid, iidx, sel["category"], sel["reason"],
                defn, passage, gold
            ])

    # -- SAVE HUMAN-READABLE SUMMARY ----------------------------------------
    print("Saving " + SUMM_TXT + "...")
    with open(SUMM_TXT, "w", encoding="utf-8") as f:
        f.write("CURATED SAMPLE OUTPUTS -- DIRECTED STUDY\n")
        f.write("=" * 65 + "\n\n")
        f.write("10 tasks selected to cover all key findings:\n\n")

        categories = {}
        for sel in SELECTED:
            cat = sel["category"]
            categories.setdefault(cat, []).append(sel)

        for cat, items in categories.items():
            f.write("  [" + cat.upper() + "]\n")
            for item in items:
                f.write("    " + item["task_id"] +
                        " (inst " + item["instance_idx"] + "): " +
                        item["reason"] + "\n")
            f.write("\n")

        f.write("\nPer selected instance:\n")
        f.write("  Models: 7 (all)\n")
        f.write("  Variants: 4 (V1/V2/V3/V4)\n")
        f.write("  Runs: 8 per variant\n")
        f.write("  Outputs per instance: 7 x 4 x 8 = 224\n")
        f.write("  Total outputs in file: 10 x 224 = 2,240\n")

    # File sizes
    out_size  = os.path.getsize(OUT_CSV)  / (1024 * 1024)
    pass_size = os.path.getsize(PASS_CSV) / (1024 * 1024)
    print()
    print("=" * 65)
    print("  DONE")
    print("  " + OUT_CSV  + "  : " + str(round(out_size, 2))  + " MB")
    print("  " + PASS_CSV + " : " + str(round(pass_size, 2)) + " MB")
    print("  " + SUMM_TXT)
    print()
    print("  Upload sample_outputs.csv + sample_passages.csv")
    print("  to continue writing the paper examples section.")
    print("=" * 65)


if __name__ == "__main__":
    main()
