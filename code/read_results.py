# -*- coding: utf-8 -*-
"""
read_results.py
----------------
Browse outputs from results_raw.csv alongside the original passage
from all_53_tasks_raw.json.

For each instance shows:
  - Original task definition (instruction)
  - Original input passage from the dataset
  - All 8 repeat outputs for ONE selected question type
  - OR all 4 question types one at a time

Run:
  python read_results.py
"""

import csv
import json
import random

RAW_CSV       = "results_raw.csv"
TASKS_JSON    = "all_53_tasks_raw.json"

MULTIPLE_CHOICE = {
    "task065","task069","task070","task190","task213","task214","task220",
    "task296","task297","task385","task580","task1297","task1387","task1419",
    "task1420","task1421","task1423","task1612","task1678"
}

VARIANT_LABELS = {
    "V1_Wh_Question" : "V1 -- Wh-Question     : What is the appropriate response?",
    "V2_Yes_No"      : "V2 -- Yes/No Question : Can this be answered? If yes, provide it.",
    "V3_Declarative" : "V3 -- Declarative     : The above has a specific correct response.",
    "V4_Imperative"  : "V4 -- Imperative      : Read above and provide the response.",
}

VARIANT_ORDER = ["V1_Wh_Question", "V2_Yes_No", "V3_Declarative", "V4_Imperative"]

MODEL_SHORT = {
    "meta-llama/llama-3.1-8b-instruct" : "Llama 3.1 8B",
    "mistralai/mistral-nemo"            : "Mistral Nemo 12B",
    "google/gemma-4-26b-a4b-it"        : "Gemma 4 26B A4B",
}

def get_task_type(task_id):
    return "multiple_choice" if task_id in MULTIPLE_CHOICE else "classification"

def short_model(model):
    return MODEL_SHORT.get(model, model.split("/")[-1])


# -- LOAD DATA -----------------------------------------------------------------

def load_csv():
    rows = []
    with open(RAW_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["task_type"] = get_task_type(row["task_id"])
            rows.append(row)
    return rows


def load_tasks():
    with open(TASKS_JSON, encoding="utf-8") as f:
        return json.load(f)


def get_original_passage(tasks_data, task_id, instance_idx):
    """
    Return the original passage/input for a given task and instance index.
    instance_idx in results_raw.csv is the position in the random sample,
    so we retrieve using the same seed=42 sampling used in collect_data.py.
    """
    import random as rnd
    task_data = tasks_data.get(task_id, {})
    instances = task_data.get("Instances", [])
    eval_pool = instances[1:]   # skip index 0 (one-shot demo)
    if len(eval_pool) < 10:
        sample = eval_pool
    else:
        rng = rnd.Random(42)
        sample = rng.sample(eval_pool, 10)

    idx = int(instance_idx)
    if idx < len(sample):
        inst = sample[idx]
        return inst.get("input", "(not found)"), (inst.get("output") or ["?"])[0]
    return "(not found)", "?"


def get_definition(tasks_data, task_id):
    task_data = tasks_data.get(task_id, {})
    defn = (task_data.get("Definition") or [""])[0]
    return defn


# -- DISPLAY -------------------------------------------------------------------

def divider(char="-", width=70):
    print("  " + char * width)

def header(text, char="=", width=70):
    print()
    print("  " + char * width)
    print("  " + text)
    print("  " + char * width)


def show_all_8_outputs(task_id, inst_idx, variant, inst_rows,
                       model_label, passage, gold, definition):
    """Show the original passage + all 8 outputs for one variant."""
    header(f"Task: {task_id}  ({get_task_type(task_id).upper()})")
    print(f"  Model   : {model_label}")
    print(f"  Instance: {inst_idx}")
    print()

    print("  TASK DEFINITION (instruction):")
    divider()
    # wrap definition at 70 chars
    words = definition.split()
    line = "  "
    for word in words:
        if len(line) + len(word) + 1 > 72:
            print(line)
            line = "  " + word
        else:
            line += (" " if line.strip() else "") + word
    if line.strip():
        print(line)
    print()

    print("  ORIGINAL PASSAGE / INPUT (from all_53_tasks_raw.json):")
    divider()
    for line in passage.splitlines():
        print("  " + line)
    print()
    print(f"  Gold answer: {gold}")
    print()

    print(f"  QUESTION TYPE USED: {VARIANT_LABELS[variant]}")
    print()
    print("  ALL 8 REPEAT OUTPUTS:")
    divider()

    v_rows = sorted(
        [r for r in inst_rows if r["variant"] == variant],
        key=lambda r: int(r["run_number"])
    )

    for r in v_rows:
        run = r["run_number"]
        print()
        print(f"  -- Run {run} --")
        for line in r["raw_output"].splitlines():
            print("  " + line)

    print()


def show_all_4_variants_run1(task_id, inst_idx, inst_rows,
                              model_label, passage, gold, definition):
    """Show the original passage + run 1 output for each of the 4 variants."""
    header(f"Task: {task_id}  ({get_task_type(task_id).upper()})")
    print(f"  Model   : {model_label}")
    print(f"  Instance: {inst_idx}")
    print()

    print("  TASK DEFINITION:")
    divider()
    words = definition.split()
    line = "  "
    for word in words:
        if len(line) + len(word) + 1 > 72:
            print(line)
            line = "  " + word
        else:
            line += (" " if line.strip() else "") + word
    if line.strip():
        print(line)
    print()

    print("  ORIGINAL PASSAGE / INPUT:")
    divider()
    for line in passage.splitlines():
        print("  " + line)
    print()
    print(f"  Gold answer: {gold}")
    print()

    print("  ALL 4 QUESTION TYPES (run 1 only):")
    divider()

    for variant in VARIANT_ORDER:
        v_rows = [r for r in inst_rows if r["variant"] == variant
                  and r["run_number"] == "1"]
        print()
        print(f"  {VARIANT_LABELS[variant]}")
        if v_rows:
            for line in v_rows[0]["raw_output"].splitlines():
                print("  " + line)
        else:
            print("  (no data)")

    print()


# -- MENUS ---------------------------------------------------------------------

def pick_model(rows):
    models_found = sorted(set(r["model"] for r in rows))
    print()
    print("  Select model:")
    for i, m in enumerate(models_found, 1):
        print(f"  {i} = {short_model(m)}")
    choice = input("  Enter choice (1/2/3): ").strip()
    try:
        idx = int(choice) - 1
        selected = models_found[idx]
        return [r for r in rows if r["model"] == selected], short_model(selected)
    except (ValueError, IndexError):
        print("  Invalid -- using first model.")
        selected = models_found[0]
        return [r for r in rows if r["model"] == selected], short_model(selected)


def pick_variant():
    print()
    print("  Select question type to show all 8 outputs:")
    for i, v in enumerate(VARIANT_ORDER, 1):
        print(f"  {i} = {VARIANT_LABELS[v]}")
    choice = input("  Enter choice (1/2/3/4): ").strip()
    try:
        return VARIANT_ORDER[int(choice) - 1]
    except (ValueError, IndexError):
        return VARIANT_ORDER[0]


def pick_view_mode():
    print()
    print("  What do you want to see?")
    print("  1 = All 8 outputs of ONE question type (e.g. all 8 Wh-Question runs)")
    print("  2 = All 4 question types side by side (run 1 only)")
    choice = input("  Enter choice (1/2): ").strip()
    return choice


def browse(rows, tasks_data):
    filtered, model_label = pick_model(rows)
    if not filtered:
        print("  No data.")
        return

    view_mode = pick_view_mode()
    variant   = pick_variant() if view_mode == "1" else None

    # Group by (task_id, instance_idx)
    instances = {}
    for r in filtered:
        key = (r["task_id"], r["instance_idx"])
        instances.setdefault(key, []).append(r)

    keys = list(instances.keys())
    random.shuffle(keys)
    shown = 0

    for key in keys:
        task_id, inst_idx = key
        inst_rows = instances[key]

        variants_present = set(r["variant"] for r in inst_rows)
        if not all(v in variants_present for v in VARIANT_ORDER):
            continue

        passage, gold = get_original_passage(tasks_data, task_id, inst_idx)
        definition    = get_definition(tasks_data, task_id)

        if view_mode == "1":
            show_all_8_outputs(task_id, inst_idx, variant,
                               inst_rows, model_label, passage, gold, definition)
        else:
            show_all_4_variants_run1(task_id, inst_idx, inst_rows,
                                     model_label, passage, gold, definition)

        shown += 1
        cont = input("  Press Enter for next instance, q to go back: ").strip().lower()
        if cont == "q":
            break
        if shown >= 30:
            print("  Reached 30 instances. Returning to menu.")
            break


def browse_task(rows, tasks_data):
    task_id   = input("  Enter task ID (e.g. task213): ").strip()
    task_rows = [r for r in rows if r["task_id"] == task_id]
    if not task_rows:
        print(f"  No rows found for {task_id}.")
        return
    print(f"  Found {len(task_rows)} rows for {task_id} ({get_task_type(task_id).upper()})")

    filtered, model_label = pick_model(task_rows)
    view_mode = pick_view_mode()
    variant   = pick_variant() if view_mode == "1" else None

    instances = {}
    for r in filtered:
        instances.setdefault(r["instance_idx"], []).append(r)

    for inst_idx in sorted(instances.keys()):
        inst_rows = instances[inst_idx]
        passage, gold = get_original_passage(tasks_data, task_id, inst_idx)
        definition    = get_definition(tasks_data, task_id)

        if view_mode == "1":
            show_all_8_outputs(task_id, inst_idx, variant,
                               inst_rows, model_label, passage, gold, definition)
        else:
            show_all_4_variants_run1(task_id, inst_idx, inst_rows,
                                     model_label, passage, gold, definition)

        cont = input("  Press Enter for next, q to go back: ").strip().lower()
        if cont == "q":
            break


# -- MAIN ----------------------------------------------------------------------

def main():
    print("Loading " + RAW_CSV + "...")
    rows = load_csv()
    mc_rows = [r for r in rows if r["task_type"] == "multiple_choice"]
    cl_rows = [r for r in rows if r["task_type"] == "classification"]
    print(f"  Total: {len(rows):,}  |  MC: {len(mc_rows):,}  |  CL: {len(cl_rows):,}")

    print("Loading " + TASKS_JSON + "...")
    tasks_data = load_tasks()
    print(f"  Loaded {len(tasks_data)} tasks.")

    while True:
        print()
        print("  What would you like to read?")
        print("  1 = Multiple-choice tasks")
        print("  2 = Classification tasks")
        print("  3 = Browse specific task ID")
        print("  q = Quit")
        print()
        choice = input("  Enter choice: ").strip().lower()

        if choice == "q":
            print("  Bye.")
            break
        elif choice == "1":
            browse(mc_rows, tasks_data)
        elif choice == "2":
            browse(cl_rows, tasks_data)
        elif choice == "3":
            browse_task(rows, tasks_data)
        else:
            print("  Invalid choice.")


if __name__ == "__main__":
    main()
