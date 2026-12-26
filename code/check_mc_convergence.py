# -*- coding: utf-8 -*-
"""
check_mc_convergence.py
------------------------
Checks results_raw.csv for multiple-choice task instances where
all 4 question variants converge on the same letter answer.

A "convergence" instance is one where:
  - The output is dominated by a single letter (a, b, c, d, etc.)
  - All 4 variants (V1/V2/V3/V4) pick the same letter
  - This means divergence scores are inflated for that instance

Run:
  python check_mc_convergence.py

Output:
  - Summary counts printed to terminal
  - mc_convergence_report.csv saved with per-instance details
"""

import csv
import re
from collections import Counter, defaultdict

RAW_CSV    = "results_raw.csv"
OUTPUT_CSV = "mc_convergence_report.csv"

MC_TASKS = {
    "task065","task069","task070","task190","task213","task214",
    "task220","task296","task297","task385","task580","task1297",
    "task1387","task1419","task1420","task1421","task1423",
    "task1612","task1678"
}

VARIANTS = ["V1_Wh_Question","V2_Yes_No","V3_Declarative","V4_Imperative"]


# -- Extract the dominant letter from a model output ---------------------------

def extract_letter(text):
    """
    Try to identify the single letter answer in the output.
    Returns the letter (lowercase) if found, else None.

    Handles formats like:
      "b"
      "b."
      "(b)"
      "b. They would then..."
      "The answer is b."
      "Option b is correct"
      "**b**"
      "Answer: b"
    """
    text = text.strip().lower()

    # Remove markdown bold
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)

    # Pattern 1: output starts with just a letter or letter+period
    m = re.match(r"^([a-e])[\.\):]?\s", text)
    if m:
        return m.group(1)

    # Pattern 2: "(b)" at start
    m = re.match(r"^\(([a-e])\)", text)
    if m:
        return m.group(1)

    # Pattern 3: "the answer is b" or "answer: b"
    m = re.search(r"(?:answer|choice|option|correct)[:\s]+(?:is\s+)?[\(\[]?([a-e])[\)\.]?", text)
    if m:
        return m.group(1)

    # Pattern 4: single letter alone in short output
    if len(text.strip()) <= 3:
        m = re.match(r"^[\(\[]?([a-e])[\)\.\]:]?$", text.strip())
        if m:
            return m.group(1)

    # Pattern 5: letter appears very early and prominently
    m = re.search(r"\b([a-e])\b", text[:30])
    if m:
        return m.group(1)

    return None


def dominant_letter(outputs):
    """
    Given a list of outputs (e.g. 8 runs of the same variant),
    return the most common extracted letter and its frequency.
    """
    letters = [extract_letter(o) for o in outputs if not o.startswith("[ERROR")]
    letters = [l for l in letters if l]
    if not letters:
        return None, 0
    most_common = Counter(letters).most_common(1)[0]
    return most_common[0], most_common[1] / len(outputs)


# -- MAIN ----------------------------------------------------------------------

def main():
    print("Loading " + RAW_CSV + "...")
    rows = []
    with open(RAW_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["task_id"] in MC_TASKS:
                rows.append(row)
    print(f"  MC rows loaded: {len(rows):,}")

    # Group: data[model][task_id][inst_idx][variant] = [outputs]
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for r in rows:
        data[r["model"]][r["task_id"]][r["instance_idx"]][r["variant"]].append(r["raw_output"])

    models = sorted(data.keys())
    report_rows = []

    total_instances   = 0
    full_converge     = 0   # all 4 variants same letter
    partial_converge  = 0   # 2-3 variants same letter
    no_letter         = 0   # couldn't extract letter at all

    print("\nAnalyzing convergence...\n")

    for model in models:
        m_short = model.split("/")[-1]
        m_full_conv = 0
        m_total     = 0

        for task_id in sorted(data[model].keys()):
            for inst_idx in sorted(data[model][task_id].keys()):
                inst = data[model][task_id][inst_idx]
                if not all(v in inst for v in VARIANTS):
                    continue

                total_instances += 1
                m_total         += 1

                # Get dominant letter per variant
                variant_letters = {}
                variant_freqs   = {}
                for variant in VARIANTS:
                    letter, freq = dominant_letter(inst[variant])
                    variant_letters[variant] = letter
                    variant_freqs[variant]   = round(freq, 2)

                letters_found = [l for l in variant_letters.values() if l]

                if len(letters_found) < 2:
                    no_letter += 1
                    convergence_type = "no_letter_detected"
                else:
                    unique_letters = set(letters_found)
                    all_same = len(unique_letters) == 1 and len(letters_found) == 4

                    if all_same:
                        full_converge  += 1
                        m_full_conv    += 1
                        convergence_type = "FULL_CONVERGENCE"
                    elif len(unique_letters) == 1:
                        partial_converge += 1
                        convergence_type = "partial_convergence"
                    else:
                        convergence_type = "divergent_letters"

                report_rows.append({
                    "model"           : m_short,
                    "task_id"         : task_id,
                    "instance_idx"    : inst_idx,
                    "convergence_type": convergence_type,
                    "V1_letter"       : variant_letters.get("V1_Wh_Question", "?"),
                    "V1_freq"         : variant_freqs.get("V1_Wh_Question", 0),
                    "V2_letter"       : variant_letters.get("V2_Yes_No", "?"),
                    "V2_freq"         : variant_freqs.get("V2_Yes_No", 0),
                    "V3_letter"       : variant_letters.get("V3_Declarative", "?"),
                    "V3_freq"         : variant_freqs.get("V3_Declarative", 0),
                    "V4_letter"       : variant_letters.get("V4_Imperative", "?"),
                    "V4_freq"         : variant_freqs.get("V4_Imperative", 0),
                    "all_same_letter" : "YES" if convergence_type == "FULL_CONVERGENCE" else "NO",
                })

        pct = round(m_full_conv / m_total * 100, 1) if m_total else 0
        print(f"  {m_short:30s}: {m_full_conv:3d}/{m_total} fully converged ({pct}%)")

    # Save report
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=report_rows[0].keys())
        writer.writeheader()
        writer.writerows(report_rows)

    # Summary
    print("\n" + "="*65)
    print("  OVERALL CONVERGENCE SUMMARY (MC tasks only)")
    print("="*65)
    print(f"  Total MC instances analyzed : {total_instances:,}")
    print(f"  Full convergence (all 4 same): {full_converge:,}  ({round(full_converge/total_instances*100,1)}%)")
    print(f"  Partial convergence (2-3 same): {partial_converge:,}  ({round(partial_converge/total_instances*100,1)}%)")
    print(f"  No letter detected           : {no_letter:,}  ({round(no_letter/total_instances*100,1)}%)")
    print(f"  Truly divergent letters      : {total_instances-full_converge-partial_converge-no_letter:,}")
    print()

    # Most converging tasks
    task_conv = Counter(r["task_id"] for r in report_rows if r["all_same_letter"]=="YES")
    print("  Top tasks with highest convergence:")
    for task, count in task_conv.most_common(10):
        total_for_task = sum(1 for r in report_rows if r["task_id"]==task) // len(models)
        print(f"    {task}: {count} fully converged instances")

    print(f"\n  Full report saved to: {OUTPUT_CSV}")
    print("="*65)


if __name__ == "__main__":
    main()
