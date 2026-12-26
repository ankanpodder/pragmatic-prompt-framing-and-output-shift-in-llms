# -*- coding: utf-8 -*-
"""
check_convergence.py
---------------------
Checks results_raw.csv for instances where all 4 question variants
converge on the same short answer (letter for MC, label for CL).

Set TASK_TYPE below to switch between MC and Classification.

Run:
  python check_convergence.py

Outputs:
  mc_convergence_report.csv   (when TASK_TYPE = "mc")
  cl_convergence_report.csv   (when TASK_TYPE = "cl")
"""

import csv
from collections import Counter, defaultdict
from extraction_utils import (
    extract_letter, dominant_letter,
    extract_label,  dominant_label
)

RAW_CSV = "results_raw.csv"

# ============================================================
# SETTINGS
# ============================================================
TASK_TYPE = "cl"
# Options: "mc"  or  "cl"
# ============================================================

MC_TASKS = {
    "task065","task069","task070","task190","task213","task214",
    "task220","task296","task297","task385","task580","task1297",
    "task1387","task1419","task1420","task1421","task1423",
    "task1612","task1678"
}

CL_TASKS = {
    "task050","task114","task133","task155","task158","task161",
    "task162","task163","task279","task280","task286","task316",
    "task317","task319","task320","task322","task323","task325",
    "task326","task327","task328","task335","task337","task607",
    "task608","task609","task904","task905","task1186","task1283",
    "task1284","task1347","task1502","task1724"
}

VARIANTS = ["V1_Wh_Question","V2_Yes_No","V3_Declarative","V4_Imperative"]


def main():
    if TASK_TYPE == "mc":
        target_tasks = MC_TASKS
        output_csv   = "mc_convergence_report.csv"
        get_ans      = dominant_letter
        type_label   = "MULTIPLE-CHOICE (19 tasks)"
    else:
        target_tasks = CL_TASKS
        output_csv   = "cl_convergence_report.csv"
        get_ans      = dominant_label
        type_label   = "CLASSIFICATION (34 tasks)"

    print(f"Loading {RAW_CSV} -- {type_label}...")
    rows = []
    with open(RAW_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["task_id"] in target_tasks:
                rows.append(row)
    print(f"  Rows loaded: {len(rows):,}")

    data = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["model"], r["task_id"], r["instance_idx"])
        data[key][r["variant"]].append(r["raw_output"])

    models = sorted(set(r["model"] for r in rows))
    report_rows = []
    total = full_conv = partial = no_ans = 0

    print("\nAnalyzing convergence per model...\n")

    for model in models:
        m_short = model.split("/")[-1]
        m_full  = 0
        m_total = 0

        for (mdl, task_id, inst_idx), variants in data.items():
            if mdl != model:
                continue
            if not all(v in variants for v in VARIANTS):
                continue

            total   += 1
            m_total += 1

            ans   = {}
            freqs = {}
            for v in VARIANTS:
                a, f = get_ans(variants[v])
                ans[v]   = a
                freqs[v] = round(f, 2)

            found  = [a for a in ans.values() if a]
            unique = set(found)

            if len(found) < 2:
                no_ans   += 1
                conv_type = "no_answer_detected"
            elif len(unique) == 1 and len(found) == 4:
                full_conv += 1
                m_full    += 1
                conv_type  = "FULL_CONVERGENCE"
            elif len(unique) == 1:
                partial   += 1
                conv_type  = "partial_convergence"
            else:
                conv_type  = "divergent_answers"

            report_rows.append({
                "model"           : m_short,
                "task_id"         : task_id,
                "instance_idx"    : inst_idx,
                "convergence_type": conv_type,
                "V1_answer"       : ans.get("V1_Wh_Question","?"),
                "V1_freq"         : freqs.get("V1_Wh_Question",0),
                "V2_answer"       : ans.get("V2_Yes_No","?"),
                "V2_freq"         : freqs.get("V2_Yes_No",0),
                "V3_answer"       : ans.get("V3_Declarative","?"),
                "V3_freq"         : freqs.get("V3_Declarative",0),
                "V4_answer"       : ans.get("V4_Imperative","?"),
                "V4_freq"         : freqs.get("V4_Imperative",0),
                "all_same_answer" : "YES" if conv_type == "FULL_CONVERGENCE" else "NO",
            })

        pct = round(m_full/m_total*100,1) if m_total else 0
        print(f"  {m_short:35s}: {m_full:3d}/{m_total} fully converged ({pct}%)")

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=report_rows[0].keys())
        writer.writeheader()
        writer.writerows(report_rows)

    others = total - full_conv - partial - no_ans
    print(f"\n{'='*60}")
    print(f"  CONVERGENCE SUMMARY -- {type_label}")
    print(f"{'='*60}")
    print(f"  Total instances       : {total:,}")
    print(f"  Full convergence      : {full_conv:,}  ({round(full_conv/total*100,1)}%)")
    print(f"  Partial convergence   : {partial:,}  ({round(partial/total*100,1)}%)")
    print(f"  Divergent answers     : {others:,}  ({round(others/total*100,1)}%)")
    print(f"  No answer detected    : {no_ans:,}  ({round(no_ans/total*100,1)}%)")

    task_conv = Counter(r["task_id"] for r in report_rows if r["all_same_answer"]=="YES")
    print(f"\n  Top tasks by convergence:")
    for task, count in task_conv.most_common(8):
        task_total = sum(1 for r in report_rows if r["task_id"]==task)
        print(f"    {task}: {count}/{task_total}  ({round(count/task_total*100,1)}%)")

    print(f"\n  Saved to: {output_csv}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
