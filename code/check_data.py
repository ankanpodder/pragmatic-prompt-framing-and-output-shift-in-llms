# -*- coding: utf-8 -*-
"""
check_data.py
--------------
STEP 1 -- Verify your collected data before analysis.

Checks:
  - Total rows collected
  - Rows per model / task / variant / run
  - How many errors occurred
  - Whether the expected 16,960 rows are all present
  - Flags any missing combinations

Run:
  python check_data.py
"""

import csv
import os
from collections import Counter, defaultdict

from config import (
    MODEL_TO_RUN, ALL_TASK_IDS,
    N_INSTANCES, RUNS_PER_VARIANT, RAW_OUTPUT_CSV
)

VARIANTS = ["V1_Wh_Question", "V2_Yes_No", "V3_Declarative", "V4_Imperative"]


def main():
    print("=" * 65)
    print("  DATA VERIFICATION")
    print("=" * 65)

    if not os.path.exists(RAW_OUTPUT_CSV):
        print("  ERROR: " + RAW_OUTPUT_CSV + " not found.")
        return

    file_size_mb = os.path.getsize(RAW_OUTPUT_CSV) / (1024 * 1024)
    print("  File: " + RAW_OUTPUT_CSV + "  (" + str(round(file_size_mb, 1)) + " MB)")

    # Load all rows
    rows = []
    with open(RAW_OUTPUT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    print("  Total rows: " + str(len(rows)))
    print()

    # Per model
    by_model = Counter(r["model"] for r in rows)
    print("  Rows per model:")
    for model, count in sorted(by_model.items()):
        expected = len(ALL_TASK_IDS) * N_INSTANCES * 4 * RUNS_PER_VARIANT
        status = "OK" if count == expected else "INCOMPLETE (expected " + str(expected) + ")"
        short_name = model.split("/")[-1]
        print("    " + short_name + ": " + str(count) + " -- " + status)
    print()

    # Per variant (for the current model only)
    model_rows = [r for r in rows if r["model"] == MODEL_TO_RUN]
    by_variant = Counter(r["variant"] for r in model_rows)
    print("  Rows per variant (" + MODEL_TO_RUN.split("/")[-1] + "):")
    expected_per_variant = len(ALL_TASK_IDS) * N_INSTANCES * RUNS_PER_VARIANT
    for variant in VARIANTS:
        count  = by_variant.get(variant, 0)
        status = "OK" if count == expected_per_variant else "INCOMPLETE"
        print("    " + variant + ": " + str(count) + " -- " + status)
    print()

    # Tasks covered
    tasks_found = set(r["task_id"] for r in model_rows)
    missing_tasks = set(ALL_TASK_IDS) - tasks_found
    print("  Tasks covered: " + str(len(tasks_found)) + " / " + str(len(ALL_TASK_IDS)))
    if missing_tasks:
        print("  MISSING tasks: " + str(sorted(missing_tasks)))
    else:
        print("  All 53 tasks present.")
    print()

    # Errors
    errors = [r for r in model_rows if r.get("raw_output", "").startswith("[ERROR")]
    print("  Errors: " + str(len(errors)) + " / " + str(len(model_rows)))
    if errors:
        error_types = Counter(r["raw_output"][:40] for r in errors)
        print("  Error breakdown:")
        for err, count in error_types.most_common(5):
            print("    " + err + " -- x" + str(count))
    print()

    # Check for empty outputs
    empty = [r for r in model_rows if not r.get("raw_output", "").strip()]
    print("  Empty outputs: " + str(len(empty)))

    # Output length stats
    lengths = [len(r.get("raw_output", "")) for r in model_rows
               if not r.get("raw_output", "").startswith("[ERROR")]
    if lengths:
        print("  Output length (chars): "
              "min=" + str(min(lengths)) +
              "  avg=" + str(round(sum(lengths) / len(lengths))) +
              "  max=" + str(max(lengths)))

    print()
    print("=" * 65)
    total_expected = len(ALL_TASK_IDS) * N_INSTANCES * 4 * RUNS_PER_VARIANT
    if len(model_rows) >= total_expected * 0.99:
        print("  RESULT: Data looks complete. Ready for analysis.")
    else:
        pct = round(len(model_rows) / total_expected * 100, 1)
        print("  RESULT: Data is " + str(pct) + "% complete. Run collect_data.py to finish.")
    print("=" * 65)


if __name__ == "__main__":
    main()
