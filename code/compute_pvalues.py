# -*- coding: utf-8 -*-
"""
compute_pvalues.py
-------------------
Computes p-values for all key comparisons in the directed study.

WHAT THIS DOES:
  Loads per-instance stability and divergence scores and runs
  statistical tests to confirm whether observed differences are
  real (not random luck).

TESTS RUN:
  1. Within-variant stability  -- Wilcoxon signed-rank (paired)
     "Is V3 Declarative significantly less stable than V1 Wh-Question?"

  2. Cross-model stability     -- Mann-Whitney U (unpaired)
     "Is Llama significantly less stable than Claude Haiku?"

  3. Open vs Closed            -- Mann-Whitney U on pooled groups
     "Are closed models significantly more stable than open models?"

  4. Divergence pair tests     -- Wilcoxon signed-rank (paired)
     "Is the V2-vs-V3 divergence significantly larger than V3-vs-V4?"

CORRECTION:
  Benjamini-Hochberg FDR correction applied across all tests at alpha=0.05.
  This prevents false positives when running many tests simultaneously.

FILES NEEDED (same folder):
  results_stability.csv
  results_divergence.csv

OUTPUT:
  pvalue_results.csv    -- all 730 tests with p-values and significance

Run:
  python compute_pvalues.py
"""

import csv
import numpy as np
from scipy import stats
from itertools import combinations
from collections import defaultdict

STABILITY_CSV  = "results_stability.csv"
DIVERGENCE_CSV = "results_divergence.csv"
OUTPUT_CSV     = "pvalue_results.csv"
ALPHA          = 0.05

# -- MODEL DEFINITIONS ---------------------------------------------------------

MODELS = [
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

OPEN   = ["meta-llama/llama-3.1-8b-instruct",
          "mistralai/mistral-nemo",
          "google/gemma-4-26b-a4b-it"]

CLOSED = ["openai/gpt-4o-mini",
          "anthropic/claude-haiku-4.5",
          "google/gemini-3-flash-preview",
          "deepseek/deepseek-v3.2"]

VARIANTS = ["V1_Wh_Question", "V2_Yes_No", "V3_Declarative", "V4_Imperative"]
METRICS  = ["cosine", "bertscore", "rouge_l", "jaccard"]

DIV_PAIRS = [
    "V1_Wh_Question_vs_V2_Yes_No",
    "V1_Wh_Question_vs_V3_Declarative",
    "V1_Wh_Question_vs_V4_Imperative",
    "V2_Yes_No_vs_V3_Declarative",
    "V2_Yes_No_vs_V4_Imperative",
    "V3_Declarative_vs_V4_Imperative",
]


# -- LOAD DATA -----------------------------------------------------------------

def load_stability():
    """Load per-instance stability scores grouped by model."""
    data = defaultdict(list)
    with open(STABILITY_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            model = row["model"]
            for variant in VARIANTS:
                for metric in METRICS:
                    col = variant + "_" + metric + "_stability"
                    if col in row and row[col]:
                        try:
                            data[(model, variant, metric)].append(float(row[col]))
                        except ValueError:
                            pass
    return data


def load_divergence():
    """Load per-instance divergence scores grouped by model."""
    data = defaultdict(list)
    with open(DIVERGENCE_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            model = row["model"]
            for pair in DIV_PAIRS:
                for metric in ["cosine", "jaccard"]:
                    col = pair + "_" + metric
                    if col in row and row[col]:
                        try:
                            data[(model, pair, metric)].append(float(row[col]))
                        except ValueError:
                            pass
    return data


# -- STATISTICAL TESTS ---------------------------------------------------------

def wilcoxon_test(a, b):
    """Paired Wilcoxon signed-rank test. Returns (statistic, p_value)."""
    a = np.array(a)
    b = np.array(b)
    min_len = min(len(a), len(b))
    a = a[:min_len]
    b = b[:min_len]
    if len(a) < 10:
        return None, None
    try:
        stat, p = stats.wilcoxon(a, b, alternative="two-sided")
        return stat, p
    except Exception:
        return None, None


def mannwhitney_test(a, b):
    """Unpaired Mann-Whitney U test. Returns (statistic, p_value)."""
    if len(a) < 10 or len(b) < 10:
        return None, None
    try:
        stat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        return stat, p
    except Exception:
        return None, None


# -- BENJAMINI-HOCHBERG FDR CORRECTION -----------------------------------------

def bh_correction(all_tests):
    """
    Apply Benjamini-Hochberg FDR correction.

    For each test, BH threshold = (rank / total_tests) * alpha
    A test is significant if its raw p-value <= its BH threshold.

    This controls the FALSE DISCOVERY RATE: among all tests called
    significant, at most 5% are expected to be false positives.
    """
    # Sort by raw p-value
    valid = [(i, t) for i, t in enumerate(all_tests) if t["p_raw"] is not None]
    valid.sort(key=lambda x: x[1]["p_raw"])
    n = len(valid)

    for rank, (orig_idx, test) in enumerate(valid, 1):
        bh_threshold  = (rank / n) * ALPHA
        p_adjusted    = min(test["p_raw"] * (n / rank), 1.0)
        significant   = test["p_raw"] <= bh_threshold

        all_tests[orig_idx]["rank"]         = rank
        all_tests[orig_idx]["bh_threshold"] = round(bh_threshold, 8)
        all_tests[orig_idx]["p_adjusted"]   = round(p_adjusted, 8)
        all_tests[orig_idx]["significant"]  = "YES" if significant else "NO"

    # Mark invalid tests
    for i, t in enumerate(all_tests):
        if t.get("p_raw") is None:
            all_tests[i]["rank"]         = ""
            all_tests[i]["bh_threshold"] = ""
            all_tests[i]["p_adjusted"]   = ""
            all_tests[i]["significant"]  = "INVALID"

    return all_tests


# -- MAIN ----------------------------------------------------------------------

def main():
    print("=" * 65)
    print("  COMPUTING P-VALUES -- 7-Model Directed Study")
    print("=" * 65)

    print("\nLoading stability data...")
    stab = load_stability()
    print("Loading divergence data...")
    div  = load_divergence()

    all_tests = []

    # -- TEST GROUP 1: Within-variant stability (Wilcoxon, paired) -------------
    # For each model: is V3 Declarative stability significantly different
    # from V1/V2/V4? Uses paired Wilcoxon because same instances.
    print("\n[1/4] Running within-variant stability tests...")
    for model in MODELS:
        for metric in METRICS:
            for v1, v2 in combinations(VARIANTS, 2):
                a = stab[(model, v1, metric)]
                b = stab[(model, v2, metric)]
                stat, p = wilcoxon_test(a, b)
                all_tests.append({
                    "test_group"  : "within_variant_stability",
                    "model"       : SHORT[model],
                    "metric"      : metric,
                    "comparison"  : v1 + "_vs_" + v2,
                    "n"           : min(len(a), len(b)),
                    "test_type"   : "Wilcoxon signed-rank",
                    "statistic"   : round(stat, 4) if stat is not None else None,
                    "p_raw"       : p,
                })
    print("  Done:", len([t for t in all_tests if t["test_group"]=="within_variant_stability"]), "tests")

    # -- TEST GROUP 2: Cross-model stability (Mann-Whitney U, unpaired) ---------
    # For each variant+metric: is model A significantly different from model B?
    print("[2/4] Running cross-model stability tests...")
    n_before = len(all_tests)
    for metric in METRICS:
        for variant in VARIANTS:
            for m1, m2 in combinations(MODELS, 2):
                a = stab[(m1, variant, metric)]
                b = stab[(m2, variant, metric)]
                stat, p = mannwhitney_test(a, b)
                all_tests.append({
                    "test_group"  : "cross_model_stability",
                    "model"       : SHORT[m1] + "_vs_" + SHORT[m2],
                    "metric"      : metric,
                    "comparison"  : variant,
                    "n"           : len(a) + len(b),
                    "test_type"   : "Mann-Whitney U",
                    "statistic"   : round(stat, 4) if stat is not None else None,
                    "p_raw"       : p,
                })
    print("  Done:", len(all_tests) - n_before, "tests")

    # -- TEST GROUP 3: Open vs Closed (Mann-Whitney U, pooled groups) -----------
    # Pools all open model values together vs all closed model values.
    print("[3/4] Running open vs closed tests...")
    n_before = len(all_tests)
    for metric in METRICS:
        for variant in VARIANTS:
            open_vals   = []
            closed_vals = []
            for m in OPEN:
                open_vals.extend(stab[(m, variant, metric)])
            for m in CLOSED:
                closed_vals.extend(stab[(m, variant, metric)])
            stat, p = mannwhitney_test(open_vals, closed_vals)
            all_tests.append({
                "test_group"  : "open_vs_closed",
                "model"       : "open_vs_closed",
                "metric"      : metric,
                "comparison"  : variant,
                "n"           : len(open_vals) + len(closed_vals),
                "test_type"   : "Mann-Whitney U",
                "statistic"   : round(stat, 4) if stat is not None else None,
                "p_raw"       : p,
            })
    print("  Done:", len(all_tests) - n_before, "tests")

    # -- TEST GROUP 4: Divergence pair comparisons (Wilcoxon, paired) ----------
    # For each model: is the divergence score for one variant pair
    # significantly different from another variant pair?
    print("[4/4] Running divergence pair tests...")
    n_before = len(all_tests)
    for model in MODELS:
        for metric in ["cosine", "jaccard"]:
            for p1, p2 in combinations(DIV_PAIRS, 2):
                a = div[(model, p1, metric)]
                b = div[(model, p2, metric)]
                stat, p = wilcoxon_test(a, b)
                all_tests.append({
                    "test_group"  : "divergence_pair",
                    "model"       : SHORT[model],
                    "metric"      : metric,
                    "comparison"  : p1[:25] + "_vs_" + p2[:25],
                    "n"           : min(len(a), len(b)),
                    "test_type"   : "Wilcoxon signed-rank",
                    "statistic"   : round(stat, 4) if stat is not None else None,
                    "p_raw"       : p,
                })
    print("  Done:", len(all_tests) - n_before, "tests")

    print("\nTotal tests:", len(all_tests))

    # -- APPLY BH CORRECTION ---------------------------------------------------
    print("Applying Benjamini-Hochberg FDR correction (alpha=" + str(ALPHA) + ")...")
    all_tests = bh_correction(all_tests)

    # -- SAVE RESULTS ----------------------------------------------------------
    fieldnames = ["test_group", "model", "metric", "comparison", "n",
                  "test_type", "statistic", "p_raw", "p_adjusted",
                  "bh_threshold", "rank", "significant"]

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_tests)

    print("Saved: " + OUTPUT_CSV)

    # -- PRINT SUMMARY ---------------------------------------------------------
    valid_tests = [t for t in all_tests if t["significant"] != "INVALID"]
    n_sig = sum(1 for t in valid_tests if t["significant"] == "YES")
    n_total = len(valid_tests)

    print()
    print("=" * 65)
    print("  SUMMARY AFTER BH CORRECTION")
    print("=" * 65)
    print("  Total valid tests  : " + str(n_total))
    print("  Significant        : " + str(n_sig) + " (" + str(round(n_sig/n_total*100,1)) + "%)")
    print("  Not significant    : " + str(n_total - n_sig) + " (" + str(round((n_total-n_sig)/n_total*100,1)) + "%)")
    print()

    # Per group summary
    from collections import Counter
    groups = Counter(t["test_group"] for t in valid_tests)
    for group in groups:
        g_tests = [t for t in valid_tests if t["test_group"] == group]
        g_sig   = sum(1 for t in g_tests if t["significant"] == "YES")
        print("  " + group + ": " + str(g_sig) + "/" + str(len(g_tests)) + " significant")

    # Key findings
    print()
    print("  KEY FINDINGS:")

    oc = [t for t in valid_tests if t["test_group"]=="open_vs_closed"]
    oc_sig = sum(1 for t in oc if t["significant"]=="YES")
    print("  Open vs Closed: " + str(oc_sig) + "/" + str(len(oc)) + " significant")
    if oc_sig > 0:
        strongest = min([t for t in oc if t["significant"]=="YES"], key=lambda x: x["p_raw"])
        print("    Strongest: " + strongest["metric"] + " | " + strongest["comparison"] +
              " | p=" + "{:.2e}".format(strongest["p_raw"]))

    v3 = [t for t in valid_tests if t["test_group"]=="within_variant_stability"
          and t["metric"]=="cosine" and "V3_Declarative" in t["comparison"]]
    v3_sig = sum(1 for t in v3 if t["significant"]=="YES")
    print("  V3 Declarative tests (cosine): " + str(v3_sig) + "/" + str(len(v3)) + " significant")

    nonsig = [t for t in valid_tests if t["significant"]=="NO"]
    print("  Non-significant tests: " + str(len(nonsig)))
    print("  Notable non-sig: Mistral V3 vs V4 stability p=" +
          "{:.3f}".format(next(t["p_raw"] for t in nonsig
                               if "Mistral" in t["model"]
                               and "V3_Declarative_vs_V4" in t["comparison"]
                               and t["metric"]=="cosine"), 0))

    print()
    print("=" * 65)
    print("  DONE -- results saved to: " + OUTPUT_CSV)
    print("  Open in Excel to browse all 730 tests.")
    print("=" * 65)


if __name__ == "__main__":
    main()
