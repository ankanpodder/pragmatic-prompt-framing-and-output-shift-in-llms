# -*- coding: utf-8 -*-
"""
analyze_results.py
-------------------
STEP 2 -- Compute similarity metrics on collected model outputs.

Computes STABILITY and DIVERGENCE using up to 4 metrics:
  Cosine Similarity  -- semantic closeness via sentence embeddings (fast)
  Jaccard Similarity -- word overlap (fast)
  ROUGE-L            -- longest common subsequence overlap (medium)
  BERTScore          -- token-level semantic matching (slower)

STABILITY  = how consistent are the 8 repeats of the same variant?
DIVERGENCE = how different are the outputs across the 4 question types?

TWO MODES:
  python analyze_results.py --fast    (cosine + jaccard only, ~2 min)
  python analyze_results.py           (all 4 metrics, ~15-20 min)

Run --fast first to see results quickly.
Run full after for the complete picture.

Outputs:
  results_stability.csv   -- per-instance stability scores
  results_divergence.csv  -- per-instance divergence scores
  results_summary.csv     -- overall averages with 95% confidence intervals
"""

import csv
import re
import os
import sys
import time
from collections import defaultdict
from itertools import combinations

import numpy as np
from sentence_transformers import SentenceTransformer, util

from config import EMBEDDING_MODEL, RAW_OUTPUT_CSV, STABILITY_CSV, DIVERGENCE_CSV, SUMMARY_CSV

# Parse --fast flag
FAST_MODE = "--fast" in sys.argv

if FAST_MODE:
    METRICS = ["cosine", "jaccard"]
    print("Running in FAST mode -- cosine + jaccard only.")
    print("Run without --fast for all 4 metrics.")
else:
    METRICS = ["cosine", "jaccard", "rouge_l", "bertscore"]
    print("Running in FULL mode -- all 4 metrics.")
    print("(Run with --fast for quick results)")

print()

VARIANT_ORDER = ["V1_Wh_Question", "V2_Yes_No", "V3_Declarative", "V4_Imperative"]
VARIANT_PAIRS = list(combinations(VARIANT_ORDER, 2))


# -- TEXT CLEANING ------------------------------------------------------------

def clean(text):
    """Strip markdown noise before computing metrics."""
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"\n\s*\n+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# -- JACCARD ------------------------------------------------------------------

def jaccard(a, b):
    """Word-level Jaccard similarity."""
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def avg_pairwise_jaccard(texts):
    if len(texts) < 2:
        return 1.0
    pairs = list(combinations(texts, 2))
    return sum(jaccard(a, b) for a, b in pairs) / len(pairs)


# -- ROUGE-L ------------------------------------------------------------------

rouge_scorer_instance = None

def get_rouge_scorer():
    global rouge_scorer_instance
    if rouge_scorer_instance is None:
        from rouge_score import rouge_scorer as rs
        rouge_scorer_instance = rs.RougeScorer(["rougeL"], use_stemmer=True)
    return rouge_scorer_instance

def rouge_l(reference, candidate):
    scorer = get_rouge_scorer()
    return scorer.score(reference, candidate)["rougeL"].fmeasure

def avg_pairwise_rouge(texts):
    if len(texts) < 2:
        return 1.0
    pairs = list(combinations(texts, 2))
    return sum(rouge_l(a, b) for a, b in pairs) / len(pairs)


# -- BERTSCORE ----------------------------------------------------------------

def batch_bertscore(candidates, references):
    """
    Compute BERTScore F1 for a list of candidate-reference pairs.
    Returns list of F1 scores.
    """
    from bert_score import score as bs_fn
    _, _, F1 = bs_fn(candidates, references, lang="en", verbose=False)
    return F1.tolist()

def avg_pairwise_bertscore(texts):
    if len(texts) < 2:
        return 1.0
    pairs = list(combinations(range(len(texts)), 2))
    candidates = [texts[j] for i, j in pairs]
    references = [texts[i] for i, j in pairs]
    scores = batch_bertscore(candidates, references)
    return sum(scores) / len(scores)


# -- COSINE -------------------------------------------------------------------

def avg_pairwise_cosine(embeds):
    if len(embeds) < 2:
        return 1.0
    pairs = list(combinations(range(len(embeds)), 2))
    sims = [util.cos_sim(embeds[i], embeds[j]).item() for i, j in pairs]
    return sum(sims) / len(sims)


def centroid_cosine(embeds_a, embeds_b):
    cent_a = np.mean(embeds_a, axis=0)
    cent_b = np.mean(embeds_b, axis=0)
    return util.cos_sim(cent_a, cent_b).item()


# -- MAIN ---------------------------------------------------------------------

def main():
    print("=" * 65)
    print("  ANALYZING RESULTS")
    print("=" * 65)

    if not os.path.exists(RAW_OUTPUT_CSV):
        print("  ERROR: " + RAW_OUTPUT_CSV + " not found. Run collect_data.py first.")
        return

    # Load raw data
    print("Loading " + RAW_OUTPUT_CSV + "...")
    rows = []
    with open(RAW_OUTPUT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row.get("raw_output", "").startswith("[ERROR"):
                rows.append(row)
    print("  " + str(len(rows)) + " valid rows loaded.")

    # Load embedding model
    print("Loading embedding model (" + EMBEDDING_MODEL + ")...")
    embed_model = SentenceTransformer(EMBEDDING_MODEL)
    print("  Ready.\n")

    # Group data: data[model][task_id][inst_idx][variant] = [list of outputs]
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for row in rows:
        data[row["model"]][row["task_id"]][row["instance_idx"]][row["variant"]].append(
            row["raw_output"]
        )

    models_found = sorted(data.keys())
    print("Models in data: " + str(models_found))
    print()

    stab_rows   = []
    div_rows    = []
    stab_acc    = defaultdict(lambda: defaultdict(list))
    div_acc     = defaultdict(lambda: defaultdict(list))

    total_groups = sum(
        len(data[m][t])
        for m in data
        for t in data[m]
    )
    done = 0
    t0   = time.time()

    for model in models_found:
        for task_id in sorted(data[model].keys()):
            for inst_idx in sorted(data[model][task_id].keys()):
                inst_data = data[model][task_id][inst_idx]

                if not all(v in inst_data for v in VARIANT_ORDER):
                    continue

                done += 1
                elapsed = time.time() - t0
                eta_sec = (elapsed / done) * (total_groups - done) if done > 0 else 0
                eta_min = round(eta_sec / 60, 1)

                print("  [" + str(done).rjust(4) + "/" + str(total_groups) + "] " +
                      model.split("/")[-1] + " | " + task_id +
                      " | inst" + str(inst_idx) +
                      " | ETA " + str(eta_min) + " min", flush=True)

                # Clean all texts upfront
                cleaned = {
                    v: [clean(t) for t in inst_data[v]]
                    for v in VARIANT_ORDER
                }

                # Embed all texts upfront (cosine needs embeddings)
                all_texts = [t for v in VARIANT_ORDER for t in cleaned[v]]
                all_embeds = embed_model.encode(all_texts)

                # Split embeddings back per variant
                n = len(cleaned[VARIANT_ORDER[0]])   # runs per variant (should be 8)
                embeds = {}
                for i, v in enumerate(VARIANT_ORDER):
                    embeds[v] = all_embeds[i * n: (i + 1) * n]

                # ---- STABILITY -----------------------------------------------
                stab_row = {"model": model, "task_id": task_id, "instance_idx": inst_idx}

                for variant in VARIANT_ORDER:
                    texts_v  = cleaned[variant]
                    embeds_v = embeds[variant]

                    scores = {}
                    scores["cosine"]  = avg_pairwise_cosine(embeds_v)
                    scores["jaccard"] = avg_pairwise_jaccard(texts_v)

                    if "rouge_l" in METRICS:
                        scores["rouge_l"] = avg_pairwise_rouge(texts_v)
                    if "bertscore" in METRICS:
                        scores["bertscore"] = avg_pairwise_bertscore(texts_v)

                    for metric in METRICS:
                        col = variant + "_" + metric + "_stability"
                        val = scores.get(metric, 0.0)
                        stab_row[col] = round(val, 4)
                        stab_acc[model][variant + "_" + metric].append(val)

                stab_rows.append(stab_row)

                # ---- DIVERGENCE ----------------------------------------------
                div_row = {"model": model, "task_id": task_id, "instance_idx": inst_idx}

                for v1, v2 in VARIANT_PAIRS:
                    pair_key = v1 + "_vs_" + v2
                    texts_a  = cleaned[v1]
                    texts_b  = cleaned[v2]
                    emb_a    = embeds[v1]
                    emb_b    = embeds[v2]

                    scores = {}
                    scores["cosine"]  = centroid_cosine(emb_a, emb_b)
                    scores["jaccard"] = jaccard(texts_a[0], texts_b[0])

                    if "rouge_l" in METRICS:
                        scores["rouge_l"] = rouge_l(texts_a[0], texts_b[0])
                    if "bertscore" in METRICS:
                        bs = batch_bertscore([texts_b[0]], [texts_a[0]])
                        scores["bertscore"] = bs[0]

                    for metric in METRICS:
                        col = pair_key + "_" + metric
                        val = scores.get(metric, 0.0)
                        div_row[col] = round(val, 4)
                        div_acc[model][pair_key + "_" + metric].append(val)

                div_rows.append(div_row)

    # Save stability CSV
    if stab_rows:
        with open(STABILITY_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=stab_rows[0].keys())
            writer.writeheader()
            writer.writerows(stab_rows)
        print("\n  Saved: " + STABILITY_CSV)

    # Save divergence CSV
    if div_rows:
        with open(DIVERGENCE_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=div_rows[0].keys())
            writer.writeheader()
            writer.writerows(div_rows)
        print("  Saved: " + DIVERGENCE_CSV)

    # Build and save summary CSV
    summary_rows = []
    print()
    print("=" * 65)
    print("  SUMMARY -- AVERAGES WITH 95% CONFIDENCE INTERVALS")
    print("=" * 65)

    for model in models_found:
        short = model.split("/")[-1]
        print("\n  MODEL: " + short)

        print("  STABILITY (higher = more consistent across repeats):")
        for variant in VARIANT_ORDER:
            for metric in METRICS:
                key  = variant + "_" + metric
                vals = stab_acc[model][key]
                if not vals:
                    continue
                avg  = np.mean(vals)
                ci95 = 1.96 * np.std(vals) / np.sqrt(len(vals))
                print("    " + variant + " | " + metric +
                      " | avg=" + str(round(avg, 4)) +
                      " +/-" + str(round(ci95, 4)) +
                      " (n=" + str(len(vals)) + ")")
                summary_rows.append({
                    "model"           : model,
                    "type"            : "stability",
                    "variant_or_pair" : variant,
                    "metric"          : metric,
                    "avg"             : round(avg, 4),
                    "ci95"            : round(ci95, 4),
                    "n"               : len(vals),
                })

        print("  DIVERGENCE (lower = more different between question types):")
        for v1, v2 in VARIANT_PAIRS:
            pair_key = v1 + "_vs_" + v2
            for metric in METRICS:
                key  = pair_key + "_" + metric
                vals = div_acc[model][key]
                if not vals:
                    continue
                avg  = np.mean(vals)
                ci95 = 1.96 * np.std(vals) / np.sqrt(len(vals))
                print("    " + pair_key + " | " + metric +
                      " | avg=" + str(round(avg, 4)) +
                      " +/-" + str(round(ci95, 4)))
                summary_rows.append({
                    "model"           : model,
                    "type"            : "divergence",
                    "variant_or_pair" : pair_key,
                    "metric"          : metric,
                    "avg"             : round(avg, 4),
                    "ci95"            : round(ci95, 4),
                    "n"               : len(vals),
                })

    if summary_rows:
        with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
            writer.writeheader()
            writer.writerows(summary_rows)
        print("\n  Saved: " + SUMMARY_CSV)

    print()
    print("=" * 65)
    print("  ANALYSIS COMPLETE")
    print("  Next: python visualize_results.py")
    print("=" * 65)


if __name__ == "__main__":
    main()
