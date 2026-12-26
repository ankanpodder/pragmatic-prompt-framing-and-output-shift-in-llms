# -*- coding: utf-8 -*-
"""
colab_analyze.py  (GPU-optimized version)
------------------------------------------
Full Analysis + Visualization -- Bulk-batched for fast GPU execution.

All BERTScore and ROUGE-L calls are batched across ALL groups at once,
making full use of the T4 GPU instead of calling it thousands of times.

Expected time on T4 GPU: 30-60 minutes (vs 6+ hours with per-group calls)

SETUP IN COLAB:
  1. Runtime -> Change runtime type -> T4 GPU -> Save
  2. Upload results_raw.csv to Colab files panel
  3. Run install cell, then run this script

INSTALL CELL (first Colab cell):
  !pip install sentence-transformers bert-score rouge-score numpy matplotlib

RUN (second Colab cell):
  !python colab_analyze.py

DOWNLOAD AFTER COMPLETION:
  results_stability.csv, results_divergence.csv, results_summary.csv
  plots/stability_by_variant.png, plots/divergence_by_pair.png
  plots/metrics_comparison.png, plots/model_comparison.png
"""

import csv
import re
import os
import sys
import time
from collections import defaultdict
from itertools import combinations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer, util

# ============================================================
# SETTINGS
# ============================================================

RAW_OUTPUT_CSV  = "results_raw.csv"
STABILITY_CSV   = "results_stability.csv"
DIVERGENCE_CSV  = "results_divergence.csv"
SUMMARY_CSV     = "results_summary.csv"
PLOTS_DIR       = "plots"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

BERTSCORE_BATCH = 512   # large batch = fast GPU utilization

MODEL_ORDER = [
    # Open models
    "meta-llama/llama-3.1-8b-instruct",
    "mistralai/mistral-nemo",
    "google/gemma-4-26b-a4b-it",
    # Closed models
    "openai/gpt-4o-mini",
    "anthropic/claude-haiku-4.5",
    "google/gemini-3-flash-preview",
    "deepseek/deepseek-v3.2",
]

MODEL_SHORT = {
    # Open
    "meta-llama/llama-3.1-8b-instruct" : "Llama 3.1 8B",
    "mistralai/mistral-nemo"            : "Mistral Nemo 12B",
    "google/gemma-4-26b-a4b-it"        : "Gemma 4 26B A4B",
    # Closed
    "openai/gpt-4o-mini"               : "GPT-4o mini",
    "anthropic/claude-haiku-4.5"       : "Claude Haiku 4.5",
    "google/gemini-3-flash-preview"    : "Gemini 3 Flash",
    "deepseek/deepseek-v3.2"           : "DeepSeek V3.2",
}

# Open models: cool colors  Closed models: warm colors
MODEL_COLORS = {
    # Open
    "meta-llama/llama-3.1-8b-instruct" : "#2196F3",   # blue
    "mistralai/mistral-nemo"            : "#4CAF50",   # green
    "google/gemma-4-26b-a4b-it"        : "#9C27B0",   # purple
    # Closed
    "openai/gpt-4o-mini"               : "#FF5722",   # deep orange
    "anthropic/claude-haiku-4.5"       : "#F44336",   # red
    "google/gemini-3-flash-preview"    : "#FF9800",   # amber
    "deepseek/deepseek-v3.2"           : "#795548",   # brown
}

METRICS = ["cosine", "jaccard", "rouge_l", "bertscore"]

METRIC_LABELS = {
    "cosine"    : "Cosine Similarity",
    "bertscore" : "BERTScore",
    "rouge_l"   : "ROUGE-L",
    "jaccard"   : "Jaccard",
}

VARIANT_ORDER = ["V1_Wh_Question", "V2_Yes_No", "V3_Declarative", "V4_Imperative"]
VARIANT_PAIRS = list(combinations(VARIANT_ORDER, 2))

VARIANT_LABELS = {
    "V1_Wh_Question" : "Wh-Question",
    "V2_Yes_No"      : "Yes/No",
    "V3_Declarative" : "Declarative",
    "V4_Imperative"  : "Imperative",
}

os.makedirs(PLOTS_DIR, exist_ok=True)


# ============================================================
# TEXT CLEANING
# ============================================================

def clean(text):
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*",   r"\1", text)
    text = re.sub(r"\n\s*\n+", " ", text)
    text = re.sub(r"\s+",       " ", text)
    return text.strip()


# ============================================================
# METRICS (non-BERTScore)
# ============================================================

def jaccard(a, b):
    sa = set(a.lower().split())
    sb = set(b.lower().split())
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)

_rouge = None
def get_rouge():
    global _rouge
    if _rouge is None:
        from rouge_score import rouge_scorer as rs
        _rouge = rs.RougeScorer(["rougeL"], use_stemmer=True)
    return _rouge

def rouge_l(ref, cand):
    return get_rouge().score(ref, cand)["rougeL"].fmeasure

def avg_pairwise_cosine(embeds):
    if len(embeds) < 2:
        return 1.0
    pairs = list(combinations(range(len(embeds)), 2))
    sims = [util.cos_sim(embeds[i], embeds[j]).item() for i, j in pairs]
    return sum(sims) / len(sims)

def centroid_cosine(ea, eb):
    return util.cos_sim(np.mean(ea, axis=0), np.mean(eb, axis=0)).item()


# ============================================================
# BULK BERTSCORE
# ============================================================

def bulk_bertscore(all_candidates, all_references, batch_size=BERTSCORE_BATCH):
    """
    Compute BERTScore F1 for large lists in one efficient GPU-batched call.
    Returns list of F1 scores in same order as input.
    """
    from bert_score import score as bs_fn
    all_scores = []
    total = len(all_candidates)
    print("  Running BERTScore on " + str(total) + " pairs in batches of " + str(batch_size) + "...")

    for start in range(0, total, batch_size):
        end   = min(start + batch_size, total)
        cands = all_candidates[start:end]
        refs  = all_references[start:end]
        _, _, F1 = bs_fn(cands, refs, lang="en", verbose=False)
        all_scores.extend(F1.tolist())
        pct = round(end / total * 100)
        print("  BERTScore: " + str(end) + "/" + str(total) + " (" + str(pct) + "%)", flush=True)

    return all_scores


# ============================================================
# LOAD AND GROUP DATA
# ============================================================

def load_and_group():
    if not os.path.exists(RAW_OUTPUT_CSV):
        print("ERROR: " + RAW_OUTPUT_CSV + " not found.")
        sys.exit(1)

    print("Loading " + RAW_OUTPUT_CSV + "...")
    rows = []
    with open(RAW_OUTPUT_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row.get("raw_output", "").startswith("[ERROR"):
                rows.append(row)
    print("  " + str(len(rows)) + " valid rows.")

    data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for row in rows:
        data[row["model"]][row["task_id"]][row["instance_idx"]][row["variant"]].append(
            row["raw_output"]
        )

    models = [m for m in MODEL_ORDER if m in data]
    print("  Models: " + str([MODEL_SHORT[m] for m in models]))
    return data, models


# ============================================================
# MAIN ANALYSIS
# ============================================================

def run_analysis():
    print("=" * 65)
    print("  FULL ANALYSIS -- Bulk-Batched GPU Version")
    print("=" * 65 + "\n")

    data, models = load_and_group()

    # Load embedding model
    print("Loading sentence embedding model...")
    embed_model = SentenceTransformer(EMBEDDING_MODEL)
    print("  Ready.\n")

    # ---- STEP 1: embed all texts at once (fast) --------------------------
    print("Step 1/4: Embedding all texts...")
    all_keys   = []   # (model, task, inst, variant, run_idx)
    all_texts  = []

    for model in models:
        for task_id in sorted(data[model].keys()):
            for inst_idx in sorted(data[model][task_id].keys()):
                inst = data[model][task_id][inst_idx]
                if not all(v in inst for v in VARIANT_ORDER):
                    continue
                for variant in VARIANT_ORDER:
                    for ri, text in enumerate(inst[variant]):
                        all_keys.append((model, task_id, inst_idx, variant, ri))
                        all_texts.append(clean(text))

    all_embeds = embed_model.encode(all_texts, batch_size=256, show_progress_bar=True)
    print("  Embedded " + str(len(all_texts)) + " texts.\n")

    # Build lookup: (model, task, inst, variant, run_idx) -> embedding
    embed_lookup = {}
    for key, emb in zip(all_keys, all_embeds):
        embed_lookup[key] = emb

    # Build text lookup
    text_lookup = {}
    for key, text in zip(all_keys, all_texts):
        text_lookup[key] = text

    # ---- STEP 2: collect all ROUGE-L and BERTScore pairs -----------------
    print("Step 2/4: Collecting all text pairs for ROUGE-L and BERTScore...")

    # For stability: pairwise among 8 repeats of same variant
    # For divergence: run[0] of v1 vs run[0] of v2
    # We collect ALL pairs first, then batch compute

    stab_bs_pairs  = []   # list of (cand_text, ref_text)
    stab_bs_keys   = []   # (model, task, inst, variant, pair_idx) -> maps back

    div_bs_pairs   = []
    div_bs_keys    = []

    stab_rl_pairs  = []
    stab_rl_keys   = []

    div_rl_pairs   = []
    div_rl_keys    = []

    # Also precompute cosine and jaccard here
    groups = []   # each group: (model, task_id, inst_idx)

    for model in models:
        for task_id in sorted(data[model].keys()):
            for inst_idx in sorted(data[model][task_id].keys()):
                inst = data[model][task_id][inst_idx]
                if not all(v in inst for v in VARIANT_ORDER):
                    continue
                groups.append((model, task_id, inst_idx))

                # Stability pairs
                for variant in VARIANT_ORDER:
                    run_texts = [text_lookup[(model, task_id, inst_idx, variant, ri)]
                                 for ri in range(len(inst[variant]))]
                    run_pairs = list(combinations(range(len(run_texts)), 2))
                    for i, j in run_pairs:
                        stab_bs_pairs.append((run_texts[j], run_texts[i]))
                        stab_bs_keys.append((model, task_id, inst_idx, variant, len(stab_bs_keys)))
                        stab_rl_pairs.append((run_texts[i], run_texts[j]))
                        stab_rl_keys.append((model, task_id, inst_idx, variant, len(stab_rl_keys)))

                # Divergence pairs
                for v1, v2 in VARIANT_PAIRS:
                    t1 = text_lookup.get((model, task_id, inst_idx, v1, 0), "")
                    t2 = text_lookup.get((model, task_id, inst_idx, v2, 0), "")
                    div_bs_pairs.append((t2, t1))
                    div_bs_keys.append((model, task_id, inst_idx, v1 + "_vs_" + v2))
                    div_rl_pairs.append((t1, t2))
                    div_rl_keys.append((model, task_id, inst_idx, v1 + "_vs_" + v2))

    print("  Stability pairs: " + str(len(stab_bs_pairs)))
    print("  Divergence pairs: " + str(len(div_bs_pairs)) + "\n")

    # ---- STEP 3: batch compute BERTScore and ROUGE-L ---------------------
    print("Step 3/4: Computing ROUGE-L (CPU)...")
    t0 = time.time()
    stab_rl_scores = [rouge_l(ref, cand) for ref, cand in stab_rl_pairs]
    div_rl_scores  = [rouge_l(ref, cand) for ref, cand in div_rl_pairs]
    print("  ROUGE-L done in " + str(round(time.time() - t0, 1)) + "s\n")

    print("Step 3b/4: Computing BERTScore (GPU batch)...")
    t0 = time.time()
    stab_bs_cands = [p[0] for p in stab_bs_pairs]
    stab_bs_refs  = [p[1] for p in stab_bs_pairs]
    stab_bs_scores = bulk_bertscore(stab_bs_cands, stab_bs_refs)

    div_bs_cands  = [p[0] for p in div_bs_pairs]
    div_bs_refs   = [p[1] for p in div_bs_pairs]
    div_bs_scores = bulk_bertscore(div_bs_cands, div_bs_refs)
    print("  BERTScore done in " + str(round((time.time() - t0) / 60, 1)) + "min\n")

    # Build lookup dicts for BERTScore and ROUGE-L results
    # stab: group by (model, task, inst, variant)
    stab_bs_by_group  = defaultdict(list)
    stab_rl_by_group  = defaultdict(list)
    for (model, task, inst, variant, _), score in zip(stab_bs_keys, stab_bs_scores):
        stab_bs_by_group[(model, task, inst, variant)].append(score)
    for (model, task, inst, variant, _), score in zip(stab_rl_keys, stab_rl_scores):
        stab_rl_by_group[(model, task, inst, variant)].append(score)

    div_bs_by_group = {}
    div_rl_by_group = {}
    for (model, task, inst, pair_key), score in zip(div_bs_keys, div_bs_scores):
        div_bs_by_group[(model, task, inst, pair_key)] = score
    for (model, task, inst, pair_key), score in zip(div_rl_keys, div_rl_scores):
        div_rl_by_group[(model, task, inst, pair_key)] = score

    # ---- STEP 4: assemble results per group ------------------------------
    print("Step 4/4: Assembling results...")

    stab_rows = []
    div_rows  = []
    stab_acc  = defaultdict(lambda: defaultdict(list))
    div_acc   = defaultdict(lambda: defaultdict(list))

    for model, task_id, inst_idx in groups:
        inst = data[model][task_id][inst_idx]

        # STABILITY
        stab_row = {"model": model, "task_id": task_id, "instance_idx": inst_idx}
        for variant in VARIANT_ORDER:
            n_runs   = len(inst[variant])
            run_embs = np.array([embed_lookup[(model, task_id, inst_idx, variant, ri)]
                                 for ri in range(n_runs)])
            run_texts = [text_lookup[(model, task_id, inst_idx, variant, ri)]
                         for ri in range(n_runs)]

            cos_stab = avg_pairwise_cosine(run_embs)
            jac_stab = sum(jaccard(run_texts[i], run_texts[j])
                           for i, j in combinations(range(n_runs), 2)) / max(1, len(list(combinations(range(n_runs), 2))))
            bs_stab  = sum(stab_bs_by_group[(model, task_id, inst_idx, variant)]) / max(1, len(stab_bs_by_group[(model, task_id, inst_idx, variant)]))
            rl_stab  = sum(stab_rl_by_group[(model, task_id, inst_idx, variant)]) / max(1, len(stab_rl_by_group[(model, task_id, inst_idx, variant)]))

            for metric, val in [("cosine", cos_stab), ("jaccard", jac_stab),
                                 ("bertscore", bs_stab), ("rouge_l", rl_stab)]:
                col = variant + "_" + metric + "_stability"
                stab_row[col] = round(val, 4)
                stab_acc[model][variant + "_" + metric].append(val)
        stab_rows.append(stab_row)

        # DIVERGENCE
        div_row = {"model": model, "task_id": task_id, "instance_idx": inst_idx}
        for v1, v2 in VARIANT_PAIRS:
            pk = v1 + "_vs_" + v2
            ea = np.array([embed_lookup[(model, task_id, inst_idx, v1, ri)]
                           for ri in range(len(inst[v1]))])
            eb = np.array([embed_lookup[(model, task_id, inst_idx, v2, ri)]
                           for ri in range(len(inst[v2]))])
            t1 = text_lookup.get((model, task_id, inst_idx, v1, 0), "")
            t2 = text_lookup.get((model, task_id, inst_idx, v2, 0), "")

            cos_div = centroid_cosine(ea, eb)
            jac_div = jaccard(t1, t2)
            bs_div  = div_bs_by_group.get((model, task_id, inst_idx, pk), 0.0)
            rl_div  = div_rl_by_group.get((model, task_id, inst_idx, pk), 0.0)

            for metric, val in [("cosine", cos_div), ("jaccard", jac_div),
                                 ("bertscore", bs_div), ("rouge_l", rl_div)]:
                col = pk + "_" + metric
                div_row[col] = round(val, 4)
                div_acc[model][pk + "_" + metric].append(val)
        div_rows.append(div_row)

    # ---- Save CSVs -------------------------------------------------------
    if stab_rows:
        with open(STABILITY_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=stab_rows[0].keys())
            writer.writeheader()
            writer.writerows(stab_rows)
        print("Saved: " + STABILITY_CSV)

    if div_rows:
        with open(DIVERGENCE_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=div_rows[0].keys())
            writer.writeheader()
            writer.writerows(div_rows)
        print("Saved: " + DIVERGENCE_CSV)

    # ---- Summary ---------------------------------------------------------
    summary_rows = []
    for model in models:
        for variant in VARIANT_ORDER:
            for metric in METRICS:
                vals = stab_acc[model][variant + "_" + metric]
                if not vals:
                    continue
                avg  = np.mean(vals)
                ci95 = 1.96 * np.std(vals) / np.sqrt(len(vals))
                summary_rows.append({
                    "model": model, "type": "stability",
                    "variant_or_pair": variant, "metric": metric,
                    "avg": round(avg, 4), "ci95": round(ci95, 4), "n": len(vals),
                })
        for v1, v2 in VARIANT_PAIRS:
            pk = v1 + "_vs_" + v2
            for metric in METRICS:
                vals = div_acc[model][pk + "_" + metric]
                if not vals:
                    continue
                avg  = np.mean(vals)
                ci95 = 1.96 * np.std(vals) / np.sqrt(len(vals))
                summary_rows.append({
                    "model": model, "type": "divergence",
                    "variant_or_pair": pk, "metric": metric,
                    "avg": round(avg, 4), "ci95": round(ci95, 4), "n": len(vals),
                })

    if summary_rows:
        with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
            writer.writeheader()
            writer.writerows(summary_rows)
        print("Saved: " + SUMMARY_CSV)

    print("\nAnalysis complete.\n")
    return summary_rows, models


# ============================================================
# VISUALIZATIONS
# ============================================================

def model_color(model):
    return MODEL_COLORS.get(model, "#607D8B")

def model_label(model):
    return MODEL_SHORT.get(model, model.split("/")[-1])

def short_pair(pair):
    parts = pair.split("_vs_")
    a = VARIANT_LABELS.get(parts[0], parts[0]) if len(parts) > 0 else pair
    b = VARIANT_LABELS.get(parts[1], parts[1]) if len(parts) > 1 else ""
    return a + "\nvs\n" + b

def extract(rows, row_type, models, metric):
    result = defaultdict(dict)
    for row in rows:
        if row["type"] != row_type or row["metric"] != metric:
            continue
        result[row["model"]][row["variant_or_pair"]] = (float(row["avg"]), float(row["ci95"]))
    return result


def plot_stability(rows, models, metrics):
    nrows = (len(metrics) + 1) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(14, 5 * nrows))
    axes_flat = list(axes.flat)
    fig.suptitle(
        "Output Stability by Question Type\n"
        "(Higher = more consistent answers across 8 repeats)",
        fontsize=13, fontweight="bold"
    )
    x     = np.arange(len(VARIANT_ORDER))
    width = 0.7 / max(len(models), 1)
    for ax, metric in zip(axes_flat, metrics):
        data = extract(rows, "stability", models, metric)
        for i, model in enumerate(models):
            offset = (i - len(models) / 2.0 + 0.5) * width
            avgs = [data[model].get(v, (0, 0))[0] for v in VARIANT_ORDER]
            cis  = [data[model].get(v, (0, 0))[1] for v in VARIANT_ORDER]
            ax.bar(x + offset, avgs, width, yerr=cis, capsize=4,
                   label=model_label(model), color=model_color(model), alpha=0.85,
                   error_kw={"linewidth": 1.5, "ecolor": "black", "capthick": 1.5})
        ax.set_title(METRIC_LABELS.get(metric, metric), fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([VARIANT_LABELS[v] for v in VARIANT_ORDER], fontsize=10)
        ax.set_ylabel("Score (0-1)")
        ax.set_ylim(0, 1.1)
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    for ax in axes_flat[len(metrics):]:
        ax.set_visible(False)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "stability_by_variant.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: " + path)


def plot_divergence(rows, models, metrics):
    pairs = []
    for row in rows:
        if row["type"] == "divergence" and row["metric"] == metrics[0]:
            if row["variant_or_pair"] not in pairs:
                pairs.append(row["variant_or_pair"])
    if not pairs:
        return
    nrows = (len(metrics) + 1) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(16, 5 * nrows))
    axes_flat = list(axes.flat)
    fig.suptitle(
        "Output Divergence Between Question Types\n"
        "(Lower = outputs more different between those two question types)",
        fontsize=13, fontweight="bold"
    )
    x     = np.arange(len(pairs))
    width = 0.7 / max(len(models), 1)
    for ax, metric in zip(axes_flat, metrics):
        data = extract(rows, "divergence", models, metric)
        for i, model in enumerate(models):
            offset = (i - len(models) / 2.0 + 0.5) * width
            avgs = [data[model].get(p, (0, 0))[0] for p in pairs]
            cis  = [data[model].get(p, (0, 0))[1] for p in pairs]
            ax.bar(x + offset, avgs, width, yerr=cis, capsize=4,
                   label=model_label(model), color=model_color(model), alpha=0.85,
                   error_kw={"linewidth": 1.5, "ecolor": "black", "capthick": 1.5})
        ax.set_title(METRIC_LABELS.get(metric, metric), fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([short_pair(p) for p in pairs], fontsize=7)
        ax.set_ylabel("Similarity Score (0-1)")
        ax.set_ylim(0, 1.1)
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    for ax in axes_flat[len(metrics):]:
        ax.set_visible(False)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "divergence_by_pair.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: " + path)


def plot_metrics_comparison(rows, models, metrics):
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 6), sharey=True)
    if len(models) == 1:
        axes = [axes]
    fig.suptitle("Stability: All 4 Metrics Compared Per Model", fontsize=13, fontweight="bold")
    metric_colors = ["#2196F3", "#4CAF50", "#FF5722", "#9C27B0"]
    x     = np.arange(len(VARIANT_ORDER))
    width = 0.18
    for ax, model in zip(axes, models):
        for j, metric in enumerate(metrics):
            data   = extract(rows, "stability", [model], metric)
            offset = (j - len(metrics) / 2.0 + 0.5) * width
            avgs   = [data[model].get(v, (0, 0))[0] for v in VARIANT_ORDER]
            cis    = [data[model].get(v, (0, 0))[1] for v in VARIANT_ORDER]
            ax.bar(x + offset, avgs, width, yerr=cis, capsize=3,
                   label=METRIC_LABELS.get(metric, metric),
                   color=metric_colors[j % len(metric_colors)], alpha=0.85,
                   error_kw={"linewidth": 1.2, "ecolor": "black"})
        ax.set_title(model_label(model), fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([VARIANT_LABELS[v] for v in VARIANT_ORDER], fontsize=10)
        ax.set_ylabel("Stability Score")
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "metrics_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: " + path)


def plot_model_comparison(rows, models):
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle(
        "Cross-Model Comparison -- Stability (Cosine)\nwith 95% Confidence Intervals",
        fontsize=13, fontweight="bold"
    )
    x     = np.arange(len(VARIANT_ORDER))
    width = 0.7 / max(len(models), 1)
    data  = extract(rows, "stability", models, "cosine")
    for i, model in enumerate(models):
        offset = (i - len(models) / 2.0 + 0.5) * width
        avgs   = [data[model].get(v, (0, 0))[0] for v in VARIANT_ORDER]
        cis    = [data[model].get(v, (0, 0))[1] for v in VARIANT_ORDER]
        ax.bar(x + offset, avgs, width, yerr=cis, capsize=5,
               label=model_label(model), color=model_color(model), alpha=0.85,
               error_kw={"linewidth": 2, "ecolor": "black", "capthick": 2})
    ax.set_xticks(x)
    ax.set_xticklabels([VARIANT_LABELS[v] for v in VARIANT_ORDER], fontsize=12)
    ax.set_ylabel("Cosine Stability Score", fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, alpha=0.5, label="Midpoint (0.5)")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: " + path)


def run_visualization(summary_rows, models):
    print("\n" + "=" * 65)
    print("  GENERATING VISUALIZATIONS")
    print("=" * 65 + "\n")
    metrics = sorted(set(r["metric"] for r in summary_rows))
    plot_stability(summary_rows, models, metrics)
    plot_divergence(summary_rows, models, metrics)
    plot_metrics_comparison(summary_rows, models, metrics)
    plot_model_comparison(summary_rows, models)
    print("\nAll plots saved to: " + PLOTS_DIR + "/")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    summary_rows, models = run_analysis()
    if summary_rows:
        run_visualization(summary_rows, models)
        print("\n" + "=" * 65)
        print("  ALL DONE -- Download these files from Colab:")
        for f in ["results_stability.csv", "results_divergence.csv",
                  "results_summary.csv",
                  "plots/stability_by_variant.png",
                  "plots/divergence_by_pair.png",
                  "plots/metrics_comparison.png",
                  "plots/model_comparison.png"]:
            print("  " + f)
        print("=" * 65)
