# -*- coding: utf-8 -*-
"""
visualize_final.py
------------------
Academic visualization suite -- 6 publication-quality figures.
Design: teal (open models) vs amber (closed models). Minimal, clean, 300 DPI.

Files needed (same folder):
  results_summary.csv
  pvalue_results.csv
  mc_convergence_report.csv
  cl_convergence_report.csv

Run: python visualize_final.py

Figure order (matches paper):
  Figure 1 -- Stability by Variant        (Section 4.1.1)
  Figure 2 -- Metrics Comparison          (Section 4.1.3)
  Figure 3 -- Inter-Variant Similarity    (Section 4.2)
  Figure 4 -- Open vs Closed              (Section 4.3)
  Figure 5 -- P-value Heatmap             (Section 4.4)
  Figure 6 -- MC vs CL Convergence        (Section 4.5)
"""
import csv, os, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import Counter

os.makedirs('plots', exist_ok=True)

plt.rcParams.update({
    'savefig.dpi'      : 300,
    'figure.dpi'       : 100,
    'font.family'      : 'DejaVu Sans',
    'font.size'        : 10,
    'axes.titlesize'   : 12,
    'axes.titleweight' : 'bold',
    'axes.labelsize'   : 10,
    'xtick.labelsize'  : 9,
    'ytick.labelsize'  : 9,
    'legend.fontsize'  : 8.5,
    'axes.spines.top'  : False,
    'axes.spines.right': False,
    'axes.grid'        : True,
    'axes.grid.axis'   : 'y',
    'grid.alpha'       : 0.2,
    'grid.linewidth'   : 0.5,
    'figure.facecolor' : 'white',
    'axes.facecolor'   : 'white',
})

# ----- CONSTANTS -----------------------------------------------------------

MODELS = [
    'meta-llama/llama-3.1-8b-instruct',
    'mistralai/mistral-nemo',
    'google/gemma-4-26b-a4b-it',
    'openai/gpt-4o-mini',
    'anthropic/claude-haiku-4.5',
    'google/gemini-3-flash-preview',
    'deepseek/deepseek-v3.2',
]
SHORT = {
    'meta-llama/llama-3.1-8b-instruct': 'Llama 3.1 8B',
    'mistralai/mistral-nemo'           : 'Mistral Nemo',
    'google/gemma-4-26b-a4b-it'       : 'Gemma 4 26B',
    'openai/gpt-4o-mini'              : 'GPT-4o mini',
    'anthropic/claude-haiku-4.5'      : 'Claude Haiku',
    'google/gemini-3-flash-preview'   : 'Gemini 3 Flash',
    'deepseek/deepseek-v3.2'          : 'DeepSeek V3.2',
}
SHORT_MC = {
    'llama-3.1-8b-instruct' : 'Llama 3.1 8B',
    'mistral-nemo'          : 'Mistral Nemo',
    'gemma-4-26b-a4b-it'   : 'Gemma 4 26B',
    'gpt-4o-mini'           : 'GPT-4o mini',
    'claude-haiku-4.5'      : 'Claude Haiku',
    'gemini-3-flash-preview': 'Gemini 3 Flash',
    'deepseek-v3.2'         : 'DeepSeek V3.2',
}
OPEN   = MODELS[:3]
CLOSED = MODELS[3:]

FACE = {
    'meta-llama/llama-3.1-8b-instruct': '#1A5276',
    'mistralai/mistral-nemo'           : '#2E86C1',
    'google/gemma-4-26b-a4b-it'       : '#85C1E9',
    'openai/gpt-4o-mini'              : '#784212',
    'anthropic/claude-haiku-4.5'      : '#C97132',
    'google/gemini-3-flash-preview'   : '#E59866',
    'deepseek/deepseek-v3.2'          : '#FDEBD0',
}
EDGE = dict(FACE)
EDGE['deepseek/deepseek-v3.2'] = '#C97132'

VARIANTS = ['V1_Wh_Question','V2_Yes_No','V3_Declarative','V4_Imperative']
VLAB = {
    'V1_Wh_Question': 'Wh-Question\n(V1)',
    'V2_Yes_No'     : 'Yes/No\n(V2)',
    'V3_Declarative': 'Declarative\n(V3)',
    'V4_Imperative' : 'Imperative\n(V4)',
}
METRICS = ['bertscore','cosine','rouge_l','jaccard']
MLAB    = {'bertscore':'BERTScore','cosine':'Cosine',
           'rouge_l':'ROUGE-L','jaccard':'Jaccard'}
MCOL    = {'bertscore':'#1A5276','cosine':'#5DADE2',
           'rouge_l':'A9CCE3','jaccard':'#BFC9CA'}
MCOL    = {'bertscore':'#1A5276','cosine':'#5DADE2',
           'rouge_l':'#A9CCE3','jaccard':'#BFC9CA'}

PAIRS = [
    'V1_Wh_Question_vs_V2_Yes_No',
    'V1_Wh_Question_vs_V3_Declarative',
    'V1_Wh_Question_vs_V4_Imperative',
    'V2_Yes_No_vs_V3_Declarative',
    'V2_Yes_No_vs_V4_Imperative',
    'V3_Declarative_vs_V4_Imperative',
]
PLAB = {
    'V1_Wh_Question_vs_V2_Yes_No'     : 'Wh vs Yes/No (V1 vs V2)',
    'V1_Wh_Question_vs_V3_Declarative': 'Wh vs Decl.  (V1 vs V3)',
    'V1_Wh_Question_vs_V4_Imperative' : 'Wh vs Imp.   (V1 vs V4)',
    'V2_Yes_No_vs_V3_Declarative'     : 'Yes/No vs Decl. (V2 vs V3)',
    'V2_Yes_No_vs_V4_Imperative'      : 'Yes/No vs Imp.  (V2 vs V4)',
    'V3_Declarative_vs_V4_Imperative' : 'Decl. vs Imp.   (V3 vs V4)',
}
CTYPES = ['FULL_CONVERGENCE','partial_convergence','divergent_answers','no_answer_detected']
CLAB   = {
    'FULL_CONVERGENCE'   : 'Full Convergence',
    'partial_convergence': 'Partial Convergence',
    'divergent_answers'  : 'Divergent Answers',
    'no_answer_detected' : 'Free-form / No Label',
}
CCOL = {
    'FULL_CONVERGENCE'   : '#1A5276',
    'partial_convergence': '#76D7C4',
    'divergent_answers'  : '#E59866',
    'no_answer_detected' : '#D5D8DC',
}

# ----- DATA LOADING --------------------------------------------------------

def load_summary():
    d = {}
    with open('results_summary.csv', newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            d[(r['model'],r['type'],r['variant_or_pair'],r['metric'])] = (
                float(r['avg']), float(r['ci95']))
    return d

def g(d, model, t, vop, met):
    return d.get((model,t,vop,met),(0.0,0.0))

def load_pvals():
    out = []
    with open('pvalue_results.csv', newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r.get('p_raw') and r['significant'] not in ('INVALID',''):
                r['p_raw'] = float(r['p_raw'])
                out.append(r)
    return out

def load_conv(fname):
    with open(fname, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

# ----- HELPERS -------------------------------------------------------------

def clean_ax(ax):
    ax.grid(False)
    for sp in ['top','right','left','bottom']:
        ax.spines[sp].set_visible(False)
    ax.tick_params(left=False, bottom=False)

def bar_lw(m):
    return 1.5 if m == 'deepseek/deepseek-v3.2' else 0.4

# ----- FIGURE 1 : STABILITY BY VARIANT ------------------------------------
# FIX: annotation changed from "all 7 models" to "6 of 7 models"

def fig1(d):
    BW  = 0.10
    GG  = 0.38
    GW  = len(MODELS) * BW
    grp = np.arange(len(VARIANTS)) * (GW + GG)

    fig, ax = plt.subplots(figsize=(14, 6))

    # V3 background band
    vi = VARIANTS.index('V3_Declarative')
    ax.axvspan(grp[vi] - 0.07, grp[vi] + GW + 0.07,
               color='#F2F3F4', alpha=1.0, zorder=0)

    for mi, m in enumerate(MODELS):
        xs   = grp + mi * BW
        avgs = [g(d,m,'stability',v,'cosine')[0] for v in VARIANTS]
        cis  = [g(d,m,'stability',v,'cosine')[1] for v in VARIANTS]
        ax.bar(xs, avgs, BW,
               facecolor=FACE[m], edgecolor=EDGE[m], linewidth=bar_lw(m),
               alpha=0.90, zorder=2)
        ax.errorbar(xs, avgs, yerr=cis, fmt='none',
                    ecolor='#444444', capsize=2,
                    elinewidth=0.7, capthick=0.7, zorder=3)


    ax.set_xticks(grp + (GW - BW) / 2)
    ax.set_xticklabels([VLAB[v] for v in VARIANTS], fontsize=10)
    ax.set_ylim(0.55, 1.02)
    ax.set_xlim(-0.18, grp[-1] + GW + 0.22)
    ax.set_ylabel('Cosine Stability  (avg +/- 95% CI)')

    ax.set_title(
        'Figure 1: Output Stability by Question Type  (Cosine Similarity, n = 530 per model)\n'
        'Declarative framing (V3) produces the least stable outputs in 6 of 7 models.',
        pad=10, loc='left')

    open_p   = [mpatches.Patch(facecolor=FACE[m], edgecolor=EDGE[m],
                                linewidth=0.4, label=SHORT[m]) for m in OPEN]
    closed_p = [mpatches.Patch(facecolor=FACE[m], edgecolor=EDGE[m],
                                linewidth=bar_lw(m), label=SHORT[m]) for m in CLOSED]
    spacer   = mpatches.Patch(visible=False, label='')
    ax.legend(handles=open_p + [spacer] + closed_p,
              labels=[SHORT[m] for m in OPEN] + [''] + [SHORT[m] for m in CLOSED],
              loc='upper right', ncol=2, framealpha=0.92, edgecolor='#CCCCCC',
              title='  Open (teal)         Closed (amber)', title_fontsize=8.5)

    fig.tight_layout()
    fig.savefig(os.path.join('plots','fig1_stability_by_variant.png'),
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('  Saved: plots/fig1_stability_by_variant.png')


# ----- FIGURE 2 : METRICS COMPARISON --------------------------------------
# FIX: removed "Surface-Semantic Gap ~0.54" annotation
# FIX: updated title to reflect accurate claim about cosine specifically

def fig2(d):
    BW   = 0.17
    GG   = 0.28
    GW   = len(METRICS) * BW
    step = GW + GG
    grp  = np.arange(len(MODELS)) * step

    fig, ax = plt.subplots(figsize=(16, 6))

    gap_x = (grp[2] + grp[3]) / 2
    ax.axvspan(-0.4, gap_x, color='#2E86C1', alpha=0.04, zorder=0)
    ax.axvspan(gap_x, grp[-1] + GW + 0.3, color='#C97132', alpha=0.04, zorder=0)

    mpat = []
    for mi, met in enumerate(METRICS):
        xs   = grp + mi * BW
        avgs = [float(np.mean([g(d,m,'stability',v,met)[0] for v in VARIANTS]))
                for m in MODELS]
        ci_v = [float(np.mean([g(d,m,'stability',v,met)[1] for v in VARIANTS]))
                for m in MODELS]
        ax.bar(xs, avgs, BW,
               facecolor=MCOL[met], edgecolor='white', linewidth=0.3,
               alpha=0.90, zorder=2)
        ax.errorbar(xs, avgs, yerr=ci_v, fmt='none',
                    ecolor='#555555', capsize=1.5,
                    elinewidth=0.6, capthick=0.6, zorder=3)
        mpat.append(mpatches.Patch(facecolor=MCOL[met], edgecolor='white',
                                    linewidth=0.3, label=MLAB[met]))

    # FIX: removed "Surface-Semantic Gap ~0.54" annotation entirely
    # Instead annotate cosine drop specifically on Gemini (largest drop model)
    gemini_idx = MODELS.index('google/gemini-3-flash-preview')
    cos_v1 = g(d, 'google/gemini-3-flash-preview', 'stability', 'V1_Wh_Question', 'cosine')[0]
    cos_v3 = g(d, 'google/gemini-3-flash-preview', 'stability', 'V3_Declarative', 'cosine')[0]
    cos_mi = METRICS.index('cosine')
    x_v1 = grp[gemini_idx] + cos_mi * BW
    ax.annotate('Cosine drops\nmost with V3\n(see Fig. 1)',
                xy=(x_v1, cos_v3 + 0.01),
                xytext=(x_v1 + 0.55, cos_v3 - 0.06),
                fontsize=8, color='#922B21', fontweight='bold', ha='center',
                arrowprops=dict(arrowstyle='->', color='#922B21', lw=1.1,
                                connectionstyle='arc3,rad=0.2'))

    tick_x = grp + (GW - BW) / 2
    ax.set_xticks(tick_x)
    ax.set_xticklabels([SHORT[m] for m in MODELS], rotation=12, ha='right')
    ax.set_ylim(0.0, 1.06)
    ax.set_xlim(-0.45, grp[-1] + GW + 0.25)
    ax.set_ylabel('Stability Score  (avg across all 4 question types, 95% CI)')

    # FIX: updated title -- removed flawed absolute-scale gap claim
    ax.set_title(
        'Figure 2: Stability Across All 4 Evaluation Metrics\n'
        'Cosine (sentence-level direction) shows the most consistent V3 drop; '
        'BERTScore (deep semantics) barely changes.',
        pad=10, loc='left')
    ax.legend(handles=mpat, loc='upper right',
              framealpha=0.92, edgecolor='#CCCCCC', fontsize=9)

    ax.text(grp[1], 1.03, 'Open Models', ha='center', fontsize=8.5,
            color='#1A5276', fontweight='bold', alpha=0.7)
    ax.text(grp[5], 1.03, 'Closed Models', ha='center', fontsize=8.5,
            color='#784212', fontweight='bold', alpha=0.7)

    fig.tight_layout()
    fig.savefig(os.path.join('plots','fig2_metrics_comparison.png'),
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('  Saved: plots/fig2_metrics_comparison.png')


# ----- FIGURE 3 : INTER-VARIANT SIMILARITY HEATMAP -----------------------
# FIX: cmap changed from RdBu_r to RdBu (correct direction)
# FIX: renamed from "Divergence" to "Inter-Variant Similarity"
# FIX: "Most divergent" -> "Least similar"
# FIX: data key stays 'divergence' (that is the CSV column name)

def fig3(d):
    mat = np.array([[g(d, m, 'divergence', p, 'cosine')[0]
                     for m in MODELS] for p in PAIRS])

    fig, ax = plt.subplots(figsize=(14, 5.5))

    # FIX: RdBu_r -> RdBu so low values (most different) = RED, high values = BLUE
    im = ax.imshow(mat, cmap='RdBu', aspect='auto', vmin=0.77, vmax=0.93)

    for pi in range(len(PAIRS)):
        for mi in range(len(MODELS)):
            val  = mat[pi, mi]
            norm = (val - 0.77) / (0.93 - 0.77)
            tc   = 'white' if norm < 0.30 or norm > 0.78 else '#1C2833'
            ax.text(mi, pi, str(round(val, 3)),
                    ha='center', va='center', fontsize=9,
                    color=tc, fontweight='bold')

    hi = PAIRS.index('V2_Yes_No_vs_V3_Declarative')
    si = PAIRS.index('V3_Declarative_vs_V4_Imperative')

    ax.add_patch(plt.Rectangle((-0.5, hi - 0.5), len(MODELS), 1,
                                fill=False, edgecolor='#1C2833', lw=2.5, zorder=5))
    # FIX: "Most divergent" -> "Least similar"
    ax.text(len(MODELS) - 0.35, hi,
            'Least similar\n(5/7 models)',
            fontsize=7.5, color='#1C2833', va='center', ha='left', fontweight='bold')

    ax.add_patch(plt.Rectangle((-0.5, si - 0.5), len(MODELS), 1,
                                fill=False, edgecolor='#1A5276', lw=2.0,
                                linestyle='--', zorder=5))
    ax.text(len(MODELS) - 0.35, si,
            'Most similar\n(5/7 models)',
            fontsize=7.5, color='#1A5276', va='center', ha='left', fontweight='bold')

    ax.axvline(x=2.5, color='#AAAAAA', lw=1.5, linestyle='--', alpha=0.8)

    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([SHORT[m] for m in MODELS], rotation=15, ha='right')
    ax.set_yticks(range(len(PAIRS)))
    ax.set_yticklabels([PLAB[p] for p in PAIRS], fontsize=9.5)

    cbar = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.13)
    cbar.set_label(
        'Cosine Similarity Score\n'
        '(red = low similarity = outputs most different  |  '
        'blue = high similarity = outputs most similar)',
        fontsize=8.5)

    # FIX: renamed from "Divergence Heatmap" to "Similarity Heatmap"
    ax.set_title(
        'Figure 3: Inter-Variant Output Similarity Heatmap  (Cosine Similarity)\n'
        'How similar are outputs across question types? '
        'Blue = more similar, Red = more different.',
        pad=10, loc='left')
    clean_ax(ax)

    fig.tight_layout()
    fig.savefig(os.path.join('plots','fig3_similarity_heatmap.png'),
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('  Saved: plots/fig3_similarity_heatmap.png')


# ----- FIGURE 4 : OPEN VS CLOSED ------------------------------------------
# FIX: title softened -- descriptive for 7 models, not a general law

def fig4(d):
    avgs = {}
    cis  = {}
    for m in MODELS:
        vals = [g(d,m,'stability',v,'cosine')[0] for v in VARIANTS]
        ci_v = [g(d,m,'stability',v,'cosine')[1] for v in VARIANTS]
        avgs[m] = float(np.mean(vals))
        cis[m]  = float(np.mean(ci_v))

    xpos = [0,1,2, 4,5,6,7]
    fig, ax = plt.subplots(figsize=(12, 6))

    for xi, m in zip(xpos, MODELS):
        ax.bar(xi, avgs[m], 0.65,
               facecolor=FACE[m], edgecolor=EDGE[m], linewidth=bar_lw(m),
               alpha=0.90, zorder=2)
        ax.errorbar(xi, avgs[m], yerr=cis[m], fmt='none',
                    ecolor='#333333', capsize=3,
                    elinewidth=0.8, capthick=0.8, zorder=3)

    ax.axvspan(-0.5, 2.5, color='#2E86C1', alpha=0.05, zorder=0)
    ax.axvspan(3.5,  7.5, color='#C97132', alpha=0.05, zorder=0)

    om = float(np.mean([avgs[m] for m in OPEN]))
    cm = float(np.mean([avgs[m] for m in CLOSED]))
    ax.hlines(om, -0.35, 2.35, colors='#1A5276', lw=1.5, linestyles='--', alpha=0.8)
    ax.hlines(cm,  3.65, 7.35, colors='#784212', lw=1.5, linestyles='--', alpha=0.8)

    ax.text(1.0, 0.565, 'OPEN MODELS',
            ha='center', fontsize=9.5, color='#1A5276', fontweight='bold', alpha=0.8)
    ax.text(5.5, 0.565, 'CLOSED MODELS',
            ha='center', fontsize=9.5, color='#784212', fontweight='bold', alpha=0.8)
    ax.text(-0.3, om + 0.005, 'mean = ' + str(round(om,4)),
            fontsize=8, color='#1A5276', va='bottom')
    ax.text(7.35, cm + 0.005, 'mean = ' + str(round(cm,4)),
            fontsize=8, color='#784212', va='bottom', ha='right')

    bx1, bx2, by = 1.0, 5.5, 0.983
    ax.annotate('', xy=(bx2, by), xytext=(bx1, by),
                arrowprops=dict(arrowstyle='<->', color='#1C2833', lw=1.2))
    ax.text((bx1+bx2)/2, by + 0.007,
            'p = 5.58e-78  (+8.7% for these 7 models)',
            ha='center', va='bottom', fontsize=9.5,
            fontweight='bold', color='#1C2833')

    ax.set_xticks(xpos)
    ax.set_xticklabels([SHORT[m] for m in MODELS], rotation=12, ha='right')
    ax.set_xlim(-0.7, 7.7)
    ax.set_ylim(0.55, 1.01)
    ax.set_ylabel('Average Cosine Stability  (all 4 question types, 95% CI)')

    # FIX: softened -- "for these seven models" not a general law
    ax.set_title(
        'Figure 4: Stability by Model Group  (Open vs Closed, for these 7 models)\n'
        'Closed models show 8.7% higher stability on average -- '
        'a descriptive result, not a general law.',
        pad=10, loc='left')

    fig.tight_layout()
    fig.savefig(os.path.join('plots','fig4_open_vs_closed.png'),
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('  Saved: plots/fig4_open_vs_closed.png')


# ----- FIGURE 5 : P-VALUE HEATMAP ----------------------------------------
# No changes needed

def fig5(pvals):
    pair_comps = [
        'V1_Wh_Question_vs_V2_Yes_No',
        'V1_Wh_Question_vs_V3_Declarative',
        'V1_Wh_Question_vs_V4_Imperative',
        'V2_Yes_No_vs_V3_Declarative',
        'V2_Yes_No_vs_V4_Imperative',
        'V3_Declarative_vs_V4_Imperative',
    ]
    pcomp_lab = ['Wh vs YN','Wh vs Decl','Wh vs Imp',
                 'YN vs Decl','YN vs Imp','Decl vs Imp']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5),
                                    gridspec_kw={'width_ratios':[2,1]})

    # Left panel: within-variant stability (cosine)
    mat1 = np.zeros((len(MODELS), len(pair_comps)))
    sig1 = np.zeros((len(MODELS), len(pair_comps)), dtype=bool)

    for row in pvals:
        if row['test_group'] != 'within_variant_stability': continue
        if row['metric']     != 'cosine': continue
        mi = next((i for i,m in enumerate(MODELS) if SHORT[m]==row['model']), None)
        ci = next((i for i,c in enumerate(pair_comps) if c==row['comparison']), None)
        if mi is not None and ci is not None:
            mat1[mi, ci] = min(-math.log10(row['p_raw'] + 1e-300), 50.0)
            sig1[mi, ci] = row['significant'] == 'YES'

    im1 = ax1.imshow(mat1, cmap='GnBu', aspect='auto', vmin=0, vmax=50)
    for ri in range(len(MODELS)):
        for ci in range(len(pair_comps)):
            v = mat1[ri, ci]
            if not sig1[ri, ci]:
                ax1.text(ci, ri, 'ns', ha='center', va='center',
                         fontsize=8.5, color='#AAAAAA', fontweight='bold')
            else:
                lbl = '{:.0f}'.format(v)
                tc  = 'white' if v > 32 else '#1C2833'
                ax1.text(ci, ri, lbl, ha='center', va='center',
                         fontsize=8, color=tc, fontweight='bold')

    ax1.set_xticks(range(len(pair_comps)))
    ax1.set_xticklabels(pcomp_lab, rotation=35, ha='right', fontsize=8.5)
    ax1.set_yticks(range(len(MODELS)))
    ax1.set_yticklabels([SHORT[m] for m in MODELS], fontsize=8.5)
    plt.colorbar(im1, ax=ax1, shrink=0.85).set_label('-log10(p)  [capped at 50]', fontsize=8.5)
    ax1.set_title('Within-Variant Stability Tests (cosine)\nCell = -log10(p); ns = not significant (p > 0.05)',
                  fontsize=10, fontweight='bold')
    clean_ax(ax1)

    # Right panel: open vs closed
    mat2 = np.zeros((len(METRICS), len(VARIANTS)))
    sig2 = np.zeros((len(METRICS), len(VARIANTS)), dtype=bool)

    for row in pvals:
        if row['test_group'] != 'open_vs_closed': continue
        mi = next((i for i,m in enumerate(METRICS) if m==row['metric']), None)
        vi = next((i for i,v in enumerate(VARIANTS) if v==row['comparison']), None)
        if mi is not None and vi is not None:
            mat2[mi, vi] = min(-math.log10(row['p_raw'] + 1e-300), 80.0)
            sig2[mi, vi] = row['significant'] == 'YES'

    im2 = ax2.imshow(mat2, cmap='GnBu', aspect='auto', vmin=0, vmax=80)
    for ri in range(len(METRICS)):
        for ci in range(len(VARIANTS)):
            v = mat2[ri, ci]
            if not sig2[ri, ci]:
                ax2.text(ci, ri, 'ns', ha='center', va='center',
                         fontsize=8.5, color='#AAAAAA', fontweight='bold')
            else:
                lbl = '{:.0f}'.format(v)
                tc  = 'white' if v > 45 else '#1C2833'
                ax2.text(ci, ri, lbl, ha='center', va='center',
                         fontsize=9, color=tc, fontweight='bold')

    vlabs_short = ['Wh-Q','Yes/No','Decl.','Imp.']
    ax2.set_xticks(range(len(VARIANTS)))
    ax2.set_xticklabels(vlabs_short, fontsize=8.5)
    ax2.set_yticks(range(len(METRICS)))
    ax2.set_yticklabels([MLAB[m] for m in METRICS], fontsize=8.5)
    plt.colorbar(im2, ax=ax2, shrink=0.85).set_label('-log10(p)', fontsize=8.5)
    ax2.set_title('Open vs Closed Tests\nAll 16 tests significant (100%)',
                  fontsize=10, fontweight='bold')
    clean_ax(ax2)

    fig.suptitle(
        'Figure 5: Statistical Significance Heatmaps  (Benjamini-Hochberg FDR, alpha = 0.05)\n'
        '576 of 730 tests (78.9%) are statistically confirmed -- where is the evidence strongest?',
        fontsize=12, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join('plots','fig5_pvalue_heatmap.png'),
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('  Saved: plots/fig5_pvalue_heatmap.png')


# ----- FIGURE 6 : MC vs CL CONVERGENCE -----------------------------------
# FIX: "inflate divergence" -> "inflate inter-variant similarity scores"

def fig6(mc, cl):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                    gridspec_kw={'width_ratios':[1,2]})

    def pcts(rows):
        n = max(len(rows), 1)
        c = Counter(r['convergence_type'] for r in rows)
        return {ct: c.get(ct,0)/n for ct in CTYPES}

    mp = pcts(mc)
    cp = pcts(cl)

    bmc, bcl = 0.0, 0.0
    for ct in CTYPES:
        vm = mp[ct]; vc = cp[ct]
        ax1.bar(0, vm, 0.45, bottom=bmc,
                facecolor=CCOL[ct], edgecolor='white', lw=0.5, label=CLAB[ct])
        ax1.bar(1, vc, 0.45, bottom=bcl,
                facecolor=CCOL[ct], edgecolor='white', lw=0.5)
        tc_mc = 'white' if ct != 'no_answer_detected' else '#333333'
        tc_cl = 'white' if ct != 'no_answer_detected' else '#333333'
        if vm > 0.04:
            ax1.text(0, bmc + vm/2, str(round(vm*100,1))+'%',
                     ha='center', va='center', fontsize=10,
                     fontweight='bold', color=tc_mc)
        if vc > 0.04:
            ax1.text(1, bcl + vc/2, str(round(vc*100,1))+'%',
                     ha='center', va='center', fontsize=10,
                     fontweight='bold', color=tc_cl)
        bmc += vm; bcl += vc

    mfc = mp['FULL_CONVERGENCE']
    cfc = cp['FULL_CONVERGENCE']
    # FIX: "divergence scores" -> "inter-variant similarity scores"
    ax1.annotate('46.4% -- inflates\ninter-variant similarity scores',
                 xy=(0, mfc/2),
                 xytext=(-0.4, mfc/2 + 0.12),
                 fontsize=8.5, color='#0A3A56', fontweight='bold', ha='center',
                 arrowprops=dict(arrowstyle='->', color='#0A3A56', lw=1.1))
    ax1.annotate('only 2.6%',
                 xy=(1, cfc/2),
                 xytext=(1.45, cfc/2 + 0.14),
                 fontsize=8.5, color='#0A3A56', fontweight='bold', ha='left',
                 arrowprops=dict(arrowstyle='->', color='#0A3A56', lw=1.1))

    ax1.set_xticks([0,1])
    ax1.set_xticklabels(['MC Tasks\n(19 tasks, 1,330 inst.)',
                          'CL Tasks\n(34 tasks, 2,380 inst.)'], fontsize=9.5)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel('Proportion of Instances')
    ax1.set_title('Overall Convergence\nDistribution', fontsize=10, fontweight='bold')
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2,
               framealpha=0.9, edgecolor='#CCCCCC', fontsize=8.5)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.grid(False)

    mc_keys = list(SHORT_MC.keys())
    labs    = [SHORT_MC[k] for k in mc_keys]
    mc_fc   = [sum(1 for r in mc if r['model']==k and
                   r['convergence_type']=='FULL_CONVERGENCE') /
               max(sum(1 for r in mc if r['model']==k), 1) * 100
               for k in mc_keys]
    cl_fc   = [sum(1 for r in cl if r['model']==k and
                   r['convergence_type']=='FULL_CONVERGENCE') /
               max(sum(1 for r in cl if r['model']==k), 1) * 100
               for k in mc_keys]

    x2  = np.arange(len(labs))
    bw  = 0.35
    ax2.bar(x2 - bw/2, mc_fc, bw,
            facecolor='#1A5276', alpha=0.85,
            edgecolor='white', lw=0.5, label='MC Tasks')
    ax2.bar(x2 + bw/2, cl_fc, bw,
            facecolor='#76D7C4', alpha=0.85,
            edgecolor='white', lw=0.5, label='CL Tasks')

    for xi, (mv, cv) in enumerate(zip(mc_fc, cl_fc)):
        ax2.text(xi - bw/2, mv + 0.4, str(round(mv,1))+'%',
                 ha='center', va='bottom', fontsize=7.5, color='#1A5276')
        if cv > 0.3:
            ax2.text(xi + bw/2, cv + 0.4, str(round(cv,1))+'%',
                     ha='center', va='bottom', fontsize=7.5, color='#076B60')

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labs, rotation=15, ha='right')
    ax2.set_ylabel('Full Convergence Rate (%)')
    ax2.set_title('Full Convergence Rate per Model\n(lower = framing more often changes the answer)',
                  fontsize=10, fontweight='bold')
    ax2.legend(framealpha=0.9, edgecolor='#CCCCCC', fontsize=9)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    # FIX: "inflate divergence" -> "inflate inter-variant similarity scores"
    fig.suptitle(
        'Figure 6: MC vs Classification Task Convergence Analysis\n'
        'MC tasks inflate inter-variant similarity scores by 9.2% -- '
        'CL tasks give the real framing-sensitivity signal',
        fontsize=12, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join('plots','fig6_mc_cl_convergence.png'),
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('  Saved: plots/fig6_mc_cl_convergence.png')


# ----- MAIN ----------------------------------------------------------------

def main():
    print('=' * 55)
    print('  DIRECTED STUDY -- ACADEMIC VISUALIZATION SUITE')
    print('=' * 55)
    print('\nLoading data...')
    d   = load_summary()
    pvs = load_pvals()
    mc  = load_conv('mc_convergence_report.csv')
    cl  = load_conv('cl_convergence_report.csv')
    print('  Summary: ' + str(len(d)) + ' rows')
    print('  P-vals : ' + str(len(pvs)) + ' rows')
    print('  MC conv: ' + str(len(mc)) + ' rows')
    print('  CL conv: ' + str(len(cl)) + ' rows')

    print('\nGenerating figures (order matches paper sections)...')
    print('[1/6] Figure 1 -- Stability by Variant');      fig1(d)
    print('[2/6] Figure 2 -- Metrics Comparison');        fig2(d)
    print('[3/6] Figure 3 -- Inter-Variant Similarity');  fig3(d)
    print('[4/6] Figure 4 -- Open vs Closed');            fig4(d)
    print('[5/6] Figure 5 -- P-value Heatmap');           fig5(pvs)
    print('[6/6] Figure 6 -- MC vs CL Convergence');      fig6(mc, cl)

    print()
    print('=' * 55)
    print('  Done. All 6 figures saved to: plots/')
    print('  Figure numbering matches paper section order.')
    print('=' * 55)

if __name__ == '__main__':
    main()
