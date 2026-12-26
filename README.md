# Pragmatic Prompt Framing and Output Shift in LLMs

How does asking for the *same task* in four different ways change what a language model gives back?

This repository contains the code, results, figures and write-up for a directed study measuring how **pragmatic framing** — the kind of speech act a prompt performs — shifts the output distributions of seven large language models.

**Ankan Podder** and **Dr. Umair Rehman**, Department of Computer Science, Western University, London, Ontario, Canada.

---

## The question

Four prompt templates were appended to each task instance. The task content was identical every time; only the form of the request changed:

| Variant | Framing | Example form |
|---|---|---|
| **V1** | Wh-Question | *What is the answer?* |
| **V2** | Yes/No | *Is this the answer?* |
| **V3** | Declarative | *State the answer.* |
| **V4** | Imperative | *Give the answer.* |

These four framings are **not** semantically equivalent requests. They are different communicative acts aimed at the same underlying task, which is the point of the study: if a model were purely a task-solver, the framing should not matter much. It does.

## Design

- **Dataset** — a 53-task subset of Super-NaturalInstructions: 19 multiple-choice (MC) and 34 classification (CL) tasks
- **Models** — 7, accessed through the OpenRouter API
- **Sampling** — 8 runs per condition at temperature 0.7, seed 42
- **Scale** — 118,720 API calls, 19 errors (0.016%)
- **Metrics** — cosine similarity (all-MiniLM-L6-v2), BERTScore F1 (RoBERTa-large), ROUGE-L, Jaccard
- **Statistics** — Wilcoxon signed-rank and Mann-Whitney U, with Benjamini-Hochberg FDR correction applied across all 730 tests at once (α = 0.05)

Two measures are reported throughout, and they are different things:

- **Intra-variant stability** — how similar a model's 8 runs of the *same* framing are to each other, averaged over all 28 run pairs. Higher means more self-consistent.
- **Inter-variant similarity** — how similar outputs are *between two different framings*. Higher means the two framings produced more alike output.

## Findings

**1. Declarative framing is the least stable.** In 6 of the 7 models, V3 (Declarative) produced the lowest intra-variant stability. Mistral Nemo is the exception, and its difference is not statistically significant (p = 0.454).

| Model | Overall cosine stability | V3 below next-lowest framing |
|---|---|---|
| Claude Haiku 4.5 | 0.8563 | 0.0168 |
| GPT-4o mini | 0.8490 | 0.0157 |
| Gemma 4 26B A4B | 0.8490 | 0.0190 |
| Gemini 3 Flash | 0.8406 | 0.0662 |
| DeepSeek V3.2 | 0.7810 | 0.0579 |
| Mistral Nemo | 0.7667 | −0.0054 |
| Llama 3.1 8B | 0.6803 | 0.0341 |

*Overall* is the mean of the four framings. The second column is V3 subtracted from the **lowest of the other three framings** — a deliberately conservative baseline, measuring how far V3 falls below even the next-worst framing rather than below the best one. A negative value means V3 was not the lowest.

GPT-4o mini and Gemma 4 26B A4B are not tied: they separate in the fifth decimal (0.84903 against 0.84895).

**2. Open-weight models were less stable than closed-API models, for the seven models evaluated here.** Mean stability 0.7653 against 0.8317 — a gap of 0.0664, significant in all 16 tests. This grouping is by *access method*, not by license: DeepSeek V3.2 has MIT-licensed weights but was accessed through a closed API, and is grouped accordingly. With n = 7 this is a description of these models, not a general law about open versus closed releases.

**3. The effect lives in the task, not just the model.** Multiple-choice tasks, where the valid answer space is fully constrained, were far more stable than classification tasks (0.8554 against 0.7741). Full convergence — all four framings and all eight runs agreeing — occurred in 617 of 1,330 MC instances (46.4%) but only 63 of 2,380 CL instances (2.6%).

**4. Models differ in how much framing moves them.** Taking each model's lowest inter-variant similarity as a sensitivity score, Gemini 3 Flash was the most framing-sensitive (0.7802) and Claude Haiku 4.5 the most robust (0.8833).

Across the whole battery, 576 of 730 tests (78.9%) were significant after correction.

> A note on p-values: a p-value is the probability of observing a result at least this extreme *if the null hypothesis were true*. It is not the probability that the finding is correct.

## Principal limitation

**Task definitions were not included in the prompts.** Super-NaturalInstructions ships each task with a definition explaining what the task is; those definitions were omitted, so models saw the instance and the framing suffix but not the task specification.

This means framing effects and task ambiguity are **confounded**. When a model's output shifts under a different framing, this design cannot separate "the framing changed the response" from "the task was underspecified and the framing filled the gap." Every result here should be read with that in mind. Including the definitions is the first fix for any follow-up.

Three further limitations: the four templates were appended as a fixed universal suffix rather than integrated naturally into each task; seven models is a small sample for any model-level claim; and no mechanistic or representational analysis was performed, so the results describe behaviour without explaining it.

## Repository layout

```
code/        collection, analysis, statistics, figure and table generation
figures/     the six figures reported in the paper
results/     derived CSVs — stability, inter-variant similarity, p-values, convergence
documents/   paper, presentation, speaker notes, full tables and appendix
```

### `code/`
| File | Purpose |
|---|---|
| `collect_data.py` | queries all models across all tasks and framings |
| `config.py` | model IDs, endpoint, experiment settings, the 53 task IDs |
| `api_key.example.py` | key template — copy to `api_key.py` and add your own key |
| `analyze_results.py`, `colab_analyze.py` | similarity metrics |
| `compute_pvalues.py` | all 730 tests with BH correction |
| `check_convergence.py`, `check_mc_convergence.py` | convergence reports |
| `find_divergent_mc.py` | MC instances where framings disagreed |
| `extract_samples.py`, `extraction_utils.py` | qualitative sampling |
| `visualize_final.py` | all figures |
| `generate_all_tables.py` | all tables and the appendix |
| `LLM_Output_Explorer.ipynb` | interactive inspection of outputs |

### `results/`
| File | Records |
|---|---|
| `results_summary.csv` | 280 — per model × framing aggregates |
| `results_stability.csv` | 3,709 — intra-variant stability, all four metrics |
| `results_divergence.csv` | 3,709 — inter-variant similarity, all four metrics |
| `pvalue_results.csv` | 730 — every test, raw and corrected |
| `mc_convergence_report.csv` | 1,330 |
| `cl_convergence_report.csv` | 2,380 |
| `divergent_mc_instances_all.csv` | 479 |
| `sample_outputs.csv` | 2,240 — 10 instances × 7 models × 4 framings × 8 runs |
| `sample_passages.csv` | 10 — the sampled source passages |

Filenames containing `divergence` are historical; the column semantics are inter-variant *similarity*, where higher values mean framings produced more alike output.

## Reproducing

```bash
pip install -r code/requirements.txt
cp code/api_key.example.py code/api_key.py   # then add your OpenRouter key
python code/collect_data.py                  # ~118,720 API calls
python code/colab_analyze.py
python code/compute_pvalues.py
python code/visualize_final.py
python code/generate_all_tables.py
```

Collection is the expensive step. If you only want to re-analyse, the derived CSVs in `results/` are enough for every figure and table.

Note that the scripts expect to find their data files alongside them; adjust paths for this repository's folder layout.

## Data availability

Two raw files are **not** included here:

- `results_raw.csv` — every individual model response (92 MB)
- `all_53_tasks_raw.json` — the full task set as collected (68 MB)

Both exceed what belongs in a public repository, and the raw generations are withheld pending publication. They are available on reasonable request — open an issue or email `apodder2@uwo.ca`.

Everything needed to verify the reported numbers is in `results/`.

## Citation

```bibtex
@misc{podder2026pragmatic,
  author = {Podder, Ankan and Rehman, Umair},
  title  = {Pragmatic Prompt Framing and Output Distribution Shifts
            in Large Language Models: A Multi-Model, Multi-Metric
            Empirical Study},
  year   = {2026},
  note   = {Directed study, Department of Computer Science,
            Western University},
  howpublished = {\url{https://github.com/ankanpodder/pragmatic-prompt-framing-and-output-shift-in-llms}}
}
```

## Acknowledgement

Carried out as a directed study in the Department of Computer Science, Western University. Model access was obtained through the OpenRouter API.
