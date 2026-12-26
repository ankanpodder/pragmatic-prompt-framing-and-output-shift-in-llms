"""
config.py
──────────
All settings for the full-scale experiment.
Change things HERE only — nowhere else.
"""

# ── MODEL TO RUN THIS SESSION ─────────────────────────────────────────────────
# Run one model at a time. Change this, save, then run collect_data.py.
# After one model finishes, change to the next and run again.
MODEL_TO_RUN = "qwen/qwen3-8b"

# ── ALL 3 OPEN MODELS — OpenRouter model IDs ──────────────────────────────────
# IMPORTANT: verify these IDs at https://openrouter.ai/models before running.
# Search by model name and copy the exact ID shown.
ALL_MODELS = [
    "openai/gpt-4o-mini",                        # GPT-4o-mini
    "qwen/qwen3-8b",                             # Qwen 3-8B
    "google/gemini-3-flash-preview",             # Gemma 3-flash-preview
    "deepseek/deepseek-v3.2"                     # DeepSeek V3.2
]

# ── OPENROUTER SETTINGS ───────────────────────────────────────────────────────
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
TEMPERATURE         = 0.7
MAX_TOKENS          = 400      # max output tokens per response

# ── EXPERIMENT SETTINGS ───────────────────────────────────────────────────────
N_INSTANCES      = 10    # instances sampled per task
RUNS_PER_VARIANT = 8     # repeats of each question
RANDOM_SEED      = 42

# ── ALL 53 TASK IDs ───────────────────────────────────────────────────────────
ALL_TASK_IDS = [
    # Multiple-choice (19)
    "task065", "task069", "task070", "task190", "task213", "task214",
    "task220", "task296", "task297", "task385", "task580", "task1297",
    "task1387", "task1419", "task1420", "task1421", "task1423",
    "task1612", "task1678",
    # Classification (34)
    "task050", "task114", "task133", "task155", "task158", "task161",
    "task162", "task163", "task279", "task280", "task286", "task316",
    "task317", "task319", "task320", "task322", "task323", "task325",
    "task326", "task327", "task328", "task335", "task337", "task607",
    "task608", "task609", "task904", "task905", "task1186", "task1283",
    "task1284", "task1347", "task1502", "task1724",
]

# ── FILE PATHS ────────────────────────────────────────────────────────────────
DATA_PATH      = "all_53_tasks_raw.json"
RAW_OUTPUT_CSV = "results_raw.csv"
STABILITY_CSV  = "results_stability.csv"
DIVERGENCE_CSV = "results_divergence.csv"
SUMMARY_CSV    = "results_summary.csv"

# ── EMBEDDING MODEL (for cosine similarity in analysis) ───────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
