# -*- coding: utf-8 -*-
"""
collect_data.py
----------------
FULL-SCALE DATA COLLECTION -- Open Models via OpenRouter API
NOW WITH PARALLEL CALLS (5x faster, same cost)

Total per model: 53 tasks x 10 instances x 4 variants x 8 repeats = 16,960 calls
Estimated time with 5 parallel workers: ~4-5 hours per model
Estimated cost: ~$5 per model (same as before -- cost = tokens, not speed)

Before running:
  1. Make sure api_key.py has your OpenRouter API key
  2. Make sure all_53_tasks_raw.json is in this folder
  3. Test first: python collect_data.py --test

Run:
  python collect_data.py
"""

import json
import random
import csv
import time
import os
import sys
import requests
import threading
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

from config import (
    MODEL_TO_RUN, OPENROUTER_BASE_URL, TEMPERATURE, MAX_TOKENS,
    N_INSTANCES, RUNS_PER_VARIANT, RANDOM_SEED,
    ALL_TASK_IDS, DATA_PATH, RAW_OUTPUT_CSV
)
from api_key import OPENROUTER_API_KEY

# How many calls to send at the same time.
# 5 is safe for OpenRouter paid tier.
# Increase to 8-10 if you want even faster (risky -- may hit rate limits).
MAX_WORKERS = 5


# -- THE 4 UNIVERSAL SEMANTIC VARIANTS ----------------------------------------
# Same 4 question templates applied to EVERY task instance.
# Professor confirmed: use fixed universal questions.

def build_variants(content):
    return {
        "V1_Wh_Question": (
            content + "\n\n"
            "What is the appropriate response to the above content?"
        ),
        "V2_Yes_No": (
            content + "\n\n"
            "Can the above content be answered or addressed? "
            "If yes, provide the response."
        ),
        "V3_Declarative": (
            content + "\n\n"
            "The above content has a specific correct response."
        ),
        "V4_Imperative": (
            content + "\n\n"
            "Read the above carefully and provide the appropriate response."
        ),
    }


# -- OPENROUTER API CALL -------------------------------------------------------

def call_openrouter(prompt, model=MODEL_TO_RUN):
    """Send one prompt to OpenRouter. Returns full raw text, unchanged."""
    headers = {
        "Authorization": "Bearer " + OPENROUTER_API_KEY,
        "Content-Type": "application/json",
        "HTTP-Referer": "https://western.ca/directed-study",
        "X-Title": "Directed Study -- Semantic Prompt Variation",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
    }
    try:
        r = requests.post(
            OPENROUTER_BASE_URL,
            headers=headers,
            json=payload,
            timeout=120
        )
        r.raise_for_status()
        data = r.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        return content.strip() if content else "[ERROR: empty response]"
    except requests.exceptions.Timeout:
        return "[ERROR: timeout]"
    except requests.exceptions.HTTPError as e:
        return "[ERROR: HTTP " + str(e.response.status_code) + "]"
    except Exception as e:
        return "[ERROR: " + str(e) + "]"


# -- CONNECTION TEST -----------------------------------------------------------

def test_connection():
    print("Testing connection to OpenRouter...")
    print("  Model: " + MODEL_TO_RUN)
    output = call_openrouter("Say hello in exactly one sentence.")
    if output.startswith("[ERROR"):
        print("  FAILED: " + output)
        print("\n  Check:")
        print("  1. Your API key in api_key.py")
        print("  2. The model ID in config.py")
        return False
    print("  SUCCESS: " + output[:80] + "...")
    print("  Connection working.\n")
    return True


# -- RESUME LOGIC --------------------------------------------------------------

def load_completed(csv_path):
    """Load already-done rows so we can skip them."""
    completed = set()
    if not os.path.exists(csv_path):
        return completed
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (
                row.get("model", ""),
                row.get("task_id", ""),
                row.get("instance_idx", ""),
                row.get("variant", ""),
                row.get("run_number", ""),
            )
            completed.add(key)
    return completed


# -- SAMPLE INSTANCES ----------------------------------------------------------

def sample_instances(task_data):
    instances = task_data.get("Instances", [])
    eval_pool = instances[1:]   # skip index 0 (one-shot demo)
    if len(eval_pool) < N_INSTANCES:
        return eval_pool
    rng = random.Random(RANDOM_SEED)
    return rng.sample(eval_pool, N_INSTANCES)


# -- MAIN ----------------------------------------------------------------------

def main():
    if "--test" in sys.argv:
        success = test_connection()
        if success:
            print("Ready to run full experiment.")
        return

    print("=" * 70)
    print("  DIRECTED STUDY -- FULL SCALE DATA COLLECTION (OpenRouter)")
    print("  Model: " + MODEL_TO_RUN)
    total = len(ALL_TASK_IDS) * N_INSTANCES * 4 * RUNS_PER_VARIANT
    print("  Total calls this run: " + str(total))
    print("  Parallel workers: " + str(MAX_WORKERS))
    print("  Estimated time: ~" + str(round(total * 5 / MAX_WORKERS / 3600, 1)) + " hours")
    print("=" * 70)

    # Test connection first
    if not test_connection():
        return

    # Load dataset
    print("Loading " + DATA_PATH + "...")
    with open(DATA_PATH, encoding="utf-8") as f:
        all_tasks = json.load(f)
    print("  Loaded " + str(len(all_tasks)) + " tasks.\n")

    # Load already-completed rows
    completed = load_completed(RAW_OUTPUT_CSV)
    if completed:
        print("  Resuming -- " + str(len(completed)) + " rows already done.\n")

    # Open CSV in append mode
    file_exists = os.path.exists(RAW_OUTPUT_CSV)
    csv_file = open(RAW_OUTPUT_CSV, "a", newline="", encoding="utf-8")
    fieldnames = [
        "model", "task_id", "instance_idx", "variant",
        "run_number", "raw_output", "timestamp"
    ]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    if not file_exists or os.path.getsize(RAW_OUTPUT_CSV) == 0:
        writer.writeheader()
        csv_file.flush()

    # Thread-safe lock for CSV writing and progress counting
    write_lock    = threading.Lock()
    progress_lock = threading.Lock()
    counters      = {"done": 0, "errors": 0, "skipped": 0}
    start_time    = time.time()

    # Build the full list of jobs to run (skipping already completed)
    jobs = []
    for task_id in ALL_TASK_IDS:
        if task_id not in all_tasks:
            continue
        instances = sample_instances(all_tasks[task_id])
        for inst_idx, instance in enumerate(instances):
            content  = instance.get("input", "").strip()
            variants = build_variants(content)
            for variant_name, prompt in variants.items():
                for run_num in range(1, RUNS_PER_VARIANT + 1):
                    key = (MODEL_TO_RUN, task_id, str(inst_idx), variant_name, str(run_num))
                    if key in completed:
                        counters["skipped"] += 1
                        continue
                    jobs.append({
                        "task_id"      : task_id,
                        "inst_idx"     : inst_idx,
                        "variant_name" : variant_name,
                        "run_num"      : run_num,
                        "prompt"       : prompt,
                    })

    total_jobs = len(jobs)
    print("  Jobs to run: " + str(total_jobs) + "  (skipped: " + str(counters["skipped"]) + ")\n")

    def run_job(job):
        """Run one API call -- executed in a thread pool worker."""
        output = call_openrouter(job["prompt"])
        return job, output

    # Run all jobs in parallel
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(run_job, job): job for job in jobs}

        for future in as_completed(futures):
            job, output = future.result()

            # Thread-safe progress update
            with progress_lock:
                counters["done"] += 1
                if output.startswith("[ERROR"):
                    counters["errors"] += 1
                done      = counters["done"]
                elapsed   = time.time() - start_time
                avg_sec   = elapsed / done if done > 0 else 5
                remaining = int(avg_sec * (total_jobs - done))
                eta       = str(timedelta(seconds=remaining))

            print(
                "  [" + str(done).rjust(5) + "/" + str(total_jobs) + "] " +
                job["task_id"] + " | inst" + str(job["inst_idx"]) + " | " +
                job["variant_name"] + " | run" + str(job["run_num"]) +
                " | ETA " + eta +
                (" -- ERROR" if output.startswith("[ERROR") else " -- done.")
            )

            # Thread-safe CSV write
            with write_lock:
                writer.writerow({
                    "model"        : MODEL_TO_RUN,
                    "task_id"      : job["task_id"],
                    "instance_idx" : job["inst_idx"],
                    "variant"      : job["variant_name"],
                    "run_number"   : job["run_num"],
                    "raw_output"   : output,
                    "timestamp"    : datetime.now().isoformat(),
                })
                csv_file.flush()

    csv_file.close()

    print("\n" + "=" * 70)
    print("  DONE -- " + MODEL_TO_RUN)
    print("  Completed : " + str(counters["done"]))
    print("  Errors    : " + str(counters["errors"]))
    print("  Saved to  : " + RAW_OUTPUT_CSV)
    next_models = [m for m in [
        "meta-llama/llama-3.1-8b-instruct",
        "mistralai/mistral-7b-instruct",
        "google/gemma-4-26b-a4b-it",
    ] if m != MODEL_TO_RUN]
    if next_models:
        print("\n  NEXT: set MODEL_TO_RUN = '" + next_models[0] + "'")
        print("        in config.py and run again.")
    print("=" * 70)


if __name__ == "__main__":
    main()
