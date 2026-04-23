"""
Autoresearch-lite: Automated ML experiment loop.

Follows Karpathy's autoresearch design:
1. LLM reads train.py + program.md + results history
2. LLM proposes a modification to train.py
3. Modification is applied and committed
4. train.py is executed
5. Results are parsed and logged to results.tsv
6. If improved: keep. Otherwise: git reset.
7. Repeat.

Output: results.tsv (Karpathy-compatible format)
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import anthropic

from nrr_integration import (
    check_with_nrr,
    load_nrr_repo,
    log_nrr_decision,
    summarize_log,
)


REPO_DIR = Path(__file__).parent
TRAIN_PY = REPO_DIR / "train.py"
PROGRAM_MD = REPO_DIR / "program.md"
RESULTS_TSV = REPO_DIR / "results.tsv"
BEST_CHECKPOINT = REPO_DIR / "best_train.py"

# Maximum NRR re-proposal retries when verdict is "avoid"
MAX_NRR_RETRIES = 3


def parse_metrics(stdout: str) -> dict:
    """Parse key=value metrics from train.py stdout."""
    metrics = {}
    for line in stdout.strip().split("\n"):
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            key, _, val = line.partition("=")
            key = key.strip()
            try:
                metrics[key] = float(val.strip())
            except ValueError:
                metrics[key] = val.strip()
    return metrics


def get_short_hash() -> str:
    """Get current git short hash."""
    result = subprocess.run(
        ["git", "rev-parse", "--short=7", "HEAD"],
        capture_output=True, text=True, cwd=REPO_DIR
    )
    return result.stdout.strip()


def git_commit(message: str) -> str:
    """Stage train.py and commit."""
    subprocess.run(["git", "add", "train.py"], cwd=REPO_DIR, check=True)
    subprocess.run(
        ["git", "commit", "-m", message],
        cwd=REPO_DIR, capture_output=True, check=True
    )
    return get_short_hash()


def git_reset_last():
    """Undo last train.py commit without disturbing untracked or unrelated files.

    Was previously `git reset --hard HEAD~1`, which clobbered any unstaged
    changes (like in-progress edits to pyproject.toml). The new behaviour:
    1. soft reset HEAD back one commit (working tree untouched)
    2. checkout train.py from the new HEAD to actually revert the proposal
    3. unstage any leftover staged files
    """
    subprocess.run(
        ["git", "reset", "--soft", "HEAD~1"],
        cwd=REPO_DIR, capture_output=True, check=True,
    )
    subprocess.run(
        ["git", "checkout", "HEAD", "--", "train.py"],
        cwd=REPO_DIR, capture_output=True, check=True,
    )
    subprocess.run(
        ["git", "reset"],
        cwd=REPO_DIR, capture_output=True, check=True,
    )


def save_best_checkpoint():
    """Save current train.py as best checkpoint."""
    import shutil
    shutil.copy2(TRAIN_PY, BEST_CHECKPOINT)


def restore_best_checkpoint():
    """Restore train.py from best checkpoint. Returns True if restored."""
    if BEST_CHECKPOINT.exists():
        import shutil
        shutil.copy2(BEST_CHECKPOINT, TRAIN_PY)
        return True
    return False


def read_results_history() -> str:
    """Read results.tsv as string for LLM context."""
    if not RESULTS_TSV.exists():
        return "(no experiments yet)"
    return RESULTS_TSV.read_text()


def append_result(commit: str, val_metric: float, memory_gb: float, status: str, description: str):
    """Append a row to results.tsv."""
    write_header = not RESULTS_TSV.exists()
    with open(RESULTS_TSV, "a", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        if write_header:
            writer.writerow(["commit", "val_accuracy", "memory_gb", "status", "description"])
        writer.writerow([commit, f"{val_metric:.6f}", f"{memory_gb:.1f}", status, description])


def run_experiment(timeout: int = 120) -> tuple[dict | None, str]:
    """Run train.py and return (metrics_dict, stderr)."""
    try:
        result = subprocess.run(
            [sys.executable, str(TRAIN_PY)],
            capture_output=True, text=True, cwd=REPO_DIR,
            timeout=timeout
        )
        if result.returncode != 0:
            return None, result.stderr
        metrics = parse_metrics(result.stdout)
        return metrics, result.stderr
    except subprocess.TimeoutExpired:
        return None, "TIMEOUT: experiment exceeded time limit"
    except Exception as e:
        return None, str(e)


def propose_modification(
    client: anthropic.Anthropic,
    model: str,
    best_accuracy: float,
    nrr_feedback: str = "",
    rejected_descriptions: list[str] | None = None,
) -> tuple[str, str]:
    """Ask LLM to propose a modification to train.py. Returns (new_train_py, description).

    If `nrr_feedback` is provided, the LLM is told its previous proposal was rejected
    by the Negative Result Repository and asked for a different direction.
    """
    current_code = TRAIN_PY.read_text()
    program = PROGRAM_MD.read_text()
    history = read_results_history()

    feedback_block = ""
    if nrr_feedback:
        rejected_block = ""
        if rejected_descriptions:
            rejected_block = "\n".join(f"- {d}" for d in rejected_descriptions)
            rejected_block = (
                "\n\n## Already-rejected proposals this turn (DO NOT repeat or rephrase)\n"
                + rejected_block
            )
        feedback_block = f"""

## Negative Result Repository feedback
Your previous proposal was REJECTED because past experiments suggest it will fail:
{nrr_feedback}{rejected_block}

Please propose a DIFFERENT modification in a different direction (different parameter,
different magnitude, or different category). Do not repeat the rejected proposal.
"""

    prompt = f"""You are an autonomous ML researcher. Read the instructions, current code, and experiment history, then propose ONE focused modification.

## Instructions
{program}

## Current train.py
```python
{current_code}
```

## Experiment history (results.tsv)
```
{history}
```

## Current best val_accuracy: {best_accuracy:.6f}{feedback_block}

Respond with EXACTLY this JSON format (no other text):
{{
    "description": "one sentence describing your change",
    "train_py": "the complete modified train.py code"
}}
"""

    response = client.messages.create(
        model=model,
        max_tokens=8192,
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.content[0].text.strip()
    # Extract JSON from possible markdown code block
    json_match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if json_match:
        text = json_match.group(1).strip()

    data = json.loads(text)
    return data["train_py"], data["description"]


def main():
    parser = argparse.ArgumentParser(description="Autoresearch-lite experiment loop")
    parser.add_argument("--num-experiments", type=int, default=30, help="Number of experiments to run")
    parser.add_argument("--model", type=str, default="claude-sonnet-4-20250514", help="Anthropic model to use")
    parser.add_argument("--timeout", type=int, default=120, help="Per-experiment timeout in seconds")
    parser.add_argument("--disable-nrr", action="store_true", help="Disable Negative Result Repository pre-check")
    args = parser.parse_args()

    client = anthropic.Anthropic()
    best_accuracy = 0.0

    # Run baseline first if no results exist
    if not RESULTS_TSV.exists():
        print("=" * 60)
        print("Running baseline experiment...")
        print("=" * 60)
        metrics, stderr = run_experiment(timeout=args.timeout)
        if metrics and "val_accuracy" in metrics:
            commit_hash = get_short_hash()  # use existing commit
            best_accuracy = metrics["val_accuracy"]
            memory_gb = metrics.get("peak_memory_mb", 0) / 1024
            append_result(commit_hash, best_accuracy, memory_gb, "keep", "baseline")
            save_best_checkpoint()
            print(f"  Baseline: val_accuracy={best_accuracy:.6f}")
        else:
            print(f"  Baseline FAILED: {stderr[:200]}")
            append_result("0000000", 0.0, 0.0, "crash", "baseline failed")
            return

    # Read existing best from results
    if RESULTS_TSV.exists():
        with open(RESULTS_TSV) as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                if row["status"] == "keep":
                    acc = float(row["val_accuracy"])
                    if acc > best_accuracy:
                        best_accuracy = acc

    # Main loop
    for i in range(args.num_experiments):
        print(f"\n{'=' * 60}")
        print(f"Experiment {i + 1}/{args.num_experiments}")
        print(f"Current best: {best_accuracy:.6f}")
        print("=" * 60)

        # Reload NRR each experiment so newly-added rows count
        nrr_repo = load_nrr_repo(RESULTS_TSV) if not args.disable_nrr else None
        if nrr_repo:
            print(f"  [NRR] loaded {len(nrr_repo.all_results)} past results, {len(nrr_repo.patterns)} patterns")

        # 1. Propose modification, with NRR check + retry on "avoid"
        old_code = TRAIN_PY.read_text()
        new_code = None
        description = None
        nrr_feedback = ""
        rejected: list[str] = []
        skipped_due_to_nrr = False
        last_judgment: dict | None = None

        for attempt in range(MAX_NRR_RETRIES):
            try:
                new_code, description = propose_modification(
                    client, args.model, best_accuracy,
                    nrr_feedback=nrr_feedback,
                    rejected_descriptions=rejected,
                )
                print(f"  Proposal (attempt {attempt + 1}): {description}")
            except Exception as e:
                print(f"  LLM error: {e}")
                append_result("0000000", 0.0, 0.0, "crash", f"LLM error: {str(e)[:80]}")
                new_code = None
                break

            if nrr_repo is None:
                # No NRR available; accept the proposal
                last_judgment = {
                    "recommendation": "proceed",
                    "reason": "NRR disabled or insufficient data",
                    "estimated_success_probability": 0.15,
                    "config_changes": {},
                    "similar_failures": [],
                }
                log_nrr_decision(i + 1, attempt + 1, description, last_judgment, "ran")
                break

            judgment = check_with_nrr(nrr_repo, description, new_code, old_code)
            last_judgment = judgment
            rec = judgment["recommendation"]
            print(f"  [NRR] verdict={rec.upper()} prob={judgment['estimated_success_probability']:.0%} "
                  f"changes={judgment['config_changes']}")
            print(f"  [NRR] reason: {judgment['reason'][:120]}")

            if rec == "proceed":
                log_nrr_decision(i + 1, attempt + 1, description, judgment, "ran")
                break
            elif rec == "caution":
                print(f"  [NRR] CAUTION accepted; proceeding with warning logged")
                log_nrr_decision(i + 1, attempt + 1, description, judgment, "ran_with_caution")
                break
            else:  # avoid
                rejected.append(description)
                nrr_feedback = judgment["reason"]
                log_nrr_decision(i + 1, attempt + 1, description, judgment, "rejected_retry")
                if attempt == MAX_NRR_RETRIES - 1:
                    # Final attempt also avoided -> skip experiment
                    print(f"  [NRR] All {MAX_NRR_RETRIES} attempts AVOIDED; skipping this experiment")
                    log_nrr_decision(i + 1, attempt + 1, description, judgment, "skipped")
                    append_result(
                        "0000000", 0.0, 0.0, "discard",
                        f"NRR-skipped after {MAX_NRR_RETRIES} avoids: {description[:120]}",
                    )
                    skipped_due_to_nrr = True
                    new_code = None

        if new_code is None or skipped_due_to_nrr:
            continue

        # 2. Apply modification
        TRAIN_PY.write_text(new_code)

        # 3. Commit
        try:
            commit_hash = git_commit(description[:72])
        except Exception as e:
            print(f"  Git commit error: {e}")
            # Restore train.py
            subprocess.run(["git", "checkout", "train.py"], cwd=REPO_DIR)
            append_result("0000000", 0.0, 0.0, "crash", f"commit error: {str(e)[:80]}")
            continue

        # 4. Run experiment
        metrics, stderr = run_experiment(timeout=args.timeout)

        if metrics is None or "val_accuracy" not in metrics:
            # Crash
            print(f"  CRASH: {stderr[:200]}")
            git_reset_last()
            restore_best_checkpoint()
            append_result(commit_hash, 0.0, 0.0, "crash", description[:200])
            continue

        val_accuracy = metrics["val_accuracy"]
        memory_gb = metrics.get("peak_memory_mb", 0) / 1024

        # 5. Keep or discard
        if val_accuracy > best_accuracy:
            status = "keep"
            best_accuracy = val_accuracy
            save_best_checkpoint()
            print(f"  KEEP: val_accuracy={val_accuracy:.6f} (improved!) [checkpoint saved]")
        else:
            status = "discard"
            git_reset_last()
            # Restore best checkpoint to ensure train.py matches best state
            if restore_best_checkpoint():
                print(f"  DISCARD: val_accuracy={val_accuracy:.6f} (no improvement) [restored from best checkpoint]")
            else:
                print(f"  DISCARD: val_accuracy={val_accuracy:.6f} (no improvement)")

        append_result(commit_hash, val_accuracy, memory_gb, status, description[:200])

    print(f"\n{'=' * 60}")
    print(f"Done. Best val_accuracy: {best_accuracy:.6f}")
    print(f"Results saved to: {RESULTS_TSV}")
    if not args.disable_nrr:
        nrr_counts = summarize_log()
        print(f"NRR decisions: avoid={nrr_counts['avoid']} caution={nrr_counts['caution']} "
              f"proceed={nrr_counts['proceed']} skipped={nrr_counts['skipped']} "
              f"ran={nrr_counts['ran']} total={nrr_counts['total']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
