"""NRR integration helpers for autoresearch-lite.

Provides:
- load_nrr_repo(): load NegativeResultRepository from results.tsv
- extract_config_changes(old_code, new_code): diff hyperparameter constants
- check_with_nrr(repo, description, new_code, old_code): wrap check_proposal
- log_nrr_decision(...): append to nrr_decisions.log
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

try:
    from nrr import NegativeResultRepository
    NRR_AVAILABLE = True
except ImportError:
    NegativeResultRepository = None  # type: ignore[assignment,misc]
    NRR_AVAILABLE = False

REPO_DIR = Path(__file__).parent
NRR_LOG = REPO_DIR / "nrr_decisions.log"

# Hyperparameter constants we care about (mirrors train.py top section)
TRACKED_HPARAMS = [
    "BATCH_SIZE",
    "LEARNING_RATE",
    "WEIGHT_DECAY",
    "NUM_EPOCHS",
    "OPTIMIZER",
    "LR_SCHEDULER",
    "DROPOUT",
    "NUM_FILTERS_1",
    "NUM_FILTERS_2",
    "NUM_FILTERS_3",
    "FC_SIZE",
    "USE_BATCHNORM",
    "ACTIVATION",
    "USE_HORIZONTAL_FLIP",
    "USE_RANDOM_CROP",
    "USE_COLOR_JITTER",
]


def _parse_hparam(code: str, name: str) -> str | None:
    """Parse a top-level constant assignment like `LEARNING_RATE = 0.01`.

    Returns the literal string of the right-hand-side expression, or None.
    """
    # Match at start of line, allow trailing comment
    pattern = rf'^{re.escape(name)}\s*=\s*([^\n#]+?)(?:\s*#.*)?$'
    m = re.search(pattern, code, re.MULTILINE)
    if not m:
        return None
    rhs = m.group(1).strip()
    # Strip surrounding quotes for strings
    if (rhs.startswith('"') and rhs.endswith('"')) or (
        rhs.startswith("'") and rhs.endswith("'")
    ):
        rhs = rhs[1:-1]
    return rhs


def extract_config_changes(old_code: str, new_code: str) -> dict[str, str]:
    """Diff hyperparameters between old and new train.py code.

    Returns dict of param -> new_value for changed params.
    """
    changes: dict[str, str] = {}
    for name in TRACKED_HPARAMS:
        old_v = _parse_hparam(old_code, name)
        new_v = _parse_hparam(new_code, name)
        if new_v is not None and old_v != new_v:
            changes[name] = new_v
    # Architectural change heuristic: detect new class definitions or new layers
    # Crude: if number of nn.Module subclasses or significant lines differ a lot,
    # add an ARCHITECTURE marker so NRR can match.
    old_arch = re.findall(r"class\s+\w+\(nn\.Module\)", old_code)
    new_arch = re.findall(r"class\s+\w+\(nn\.Module\)", new_code)
    if len(new_arch) != len(old_arch):
        changes["ARCHITECTURE"] = "modified"
    return changes


def load_nrr_repo(tsv_path: Path) -> NegativeResultRepository | None:
    """Load NRR repo from results.tsv. Returns None if not enough data."""
    if not NRR_AVAILABLE:
        print("[NRR] nrr package not installed — skipping NRR checks")
        return None
    if not tsv_path.exists():
        return None
    try:
        repo = NegativeResultRepository.from_tsv(tsv_path)
    except Exception as e:
        print(f"[NRR] failed to load: {e}")
        return None
    if len(repo.all_results) < 3:
        return None
    return repo


def check_with_nrr(
    repo: NegativeResultRepository,
    description: str,
    new_code: str,
    old_code: str,
) -> dict:
    """Run check_proposal with auto-extracted config changes.

    Returns the dict NRR.check_proposal returns, plus key 'config_changes'.
    """
    config_changes = extract_config_changes(old_code, new_code)
    judgment = repo.check_proposal(description, config_changes or None)
    judgment["config_changes"] = config_changes
    return judgment


def log_nrr_decision(
    experiment_idx: int,
    attempt: int,
    description: str,
    judgment: dict,
    final_action: str,
) -> None:
    """Append a structured JSON line to nrr_decisions.log."""
    record = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "experiment_idx": experiment_idx,
        "attempt": attempt,
        "description": description,
        "config_changes": judgment.get("config_changes", {}),
        "recommendation": judgment["recommendation"],
        "estimated_success_probability": judgment["estimated_success_probability"],
        "reason": judgment["reason"],
        "n_similar_failures": len(judgment.get("similar_failures", [])),
        "final_action": final_action,
    }
    with open(NRR_LOG, "a") as f:
        f.write(json.dumps(record) + "\n")


def summarize_log() -> dict:
    """Read nrr_decisions.log and return counts by final_action."""
    if not NRR_LOG.exists():
        return {"avoid": 0, "caution": 0, "proceed": 0, "total": 0}
    counts = {"avoid": 0, "caution": 0, "proceed": 0, "skipped": 0, "ran": 0, "total": 0}
    with open(NRR_LOG) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            counts["total"] += 1
            rec_type = rec.get("recommendation")
            if rec_type in counts:
                counts[rec_type] += 1
            action = rec.get("final_action")
            if action == "skipped":
                counts["skipped"] += 1
            elif action in ("ran", "ran_with_caution"):
                counts["ran"] += 1
    return counts
