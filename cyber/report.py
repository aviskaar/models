"""Paired comparison of two models on the same benchmark cases."""

import json
import math
from pathlib import Path


def load_results(path: Path, case_ids: list[str]) -> dict[str, bool]:
    """One result per listed case. Absent or errored is a fail: it never leaves the denominator."""
    seen = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        case = row["case"]
        if case not in case_ids or case in seen:
            raise ValueError("unlisted or repeated case in %s: %s" % (path, case))
        seen[case] = row.get("passed") is True
    return {case: seen.get(case, False) for case in case_ids}


def _same_cases(runs: list[dict]) -> None:
    if any(run.keys() != runs[0].keys() for run in runs):
        raise ValueError("results cover different cases")


def compare(base: dict[str, bool], tuned: dict[str, bool]) -> dict:
    """Totals, cases gained and lost, and the exact two-sided McNemar p-value."""
    _same_cases([base, tuned])
    gained = sum(tuned[c] and not base[c] for c in base)
    lost = sum(base[c] and not tuned[c] for c in base)
    n = gained + lost
    tail = sum(math.comb(n, k) for k in range(min(gained, lost) + 1))
    return {
        "n": len(base),
        "base_pass": sum(base.values()),
        "tuned_pass": sum(tuned.values()),
        "gained": gained,
        "lost": lost,
        "p_value": min(1.0, 2 * tail / 2 ** n),
    }


def majority(runs: list[dict[str, bool]]) -> dict[str, bool]:
    """A case passes if it passes more than half the runs."""
    _same_cases(runs)
    return {case: 2 * sum(run[case] for run in runs) > len(runs) for case in runs[0]}
