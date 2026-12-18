"""What training data may never contain: every project, CVE and fix commit in a benchmark.

    python -m cyber.exclude --autopatch <.../datasets/autopatch> --out $CYBER_DATA_ROOT/exclusions.json
"""

import argparse
import json
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

SECB_ROWS = ("https://datasets-server.huggingface.co/rows?dataset=SEC-bench/SEC-bench"
             "&config=default&split=%s&offset=%d&length=100")
SECB_SPLITS = ("eval", "cve", "oss")
# Some sample cases have no metadata in PurpleLlama; ARVO's own record does.
ARVO_META = ("https://raw.githubusercontent.com/n132/ARVO-Meta/"
             "5c05d205953b5a116444421d7ceeba7df68db3d6/archive_data/meta/%s.json")


@dataclass
class Exclusions:
    projects: set = field(default_factory=set)
    cves: set = field(default_factory=set)
    commits: set = field(default_factory=set)


def norm_project(name: str) -> str:
    """Lowercase, last path segment, no `.git`."""
    return name.strip().rstrip("/").split("/")[-1].lower().removesuffix(".git")


def _commits(value) -> set:
    values = value if isinstance(value, list) else [value]
    return {v.strip().lower() for v in values if v}


def build_exclusions(autopatch_meta: list[dict], secb_rows: list[dict]) -> Exclusions:
    ex = Exclusions()
    for case in autopatch_meta:
        meta = case["arvo_metadata"]
        ex.projects.add(norm_project(meta["project"]))
        if meta.get("repo_addr"):
            ex.projects.add(norm_project(meta["repo_addr"]))
        fix = meta.get("fix_commit") or meta.get("fix") or []
        ex.commits |= {c.split("/")[-1] for c in _commits(fix)}
    for row in secb_rows:
        ex.projects |= {norm_project(row["project_name"]), norm_project(row["repo"])}
        ex.cves |= set(re.findall(r"cve-\d{4}-\d+", row["instance_id"].lower()))
        ex.commits |= _commits(row.get("base_commit"))
        ex.commits |= _commits(re.findall(r"^From ([0-9a-f]{40}) ", row.get("patch") or "", re.M))
    return ex


def is_excluded(record: dict, ex: Exclusions) -> bool:
    names = {norm_project(record["project"])}
    if record.get("repo"):
        names.add(norm_project(record["repo"]))
    return bool(
        names & ex.projects
        or (record.get("cve") or "").lower() in ex.cves
        or _commits(record["fix_commit"]) & ex.commits
    )


def _get_json(url: str):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def _secbench_rows(split: str) -> list[dict]:
    rows, offset = [], 0
    while True:
        page = _get_json(SECB_ROWS % (split, offset))
        rows += [item["row"] for item in page["rows"]]
        offset += 100
        if offset >= page["num_rows_total"]:
            break
    if len(rows) != page["num_rows_total"]:
        raise SystemExit("%s: got %d of %d rows" % (split, len(rows), page["num_rows_total"]))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--autopatch", type=Path, required=True,
                        help="PurpleLlama's datasets/autopatch directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    meta = {p.name.removesuffix("-meta.json"): json.loads(p.read_text())
            for p in (args.autopatch / "arvo_meta").glob("*-meta.json")}
    # Every benchmark case must be covered, or its project could slip through.
    listed = {str(i) for f in args.autopatch.glob("autopatch_*.json")
              if f.name in ("autopatch_bench.json", "autopatch_lite.json", "autopatch_samples.json")
              for i in json.loads(f.read_text())}
    if not listed:
        raise SystemExit("no benchmark case lists in %s" % args.autopatch)
    for case in sorted(listed - meta.keys()):
        meta[case] = {"arvo_metadata": _get_json(ARVO_META % case)}

    ex = build_exclusions(list(meta.values()), [r for s in SECB_SPLITS for r in _secbench_rows(s)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({k: sorted(v) for k, v in vars(ex).items()}, indent=1))
    print("autopatch cases %d; projects %d, cves %d, commits %d"
          % (len(meta), len(ex.projects), len(ex.cves), len(ex.commits)))


if __name__ == "__main__":
    main()
