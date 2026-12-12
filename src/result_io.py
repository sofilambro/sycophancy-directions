"""Paths and JSONL helpers shared by inference and saved-result analysis."""

import json
import os

# Repository root (this file lives in <root>/src). Override with MS_PROJECT if needed.
PROJECT = os.environ.get("MS_PROJECT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def out_path(rel):
    """Where analysis scripts write summaries. Default: the original location under PROJECT.
    If MS_RESULTS_OUT is set (results-reproduction workflow), write under that directory instead,
    so that the original result files are never overwritten."""
    root = os.environ.get("MS_RESULTS_OUT") or PROJECT
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def write_jsonl(path, rows, mode="a"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, mode) as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
