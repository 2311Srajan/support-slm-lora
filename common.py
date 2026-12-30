"""Shared pieces: labels, prompt, data loading, parsing and metrics."""
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
SETS = ("bitext_test", "messy_test", "messy_test_v2")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def training_rows(casual=False, repeat=3, regional=False):
    """Bitext tickets, plus the small casual (English, Hinglish) and regional (Marathi, Tamil) sets repeated for weight."""
    rows = read_jsonl(DATA / "train.jsonl")
    if casual:
        rows = rows + read_jsonl(DATA / "train_casual.jsonl") * repeat
    if regional:
        rows = rows + read_jsonl(DATA / "train_regional.jsonl") * repeat
    return rows


def labels():
    return json.loads((DATA / "labels.json").read_text())


def system_prompt():
    # Every model, Gemini included, gets exactly this prompt.
    return (
        "You sort customer support tickets for an online shop. "
        "Reply with one intent from this list and nothing else:\n" + ", ".join(labels())
    )


def messages(text):
    return [{"role": "system", "content": system_prompt()}, {"role": "user", "content": text}]


def parse(reply, known):
    """Return the label only when the reply is one known label; otherwise 'invalid'."""
    cleaned = re.sub(r"[^a-z_ ]", "", reply.strip().lower()).strip().replace(" ", "_")
    return cleaned if cleaned in known else "invalid"


def percentile(values, q):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def wilson(correct, n, z=1.96):
    """95% interval for a proportion."""
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 3), round(centre + half, 3)]


def score(rows):
    """rows: dicts with intent, pred, ms and optional in_tokens / out_tokens."""
    n = len(rows)
    correct = sum(r["pred"] == r["intent"] for r in rows)
    f1s = []
    for lab in sorted({r["intent"] for r in rows}):
        tp = sum(r["pred"] == lab == r["intent"] for r in rows)
        fp = sum(r["pred"] == lab != r["intent"] for r in rows)
        fn = sum(r["intent"] == lab != r["pred"] for r in rows)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    ms = [r["ms"] for r in rows]
    return {
        "n": n, "correct": correct, "accuracy": round(correct / n, 4), "ci95": wilson(correct, n),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "invalid": sum(r["pred"] == "invalid" for r in rows),
        "p50_ms": round(percentile(ms, 0.5), 2), "p95_ms": round(percentile(ms, 0.95), 2),
        "in_tokens": sum(r.get("in_tokens", 0) for r in rows),
        "out_tokens": sum(r.get("out_tokens", 0) for r in rows),
    }
