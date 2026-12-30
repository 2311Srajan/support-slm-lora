"""How much casual data is needed, and which language? TF-IDF only, so it runs on a laptop CPU in minutes.

Subsets of the casual tickets are drawn with seeds 1 to 5. The tests are only scored: no setting is chosen from them.
"""
import json
import random
from statistics import mean, stdev

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from common import DATA, REPORTS, labels, read_jsonl

SEEDS = (1, 2, 3, 4, 5)
TESTS = ("messy_test", "messy_test_v2")


def fit(casual, repeat=3):
    """The same model and the same 3x repeat of casual tickets as evaluate.py."""
    rows = read_jsonl(DATA / "train.jsonl") + casual * repeat
    model = make_pipeline(
        make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                   TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        LogisticRegression(max_iter=2000, C=10))
    return model.fit([r["text"] for r in rows], [r["intent"] for r in rows])


def sample(rows, k, seed):
    """k tickets per intent."""
    rng, out = random.Random(seed), []
    for name in labels():
        out += rng.sample([r for r in rows if r["intent"] == name], k)
    return out


def main():
    casual = read_jsonl(DATA / "train_casual.jsonl")
    by = {s: [r for r in casual if r["style"] == s] for s in ("english", "hinglish")}
    plans = [("none", casual, 0), *[(f"mixed, {k} per intent", casual, k) for k in (1, 2, 4, 6, 8, 10)],
             ("English only, 4 per intent", by["english"], 4), ("Hinglish only, 4 per intent", by["hinglish"], 4)]
    result, lines = [], ["| Casual tickets added | Total | Test | All (108) | English (54) | Hinglish (54) |", "|---|---|---|---|---|---|"]
    for name, pool, k in plans:
        fixed = k == 0 or all(sum(r["intent"] == n for r in pool) == k for n in labels())
        runs = []
        for seed in SEEDS[:1] if fixed else SEEDS:
            model = fit(sample(pool, k, seed) if k else [])
            for test in TESTS:
                rows = read_jsonl(DATA / f"{test}.jsonl")
                right = [p == r["intent"] for p, r in zip(model.predict([r["text"] for r in rows]), rows)]
                runs.append({"seed": seed, "test": test, "all": sum(right),
                             **{s: sum(x for x, r in zip(right, rows) if r["style"] == s) for s in by}})
        result.append({"plan": name, "per_intent": k, "runs": runs})
        for test in TESTS:
            mine = [r for r in runs if r["test"] == test]
            cell = lambda key, n: f"{100 * mean(r[key] for r in mine) / n:.1f}%" + (
                f" ± {100 * stdev(r[key] for r in mine) / n:.1f}" if len(mine) > 1 else "")
            lines.append(f"| {name} | {27 * k} | {test} | {cell('all', 108)} | {cell('english', 54)} | {cell('hinglish', 54)} |")
            print(lines[-1], flush=True)
    (REPORTS / "ablation.json").write_text(json.dumps(result, indent=1) + "\n")
    (REPORTS / "ablation.md").write_text("\n".join([
        "# Casual data ablation (TF-IDF)", "", "Mean ± sample SD over 5 random subsets (seeds 1 to 5). "
        "Rows that use every available ticket have one possible subset, so they are one run.", "", *lines, ""]))


if __name__ == "__main__":
    main()
