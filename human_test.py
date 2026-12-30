"""Score TF-IDF and the 10 seed models on messages written by people (data/human_test.csv: text,intent).

Run run_seeds.sh first. No model is trained or changed here.
"""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean, stdev

from common import DATA, REPORTS, ROOT, SETS, labels, read_jsonl, wilson
from evaluate import encoder, tfidf
from prepare_data import key

SEEDS = (1, 2, 3, 4, 5)


def load(path, check_tests=True):
    """Read the messages and stop on anything that would make the test wrong or unfair."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"text", "intent"} <= set(reader.fieldnames or []):
            raise SystemExit("The first line must be: text,intent")
        rows = [{"text": (r["text"] or "").strip(), "intent": (r["intent"] or "").strip()} for r in reader]
    known, problems, seen = set(labels()), [], {}
    files = ["train", "dev", "train_casual", "train_regional", *((*SETS, "regional_test") if check_tests else ())]
    old = {key(r["text"]) for f in files for r in read_jsonl(DATA / f"{f}.jsonl")}
    for i, r in enumerate(rows, start=1):
        k = key(r["text"])
        if not r["text"]:
            problems.append(f"message {i}: empty text")
        if r["intent"] not in known:
            problems.append(f"message {i}: unknown intent '{r['intent']}'")
        if k in seen:
            problems.append(f"message {i}: same words as message {seen[k]}")
        if k in old:
            problems.append(f"message {i}: same words as a ticket already in data/")
        if re.search(r"\d{6,}|\S+@\S+", r["text"]):
            problems.append(f"message {i}: may hold a phone number, order ID or email; remove it")
        seen.setdefault(k, i)
    if problems or not rows:
        raise SystemExit("Fix these first:\n" + "\n".join(problems or ["the file has no messages"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DATA / "human_test.csv"))
    ap.add_argument("--out", default=str(REPORTS))
    ap.add_argument("--self-check", action="store_true", help="allow messages from the existing tests")
    args = ap.parse_args()
    if not Path(args.csv).exists():
        raise SystemExit(f"{args.csv} does not exist yet. Its first line must be: text,intent")
    rows = load(args.csv, check_tests=not args.self_check)
    n = len(rows)

    def run(ask):
        preds = [ask(r["text"])["reply"] for r in rows]
        return {"correct": sum(p == r["intent"] for p, r in zip(preds, rows)), "preds": preds}

    results = {"tfidf": [run(tfidf())], "tfidf_casual": [run(tfidf(True))]}
    for system in ("encoder", "encoder_casual"):
        results[system] = []
        for seed in SEEDS:
            adapter = ROOT / ".seed_runs" / f"{system}_{seed}" / f"adapter_{system}"
            results[system].append({"seed": seed, **run(encoder(str(adapter), "distilbert-base-uncased"))})
            print(f"{system} seed {seed}: {results[system][-1]['correct']}/{n}", flush=True)
    titles = {"tfidf": "TF-IDF, Bitext data only", "tfidf_casual": "TF-IDF, with casual tickets",
              "encoder": "DistilBERT + LoRA, Bitext data only", "encoder_casual": "DistilBERT + LoRA, with casual tickets"}
    lines = ["# Results on messages written by people", "",
             f"{n} messages, {len({r['intent'] for r in rows})} of {len(labels())} intents. "
             "LoRA is mean ± sample SD over seeds 1 to 5. TF-IDF has no random seed, so it is one run with a 95% interval.", "",
             "| System | Correct | Accuracy | Range |", "|---|---|---|---|"]
    for system, title in titles.items():
        got = [r["correct"] for r in results[system]]
        pct = [100 * c / n for c in got]
        if len(got) > 1:
            lines.append(f"| {title} | {mean(got):.1f} ± {stdev(got):.1f} of {n} | {mean(pct):.1f}% ± {stdev(pct):.1f} | {min(got)}-{max(got)} |")
        else:
            low, high = wilson(got[0], n)
            lines.append(f"| {title} | {got[0]} of {n} | {pct[0]:.1f}% ({100 * low:.1f}-{100 * high:.1f}) | |")
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / "human.md").write_text("\n".join(lines) + "\n")
    (out / "human.json").write_text(json.dumps({"n": n, "intents": [r["intent"] for r in rows], "results": results}, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
