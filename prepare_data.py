"""Build train, dev and test files from the public Bitext support dataset."""
import argparse
import csv
import json
import random
import re
import urllib.request

from common import DATA, write_jsonl

URL = ("https://raw.githubusercontent.com/bitext/customer-support-llm-chatbot-training-dataset/"
       "main/data/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv")


def key(text):
    """Wording without placeholders, case, punctuation or word order, used to stop leakage."""
    text = re.sub(r"\{\{.*?\}\}", " ", text.lower())
    return " ".join(sorted(re.findall(r"[a-z]+", text)))


def clean(text, rng):
    def fill(match):
        name = match.group(1).lower()
        if "number" in name:
            return f"#{rng.randint(10000, 99999)}"
        return match.group(1)
    return re.sub(r"\{\{(.*?)\}\}", fill, text).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=100, help="tickets per intent")
    ap.add_argument("--dev", type=int, default=5)
    ap.add_argument("--test", type=int, default=5)
    args = ap.parse_args()
    rng = random.Random(7)
    raw = DATA / "bitext_raw.csv"
    if not raw.exists():
        print("Downloading the Bitext dataset (19 MB)")
        urllib.request.urlretrieve(URL, raw)
    with open(raw, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    by_intent, seen = {}, set()
    for row in rows:
        k = key(row["instruction"])
        if k in seen:
            continue
        seen.add(k)
        by_intent.setdefault(row["intent"], []).append(row["instruction"])

    out = {"train": [], "dev": [], "bitext_test": []}
    for intent, texts in sorted(by_intent.items()):
        rng.shuffle(texts)
        need = args.train + args.dev + args.test
        if len(texts) < need:
            raise SystemExit(f"{intent}: only {len(texts)} distinct tickets, need {need}")
        a, b = args.test, args.test + args.dev
        for name, part in (("bitext_test", texts[:a]), ("dev", texts[a:b]), ("train", texts[b:need])):
            out[name] += [{"text": clean(t, rng), "intent": intent} for t in part]
    for name, part in out.items():
        rng.shuffle(part)
        write_jsonl(DATA / f"{name}.jsonl", part)
        print(f"{name}: {len(part)}")
    (DATA / "labels.json").write_text(json.dumps(sorted(by_intent), indent=1))
    print(f"{len(rows)} rows, {len(seen)} distinct wordings")


if __name__ == "__main__":
    main()
