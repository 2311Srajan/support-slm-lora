"""Does multilingual pretraining close the Marathi and Tamil gap? The plan was fixed first: reports/multilingual_plan.md.

    python multilingual.py run --model muril --seed 1     # trains one model and saves every answer
    python multilingual.py report                         # compares all saved runs with TF-IDF
"""
import argparse
import json
import random
import time
from statistics import mean, stdev

from common import DATA, REPORTS, SETS, labels, read_jsonl, training_rows

MODELS = {  # name -> (title, Hugging Face model, LoRA layers, layers trained in full)
    "distilbert": ("DistilBERT, English", "distilbert-base-uncased", ["q_lin", "v_lin"], ["pre_classifier", "classifier"]),
    "mdistilbert": ("DistilBERT, multilingual", "distilbert-base-multilingual-cased", ["q_lin", "v_lin"], ["pre_classifier", "classifier"]),
    "muril": ("MuRIL, Indian languages", "google/muril-base-cased", ["query", "value"], ["classifier"]),
}
SEEDS = (1, 2, 3, 4, 5)
RUNS = REPORTS / "multilingual_runs"
COLUMNS = {"bitext_test": "Bitext test", "messy_test": "Messy test 1", "messy_test_v2": "Messy test 2",
           "marathi": "Marathi", "tamil": "Tamil"}


def tests():
    out = {s: read_jsonl(DATA / f"{s}.jsonl") for s in SETS}
    for row in read_jsonl(DATA / "regional_test.jsonl"):
        out.setdefault(row["style"], []).append(row)
    return out


def run(name, seed, epochs, base=None, limit=0):
    """The same training loop and settings as train_encoder.py."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    _, hub, targets, full = MODELS[name]
    torch.manual_seed(seed)
    rng, names, batch = random.Random(seed), labels(), 16
    tok = AutoTokenizer.from_pretrained(base or hub)
    model = AutoModelForSequenceClassification.from_pretrained(base or hub, num_labels=len(names))
    model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=16, lora_alpha=32, lora_dropout=0.05,
                                             target_modules=targets, modules_to_save=full))

    def encode(rows):
        return tok([r["text"] for r in rows], padding=True, truncation=True, max_length=64, return_tensors="pt")

    @torch.no_grad()
    def predict(rows):
        model.eval()
        out = []
        for i in range(0, len(rows), 32):
            out += model(**encode(rows[i:i + 32])).logits.argmax(-1).tolist()
        return [names[p] for p in out]

    train, dev = training_rows(True, regional=True), read_jsonl(DATA / "dev.jsonl")
    train = train[:limit] if limit else train
    steps = epochs * -(-len(train) // batch)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3)
    sched = get_linear_schedule_with_warmup(opt, steps // 20, steps)
    dev_correct, start = [], time.time()
    for epoch in range(epochs):
        model.train()
        rng.shuffle(train)
        for i in range(0, len(train), batch):
            part = train[i:i + batch]
            loss = model(**encode(part), labels=torch.tensor([names.index(r["intent"]) for r in part])).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        dev_correct.append(sum(p == r["intent"] for p, r in zip(predict(dev), dev)))
        print(f"{name} seed {seed} epoch {epoch + 1}: dev {dev_correct[-1]}/{len(dev)}, {time.time() - start:.0f}s", flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    suffix = "" if epochs == 6 else f"_{epochs}epochs"
    (RUNS / f"{name}{suffix}_{seed}.json").write_text(json.dumps({
        "model": hub, "seed": seed, "epochs": epochs, "dev_correct": dev_correct, "seconds": round(time.time() - start),
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "preds": {s: predict(rows) for s, rows in tests().items()}}, indent=1) + "\n")


def interval(diffs, draws=10000):
    """95% bootstrap interval for a mean difference, resampling test messages."""
    rng, n = random.Random(0), len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(draws))
    return means[int(draws * 0.025)], means[int(draws * 0.975) - 1]


def report():
    from evaluate import tfidf
    sets, ask = tests(), tfidf(True, True)
    systems = {"TF-IDF": [{"preds": {s: [ask(r["text"])["reply"] for r in rows] for s, rows in sets.items()}}]}
    for path in sorted(RUNS.glob("*_[0-9].json")):
        r = json.loads(path.read_text())
        title = MODELS[path.stem.split("_")[0]][0] + ("" if r["epochs"] == 6 else f", {r['epochs']} epochs")
        systems.setdefault(title, []).append(r)

    def rate(runs, s):
        """For each message, the share of runs that got it right."""
        return [mean(r["preds"][s][i] == row["intent"] for r in runs) for i, row in enumerate(sets[s])]

    order = [t for m in MODELS.values() for t in systems if t.split(", ")[:2] == m[0].split(", ")[:2]]
    table = ["| System | Runs | " + " | ".join(f"{t} ({len(sets[s])})" for s, t in COLUMNS.items()) + " |", "|---" * 7 + "|"]
    seeds = ["| System | Seed | Dev (135) | " + " | ".join(COLUMNS.values()) + " |", "|---" * 8 + "|"]
    gaps = ["| Compared | Marathi and Tamil (108), points | 95% interval |", "|---|---|---|"]
    summary = {}
    for title in ["TF-IDF", *order]:
        runs, cells, summary[title] = systems[title], [], {}
        for s, rows in sets.items():
            got = [sum(p == row["intent"] for p, row in zip(r["preds"][s], rows)) for r in runs]
            pct = [100 * g / len(rows) for g in got]
            summary[title][s] = {"correct": got, "mean": round(mean(pct), 1), "sd": round(stdev(pct), 1) if len(pct) > 1 else None}
            cells.append(f"{mean(pct):.1f}%" + (f" ± {stdev(pct):.1f}" if len(pct) > 1 else ""))
        table.append(f"| {title} | {len(runs)} | " + " | ".join(cells) + " |")
        seeds += [f"| {title} | {r['seed']} | {r['dev_correct'][-1]} | " + " | ".join(
            str(summary[title][s]["correct"][i]) for s in COLUMNS) + " |" for i, r in enumerate(runs) if "seed" in r]
    regional = {t: rate(systems[t], "marathi") + rate(systems[t], "tamil") for t in systems}
    pairs = [(t, "TF-IDF") for t in order] + [(t, order[0]) for t in order[1:]]
    for a, b in pairs:
        d = [x - y for x, y in zip(regional[a], regional[b])]
        low, high = interval(d)
        summary[f"{a} minus {b}"] = {"points": round(100 * mean(d), 1), "ci95": [round(100 * low, 1), round(100 * high, 1)]}
        gaps.append(f"| {a} minus {b} | {100 * mean(d):+.1f} | {100 * low:+.1f} to {100 * high:+.1f} |")
    (REPORTS / "multilingual.json").write_text(json.dumps(summary, indent=1) + "\n")
    text = "\n".join([
        "# Multilingual pretraining on Marathi and Tamil", "",
        "Plan, fixed before training: [multilingual_plan.md](multilingual_plan.md). LoRA rows are mean ± sample SD over seeds. "
        "All systems saw the same tickets. An AI assistant wrote the Marathi and Tamil messages, and no native speaker has checked them.", "",
        *table, "", "## Gaps", "", "Bootstrap over the 108 test messages, 10,000 draws. It does not cover how the tickets were written.", "",
        *gaps, "", "## Every run, correct answers", "", *seeds, ""])
    (REPORTS / "multilingual.md").write_text(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "report"])
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--base", help="local model folder, for a dry run")
    ap.add_argument("--limit", type=int, default=0, help="training rows, for a dry run")
    a = ap.parse_args()
    run(a.model, a.seed, a.epochs, a.base, a.limit) if a.step == "run" else report()
