"""Score the models with and without Marathi and Tamil tickets on every test, over seeds 1 to 5."""
import json
from statistics import mean, stdev

from common import DATA, REPORTS, ROOT, SETS, read_jsonl
from evaluate import encoder, tfidf

SEEDS = (1, 2, 3, 4, 5)
SYSTEMS = {"encoder": "LoRA, Bitext only", "encoder_casual": "LoRA, + English and Hinglish",
           "encoder_regional": "LoRA, + English, Hinglish, Marathi, Tamil"}
BASELINES = {"TF-IDF, + English and Hinglish": (True, False), "TF-IDF, + English, Hinglish, Marathi, Tamil": (True, True)}
COLUMNS = {"bitext_test": "Bitext test", "messy_test": "Messy test 1", "messy_test_v2": "Messy test 2",
           "marathi": "Marathi", "tamil": "Tamil"}


def main():
    tests = {s: read_jsonl(DATA / f"{s}.jsonl") for s in SETS}
    for row in read_jsonl(DATA / "regional_test.jsonl"):
        tests.setdefault(row["style"], []).append(row)

    def run(ask):
        return {s: sum(ask(r["text"])["reply"] == r["intent"] for r in rows) for s, rows in tests.items()}

    result, lines = {}, []
    for title, (casual, regional) in BASELINES.items():
        result[title] = [run(tfidf(casual, regional))]
    for system, title in SYSTEMS.items():
        result[title] = []
        for seed in SEEDS:
            folder = ROOT / ".seed_runs" / f"{system}_{seed}"
            assert (folder / "done").exists(), f"{folder} is not finished"
            result[title].append({"seed": seed, **run(encoder(str(folder / f"adapter_{system}"), "distilbert-base-uncased"))})
            print(title, result[title][-1], flush=True)
    for title, runs in result.items():
        cells = []
        for s in COLUMNS:
            pct = [100 * r[s] / len(tests[s]) for r in runs]
            cells.append(f"{mean(pct):.1f}%" + (f" ± {stdev(pct):.1f}" if len(pct) > 1 else ""))
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    table = ["| System | " + " | ".join(f"{t} ({len(tests[s])})" for s, t in COLUMNS.items()) + " |", "|---" * 6 + "|", *lines]
    seeds = ["| System | Seed | " + " | ".join(COLUMNS.values()) + " |", "|---" * 7 + "|"]
    seeds += [f"| {t} | {r['seed']} | " + " | ".join(f"{r[s]}/{len(tests[s])}" for s in COLUMNS) + " |"
              for t, runs in result.items() for r in runs if "seed" in r]
    (REPORTS / "regional.json").write_text(json.dumps(result, indent=1) + "\n")
    (REPORTS / "regional.md").write_text("\n".join([
        "# Marathi and Tamil results", "", "LoRA is mean ± sample SD over seeds 1 to 5. TF-IDF has no seed, so it is one run.",
        "Marathi and Tamil are typed in English letters. An AI assistant wrote the tickets and the test, and no native speaker has checked them.",
        "", *table, "", "## Every LoRA run", "", *seeds, ""]))
    print("\n".join(table))


if __name__ == "__main__":
    main()
