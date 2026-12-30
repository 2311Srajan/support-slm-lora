"""Collect the runs from run_seeds.sh into reports/seeds.json and reports/seeds.md (mean and sample SD)."""
import json
from statistics import mean, stdev

from common import REPORTS, ROOT, SETS

SEEDS = (1, 2, 3, 4, 5)
SYSTEMS = {"encoder": "DistilBERT + LoRA, Bitext data only", "encoder_casual": "DistilBERT + LoRA, with casual tickets"}
TITLES = {"bitext_test": "Bitext test", "messy_test": "Messy test 1", "messy_test_v2": "Messy test 2"}


def main():
    runs, per_seed, summary = [], [], []
    for system, title in SYSTEMS.items():
        old = json.loads((REPORTS / f"score_{system}.json").read_text())["sets"]
        mine = []
        for seed in SEEDS:      # a missing run stops here, so a partial table is never written
            folder = ROOT / ".seed_runs" / f"{system}_{seed}" / "reports"
            training = json.loads((folder / f"training_{system}.json").read_text())
            assert training["seed"] == seed
            sets = json.loads((folder / f"score_{system}.json").read_text())["sets"]
            mine.append({"system": system, "seed": seed, "training": training,
                         "correct": {s: sets[s]["correct"] for s in SETS}, "n": {s: sets[s]["n"] for s in SETS}})
            per_seed.append(f"| {title} | {seed} | " + " | ".join(f"{sets[s]['correct']}/{sets[s]['n']}" for s in SETS) + " |")
        for s in SETS:
            n, got = old[s]["n"], [r["correct"][s] for r in mine]
            pct = [100 * c / n for c in got]
            summary.append(f"| {title} | {TITLES[s]} | {mean(got):.1f} ± {stdev(got):.1f} of {n} | "
                           f"{mean(pct):.1f}% ± {stdev(pct):.1f} | {min(got)}-{max(got)} | "
                           f"{old[s]['correct']} ({100 * old[s]['correct'] / n:.1f}%) | "
                           f"{mean(pct) - 100 * old[s]['correct'] / n:+.1f} |")
        runs += mine
    (REPORTS / "seeds.json").write_text(json.dumps(runs, indent=1) + "\n")
    (REPORTS / "seeds.md").write_text("\n".join([
        "# Results over 5 seeds", "",
        "Seeds 1 to 5, chosen before training. Mean ± sample SD. Seed 7 is the earlier single run and is not in the mean.", "",
        "| System | Test | Correct | Accuracy | Range | Seed 7 | Change (points) |", "|---|---|---|---|---|---|---|", *summary, "",
        "## Every run", "", "| System | Seed | " + " | ".join(TITLES[s] for s in SETS) + " |", "|---|---|---|---|---|", *per_seed, ""]))
    print((REPORTS / "seeds.md").read_text())


if __name__ == "__main__":
    main()
