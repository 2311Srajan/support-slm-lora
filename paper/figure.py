"""Draws the Marathi and Tamil figure from the saved runs."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import REPORTS  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
data = json.loads((REPORTS / "multilingual.json").read_text())
systems = [("TF-IDF", "TF-IDF"), ("DistilBERT, English", "DistilBERT\nEnglish"),
           ("DistilBERT, multilingual", "DistilBERT\nmultilingual"), ("MuRIL, Indian languages, 15 epochs", "MuRIL\n15 epochs")]
fig, ax = plt.subplots(figsize=(3.3, 2.1))
for j, (lang, colour) in enumerate((("marathi", "#c2491d"), ("tamil", "#0b6e69"))):
    for i, (key, _) in enumerate(systems):
        d, x = data[key][lang], i + (j - 0.5) * 0.34
        ax.bar(x, d["mean"], 0.31, color=colour, alpha=0.8, label=lang.capitalize() if i == 0 else None)
        if d["sd"] is not None:
            ax.scatter([x + (k - 2) * 0.045 for k in range(len(d["correct"]))], [100 * c / 54 for c in d["correct"]], s=5, color="black", zorder=3)
        ax.text(x, 3, f"{d['mean']:.0f}", ha="center", color="white", fontsize=7)
ax.set_xticks(range(len(systems)), [t for _, t in systems])
ax.set_ylim(0, 100)
ax.set_ylabel("Accuracy (%)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncols=2, loc="upper right", fontsize=7)
fig.tight_layout(pad=0.3)
fig.savefig(Path(__file__).with_name("regional.pdf"))
