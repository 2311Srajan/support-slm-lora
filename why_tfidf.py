"""Exploratory, not in the plan: which part of TF-IDF does the work on Marathi and Tamil?"""
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from common import REPORTS, training_rows
from multilingual import COLUMNS, tests


def parts():
    words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    pieces = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    return {"Whole words only": [words], "Pieces of words only": [pieces], "Both, as in the paper": [words, pieces]}


def main():
    sets, result = tests(), {}
    lines = ["| TF-IDF features | " + " | ".join(f"{t} ({len(sets[s])})" for s, t in COLUMNS.items()) + " |", "|---" * 6 + "|"]
    for title, vectors in parts().items():
        train = training_rows(True, regional=True)
        model = make_pipeline(make_union(*vectors), LogisticRegression(max_iter=2000, C=10))
        model.fit([r["text"] for r in train], [r["intent"] for r in train])
        result[title] = {s: int(sum(p == r["intent"] for p, r in zip(model.predict([r["text"] for r in rows]), rows)))
                         for s, rows in sets.items()}
        lines.append(f"| {title} | " + " | ".join(f"{100 * result[title][s] / len(sets[s]):.1f}%" for s in COLUMNS) + " |")
    (REPORTS / "why_tfidf.json").write_text(json.dumps(result, indent=1) + "\n")
    (REPORTS / "why_tfidf.md").write_text("\n".join(["# Which part of TF-IDF does the work?", "",
                                                     "Exploratory: decided after seeing the multilingual results. One run each.", "", *lines, ""]))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
