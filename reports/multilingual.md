# Multilingual pretraining on Marathi and Tamil

Plan, fixed before training: [multilingual_plan.md](multilingual_plan.md). LoRA rows are mean ± sample SD over seeds. All systems saw the same tickets. An AI assistant wrote the Marathi and Tamil messages, and no native speaker has checked them.

| System | Runs | Bitext test (135) | Messy test 1 (108) | Messy test 2 (108) | Marathi (54) | Tamil (54) |
|---|---|---|---|---|---|---|
| TF-IDF | 1 | 98.5% | 83.3% | 64.8% | 75.9% | 77.8% |
| DistilBERT, English | 5 | 98.7% ± 0.3 | 83.0% ± 1.7 | 73.5% ± 1.9 | 57.8% ± 0.8 | 59.3% ± 2.9 |
| DistilBERT, multilingual | 5 | 99.1% ± 0.6 | 80.7% ± 2.2 | 66.1% ± 2.0 | 60.4% ± 2.8 | 65.6% ± 2.8 |
| MuRIL, Indian languages | 5 | 61.5% ± 7.4 | 54.8% ± 5.7 | 48.5% ± 6.1 | 46.7% ± 10.4 | 43.3% ± 9.9 |
| MuRIL, Indian languages, 15 epochs | 5 | 82.2% ± 5.2 | 72.0% ± 7.0 | 65.7% ± 6.3 | 57.0% ± 2.7 | 56.3% ± 6.6 |

## Gaps

Bootstrap over the 108 test messages, 10,000 draws. It does not cover how the tickets were written.

| Compared | Marathi and Tamil (108), points | 95% interval |
|---|---|---|
| DistilBERT, English minus TF-IDF | -18.3 | -27.8 to -8.9 |
| DistilBERT, multilingual minus TF-IDF | -13.9 | -21.5 to -6.1 |
| MuRIL, Indian languages minus TF-IDF | -31.9 | -40.6 to -23.1 |
| MuRIL, Indian languages, 15 epochs minus TF-IDF | -20.2 | -28.7 to -11.5 |
| DistilBERT, multilingual minus DistilBERT, English | +4.4 | -1.1 to +10.0 |
| MuRIL, Indian languages minus DistilBERT, English | -13.5 | -21.9 to -5.2 |
| MuRIL, Indian languages, 15 epochs minus DistilBERT, English | -1.9 | -9.6 to +5.6 |

## Every run, correct answers

| System | Seed | Dev (135) | Bitext test | Messy test 1 | Messy test 2 | Marathi | Tamil |
|---|---|---|---|---|---|---|---|
| DistilBERT, English | 1 | 133 | 134 | 89 | 76 | 31 | 32 |
| DistilBERT, English | 2 | 132 | 133 | 90 | 79 | 31 | 33 |
| DistilBERT, English | 3 | 133 | 133 | 92 | 81 | 31 | 34 |
| DistilBERT, English | 4 | 134 | 133 | 90 | 81 | 31 | 31 |
| DistilBERT, English | 5 | 131 | 133 | 87 | 80 | 32 | 30 |
| DistilBERT, multilingual | 1 | 131 | 135 | 87 | 69 | 33 | 33 |
| DistilBERT, multilingual | 2 | 131 | 133 | 90 | 71 | 33 | 36 |
| DistilBERT, multilingual | 3 | 129 | 134 | 86 | 71 | 30 | 37 |
| DistilBERT, multilingual | 4 | 129 | 133 | 84 | 75 | 33 | 36 |
| DistilBERT, multilingual | 5 | 133 | 134 | 89 | 71 | 34 | 35 |
| MuRIL, Indian languages | 1 | 86 | 92 | 62 | 58 | 31 | 28 |
| MuRIL, Indian languages | 2 | 73 | 76 | 54 | 54 | 26 | 22 |
| MuRIL, Indian languages | 3 | 72 | 72 | 53 | 45 | 18 | 19 |
| MuRIL, Indian languages | 4 | 74 | 80 | 59 | 46 | 21 | 18 |
| MuRIL, Indian languages | 5 | 92 | 95 | 68 | 59 | 30 | 30 |
| MuRIL, Indian languages, 15 epochs | 1 | 121 | 120 | 89 | 81 | 33 | 35 |
| MuRIL, Indian languages, 15 epochs | 2 | 100 | 101 | 69 | 62 | 29 | 27 |
| MuRIL, Indian languages, 15 epochs | 3 | 110 | 113 | 78 | 70 | 31 | 30 |
| MuRIL, Indian languages, 15 epochs | 4 | 104 | 108 | 73 | 70 | 31 | 27 |
| MuRIL, Indian languages, 15 epochs | 5 | 112 | 113 | 80 | 72 | 30 | 33 |
