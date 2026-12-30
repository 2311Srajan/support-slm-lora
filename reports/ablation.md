# Casual data ablation (TF-IDF)

Mean ± sample SD over 5 random subsets (seeds 1 to 5). Rows that use every available ticket have one possible subset, so they are one run.

| Casual tickets added | Total | Test | All (108) | English (54) | Hinglish (54) |
|---|---|---|---|---|---|
| none | 0 | messy_test | 49.1% | 55.6% | 42.6% |
| none | 0 | messy_test_v2 | 48.1% | 59.3% | 37.0% |
| mixed, 1 per intent | 27 | messy_test | 56.1% ± 3.5 | 59.3% ± 3.5 | 53.0% ± 4.8 |
| mixed, 1 per intent | 27 | messy_test_v2 | 51.7% ± 1.8 | 60.0% ± 2.1 | 43.3% ± 2.5 |
| mixed, 2 per intent | 54 | messy_test | 60.0% ± 1.7 | 60.4% ± 2.1 | 59.6% ± 4.6 |
| mixed, 2 per intent | 54 | messy_test_v2 | 54.3% ± 2.8 | 61.9% ± 3.6 | 46.7% ± 3.0 |
| mixed, 4 per intent | 108 | messy_test | 68.9% ± 2.7 | 63.3% ± 3.3 | 74.4% ± 4.0 |
| mixed, 4 per intent | 108 | messy_test_v2 | 57.8% ± 1.5 | 61.5% ± 3.6 | 54.1% ± 4.2 |
| mixed, 6 per intent | 162 | messy_test | 74.4% ± 1.1 | 68.5% ± 1.3 | 80.4% ± 1.0 |
| mixed, 6 per intent | 162 | messy_test_v2 | 62.0% ± 3.5 | 61.9% ± 4.5 | 62.2% ± 3.1 |
| mixed, 8 per intent | 216 | messy_test | 76.7% ± 2.8 | 68.5% ± 4.1 | 84.8% ± 3.0 |
| mixed, 8 per intent | 216 | messy_test_v2 | 63.7% ± 2.0 | 64.1% ± 1.7 | 63.3% ± 4.2 |
| mixed, 10 per intent | 270 | messy_test | 79.6% | 70.4% | 88.9% |
| mixed, 10 per intent | 270 | messy_test_v2 | 67.6% | 68.5% | 66.7% |
| English only, 4 per intent | 108 | messy_test | 57.4% | 66.7% | 48.1% |
| English only, 4 per intent | 108 | messy_test_v2 | 51.9% | 63.0% | 40.7% |
| Hinglish only, 4 per intent | 108 | messy_test | 73.0% ± 1.7 | 63.3% ± 1.5 | 82.6% ± 2.1 |
| Hinglish only, 4 per intent | 108 | messy_test_v2 | 60.9% ± 0.8 | 61.9% ± 1.0 | 60.0% ± 1.7 |
