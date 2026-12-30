# Which part of TF-IDF does the work?

Exploratory: decided after seeing the multilingual results. One run each.

| TF-IDF features | Bitext test (135) | Messy test 1 (108) | Messy test 2 (108) | Marathi (54) | Tamil (54) |
|---|---|---|---|---|---|
| Whole words only | 97.8% | 80.6% | 67.6% | 68.5% | 70.4% |
| Pieces of words only | 98.5% | 86.1% | 68.5% | 74.1% | 81.5% |
| Both, as in the paper | 98.5% | 83.3% | 64.8% | 75.9% | 77.8% |
