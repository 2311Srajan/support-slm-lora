# Marathi and Tamil results

LoRA is mean ± sample SD over seeds 1 to 5. TF-IDF has no seed, so it is one run.
Marathi and Tamil are typed in English letters. An AI assistant wrote the tickets and the test, and no native speaker has checked them.

| System | Bitext test (135) | Messy test 1 (108) | Messy test 2 (108) | Marathi (54) | Tamil (54) |
|---|---|---|---|---|---|
| TF-IDF, + English and Hinglish | 98.5% | 79.6% | 67.6% | 51.9% | 48.1% |
| TF-IDF, + English, Hinglish, Marathi, Tamil | 98.5% | 83.3% | 64.8% | 75.9% | 77.8% |
| LoRA, Bitext only | 99.0% ± 0.7 | 57.8% ± 1.8 | 51.3% ± 3.0 | 24.1% ± 2.3 | 31.9% ± 2.4 |
| LoRA, + English and Hinglish | 98.7% ± 0.3 | 84.1% ± 1.7 | 74.8% ± 2.6 | 47.0% ± 4.3 | 41.5% ± 3.6 |
| LoRA, + English, Hinglish, Marathi, Tamil | 99.0% ± 0.4 | 82.0% ± 1.1 | 73.0% ± 2.0 | 58.1% ± 2.8 | 58.9% ± 5.5 |

## Every LoRA run

| System | Seed | Bitext test | Messy test 1 | Messy test 2 | Marathi | Tamil |
|---|---|---|---|---|---|---|
| LoRA, Bitext only | 1 | 133/135 | 65/108 | 53/108 | 14/54 | 17/54 |
| LoRA, Bitext only | 2 | 133/135 | 61/108 | 57/108 | 14/54 | 19/54 |
| LoRA, Bitext only | 3 | 134/135 | 63/108 | 55/108 | 13/54 | 16/54 |
| LoRA, Bitext only | 4 | 135/135 | 60/108 | 60/108 | 11/54 | 16/54 |
| LoRA, Bitext only | 5 | 133/135 | 63/108 | 52/108 | 13/54 | 18/54 |
| LoRA, + English and Hinglish | 1 | 133/135 | 89/108 | 79/108 | 26/54 | 23/54 |
| LoRA, + English and Hinglish | 2 | 134/135 | 89/108 | 82/108 | 27/54 | 21/54 |
| LoRA, + English and Hinglish | 3 | 133/135 | 91/108 | 77/108 | 28/54 | 25/54 |
| LoRA, + English and Hinglish | 4 | 133/135 | 93/108 | 84/108 | 23/54 | 23/54 |
| LoRA, + English and Hinglish | 5 | 133/135 | 92/108 | 82/108 | 23/54 | 20/54 |
| LoRA, + English, Hinglish, Marathi, Tamil | 1 | 134/135 | 89/108 | 77/108 | 31/54 | 29/54 |
| LoRA, + English, Hinglish, Marathi, Tamil | 2 | 134/135 | 89/108 | 80/108 | 33/54 | 32/54 |
| LoRA, + English, Hinglish, Marathi, Tamil | 3 | 134/135 | 88/108 | 82/108 | 29/54 | 36/54 |
| LoRA, + English, Hinglish, Marathi, Tamil | 4 | 133/135 | 87/108 | 77/108 | 32/54 | 29/54 |
| LoRA, + English, Hinglish, Marathi, Tamil | 5 | 133/135 | 90/108 | 78/108 | 32/54 | 33/54 |
