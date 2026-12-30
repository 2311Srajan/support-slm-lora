# Results over 5 seeds

Seeds 1 to 5, chosen before training. Mean ± sample SD. Seed 7 is the earlier single run and is not in the mean.

| System | Test | Correct | Accuracy | Range | Seed 7 | Change (points) |
|---|---|---|---|---|---|---|
| DistilBERT + LoRA, Bitext data only | Bitext test | 133.6 ± 0.9 of 135 | 99.0% ± 0.7 | 133-135 | 135 (100.0%) | -1.0 |
| DistilBERT + LoRA, Bitext data only | Messy test 1 | 62.4 ± 1.9 of 108 | 57.8% ± 1.8 | 60-65 | 62 (57.4%) | +0.4 |
| DistilBERT + LoRA, Bitext data only | Messy test 2 | 55.4 ± 3.2 of 108 | 51.3% ± 3.0 | 52-60 | 54 (50.0%) | +1.3 |
| DistilBERT + LoRA, with casual tickets | Bitext test | 133.2 ± 0.4 of 135 | 98.7% ± 0.3 | 133-134 | 134 (99.3%) | -0.6 |
| DistilBERT + LoRA, with casual tickets | Messy test 1 | 90.8 ± 1.8 of 108 | 84.1% ± 1.7 | 89-93 | 94 (87.0%) | -3.0 |
| DistilBERT + LoRA, with casual tickets | Messy test 2 | 80.8 ± 2.8 of 108 | 74.8% ± 2.6 | 77-84 | 85 (78.7%) | -3.9 |

## Every run

| System | Seed | Bitext test | Messy test 1 | Messy test 2 |
|---|---|---|---|---|
| DistilBERT + LoRA, Bitext data only | 1 | 133/135 | 65/108 | 53/108 |
| DistilBERT + LoRA, Bitext data only | 2 | 133/135 | 61/108 | 57/108 |
| DistilBERT + LoRA, Bitext data only | 3 | 134/135 | 63/108 | 55/108 |
| DistilBERT + LoRA, Bitext data only | 4 | 135/135 | 60/108 | 60/108 |
| DistilBERT + LoRA, Bitext data only | 5 | 133/135 | 63/108 | 52/108 |
| DistilBERT + LoRA, with casual tickets | 1 | 133/135 | 89/108 | 79/108 |
| DistilBERT + LoRA, with casual tickets | 2 | 134/135 | 89/108 | 82/108 |
| DistilBERT + LoRA, with casual tickets | 3 | 133/135 | 91/108 | 77/108 |
| DistilBERT + LoRA, with casual tickets | 4 | 133/135 | 93/108 | 84/108 |
| DistilBERT + LoRA, with casual tickets | 5 | 133/135 | 92/108 | 82/108 |
