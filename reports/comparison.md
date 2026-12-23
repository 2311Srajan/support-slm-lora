| System | Bitext test | Messy test 1 | Messy test 2 | p50 / p95 (messy 2) | Invalid answers |
|---|---|---|---|---|---|
| TF-IDF + logistic regression + casual tickets | 133/135 (98.5%) | 86/108 (79.6%) | 73/108 (67.6%) | 1.27 / 1.53 ms | 0 |
| DistilBERT + LoRA + casual tickets | 134/135 (99.3%) | 94/108 (87.0%) | 85/108 (78.7%) | 24.23 / 32.54 ms | 0 |
| TF-IDF + logistic regression | 133/135 (98.5%) | 53/108 (49.1%) | 52/108 (48.1%) | 1.05 / 1.12 ms | 0 |
| DistilBERT + LoRA | 135/135 (100.0%) | 62/108 (57.4%) | 54/108 (50.0%) | 22.27 / 28.84 ms | 0 |
