# V7 Large — Financial News Ablation Study

## Research question

Does incorporating FinBERT financial-news embeddings improve
cross-sectional stock-return ranking compared with disabling
news inputs?

## Experimental setup

- Architecture: V7 Large, 12 Transformer layers, hidden 768
- Distributed training: 16 NVIDIA A100 GPUs, four nodes
- Epochs: 30
- Per-GPU batch size: 1
- Seeds: 42, 7, 123, 2026, 314, 2718
- Training: 2010–2021
- Validation: 2022
- Checkpoint selection: maximum validation daily Spearman IC

The price-only ablation preserves the model architecture and
sets the news inputs and masks to zero/false.

## Results

| Seed | Price-only IC | News-enabled IC | News minus price |
|---|---:|---:|---:|
| 42 | 0.039783 | 0.043052 | +0.003269 |
| 7 | 0.035623 | 0.038263 | +0.002640 |
| 123 | 0.037514 | 0.034261 | -0.003253 |
| 2026 | 0.041473 | 0.037510 | -0.003963 |
| 314 | 0.037572 | 0.036189 | -0.001383 |
| 2718 | 0.038147 | 0.041173 | +0.003026 |
| Mean | 0.038352 | 0.038408 | +0.000056 |

Sample standard deviation of paired IC differences: 0.003316.

The news-enabled configuration performed better in 3/6 seeds.

## Interpretation

The measured average validation improvement from including
FinBERT news was negligible relative to seed-to-seed
variation. News did not provide a consistent benefit under
the tested configuration.

This does not establish that financial news is generally
unhelpful. The result is specific to our data, architecture,
training procedure and validation period.

## Limitations

- Checkpoints were selected using the same 2022 validation
  period used for this comparison.
- These results are not an independent generalization test.
- The news-disabled configuration retains the original
  multimodal architecture.
- Historical stock selection and news availability have
  point-in-time limitations.
- The previously frozen 2023 evaluation remains unchanged.

## Reproducibility

See news_ablation_comparison.csv for per-seed measurements.

Price-only Slurm jobs:
- 62167847
- 62167865
- 62167866
- 62167867
- 62167868
- 62192219

Launchers: slurm/v7_price_only_seed*.sbatch
Trainer: scripts/train_v7_ddp.py
