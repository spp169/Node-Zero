# AAPL development baseline

## Setup
- Data: FNSPID AAPL daily prices.
- Input: 30 trading days with five market features.
- Target: Next trading day's adjusted-close return.
- Classes: DOWN below -0.50%, UP above +0.55%, FLAT otherwise.
- Training targets: 1981-01-28 through 2017-12-29.
- Validation targets: 2018-01-02 through 2020-12-31.
- Normalization fitted on training inputs only.
- Model: 1 Transformer layer, 4 heads, width 32, dropout 0.1.
- AdamW: learning rate 0.001, weight decay 0.01.
- Batch size: 64. Epochs: 5. Random seed: 42.
- Checkpoint selected by lowest validation loss.
- Environment: Apple Silicon Mac, Python 3.9.6,
  PyTorch 2.6.0, NumPy 1.26.4.

## Validation results
- Selected epoch: 5.
- Cross-entropy loss: 1.0642.
- Accuracy: 41.93%.
- Always-UP baseline accuracy: 41.14%.
- Balanced accuracy: 40.36%.
- Always-UP baseline balanced accuracy: 33.33%.

| Actual class | Predicted DOWN | Predicted FLAT | Predicted UP |
|---|---:|---:|---:|
| DOWN | 33 | 66 | 133 |
| FLAT | 4 | 105 | 104 |
| UP | 26 | 106 | 179 |

## Interpretation
The model predicts all three classes but identifies only
14.22% of DOWN days. Its accuracy is slightly above the
majority-class baseline. One stock and one random seed
do not establish reliable forecasting performance.

## Limitations
Development experiment only. No news inputs, portfolio
simulation, distributed training, or test-set evaluation.
Historical price-adjustment conventions need further review.
Split dates must be aligned with news coverage for multimodal work.

## Reproduce
Run from the repository root after obtaining AAPL.csv:

python -m preprocessing.prepare_market
python -m training.train_market