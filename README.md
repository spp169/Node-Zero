# Node Zero - Distributed Multimodal Financial Forecasting
## Market-only baseline

The initial model uses 30 days of market features to predict
three classes: DOWN, FLAT, or UP.

### Local setup

Create and activate a Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Run the synthetic test

From the Node-Zero project folder:

```bash
python -m experiments.smoke_test
```

The test checks model output, gradients, parameter updates,
probabilities, and checkpoint saving and loading.

Tested on an Apple Silicon Mac with Python 3.9.6,
PyTorch 2.6.0, and NumPy 1.26.4.

This test uses synthetic data. No financial performance
has been evaluated yet.