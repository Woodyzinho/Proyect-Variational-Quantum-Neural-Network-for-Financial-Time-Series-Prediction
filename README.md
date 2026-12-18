# Quantum and Hybrid Models for Gold Price Forecasting

A research-oriented Python project comparing a classically simulated variational quantum neural network (QNN), a quantum fidelity-kernel model, classical baselines, and simple statistical forecasting methods on historical gold prices.

> **Research status:** exploratory experiment. The circuits are simulated exactly with NumPy on a CPU. No quantum-processing unit (QPU), hardware noise, or finite-shot measurements are used. The results do **not** demonstrate quantum advantage.

## Project overview

The task is to forecast the daily closing price of gold (USD per troy ounce) from historical closing prices. The models operate on log returns and four rolling features:

- Most recent log return.
- Mean log return over the last 5 observations.
- Mean log return over the last 20 observations.
- Standard deviation of log returns over the last 20 observations.

The forecast is recursive from a single training cutoff: each predicted return is fed into the next forecast step.

## Models compared

1. **Variational QNN (simulated):** a 4-qubit state-vector circuit with a fixed data embedding, two variational layers, trainable RY/RZ angles, a CZ entangling chain, Pauli-Z expectation measurements, and a trainable classical linear readout. The 16 circuit parameters are optimized with Adam using parameter-shift gradients.
2. **Quantum fidelity kernel (simulated):** a state-vector feature map and fidelity kernel, followed by Kernel Ridge Regression.
3. **RBF kernel baseline:** classical RBF kernel with Kernel Ridge Regression.
4. **Historical drift:** extrapolates the mean historical log return.
5. **Persistence:** keeps the last observed closing price constant.

The QNN is a **hybrid quantum-classical model simulated on a classical computer**, not a model run on quantum hardware.

## Dataset and evaluation protocol

The input CSV is not included in this repository. The script expects at least two columns: `timestamp` and `close`. It can also validate optional `currency` and `unit` columns (`usd` and `ounce`). The delimiter used in the provided experiment was a semicolon (`;`).

For the reported run:

- Total observations: **6,177**.
- Training observations: **1,235** (approximately 20%).
- Holdout observations: **4,942** (approximately 80%).
- Training period ended: **2005-08-17**.
- The forecast was generated recursively from that single cutoff; the models were not refitted during the holdout period.
- Hyperparameter selection used three expanding-window validation blocks of 126 observations within the training portion.

**Important evaluation caveat:** the 80% holdout period had already been inspected during project development. Therefore, the reported holdout metrics are retrospective and exploratory, not a fully untouched blind-test estimate. A future study should reserve a new period or use a pre-registered rolling-origin evaluation protocol.

## Results

Metrics from the reported run on the 4,942-observation holdout:

| Model | MAE (USD/oz) | RMSE (USD/oz) | MAPE | R² |
|---|---:|---:|---:|---:|
| Variational QNN | 334.0174 | 407.5078 | 23.7533% | 0.3096 |
| Quantum fidelity kernel | 320.4933 | 396.9641 | 23.2712% | 0.3449 |
| Classical RBF | 326.3044 | 401.1979 | 23.4680% | 0.3308 |
| Historical drift | **317.2561** | **394.8546** | **23.1620%** | **0.3518** |
| Persistence | 949.9480 | 1069.0725 | 63.4286% | -3.7515 |

The variational QNN did not outperform the quantum-kernel, RBF, or historical-drift baselines in this experiment. Its normalized training MSE was 0.986694 versus a mean-return reference MSE of 1.0 (a 1.33% reduction). Replacing the Adam-trained linear readout with least squares changed the training MSE only slightly (0.986694 to 0.986406) and barely changed its correlation with the target (0.11648 to 0.11659). These diagnostics suggest that the current circuit/readout representation extracts limited predictive signal from the selected features; they do not establish the cause conclusively.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── qnn_gold_prediction_v2.py
├── data/
│   └── README.md
└── results/
    └── README.md
```

Generated result files can be added under `results/` after running the script. The raw dataset is deliberately not included; check its license and redistribution terms before sharing it.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## Run

Place the source CSV at `data/final_gold_data.csv`, then run:

```bash
python qnn_gold_prediction_v2.py --csv data/final_gold_data.csv --salida results --sep ";"
```

The script writes metrics, daily predictions, annual summaries, temporal-validation records, a JSON protocol record, saved model parameters, and plots to the output directory.

## Main outputs

- `metricas.csv` — aggregate holdout metrics for all models.
- `predicciones_diarias.csv` — daily actual values and forecasts.
- `comparacion_anual.csv` — annual forecast summaries and errors.
- `validacion_temporal.csv` — temporal validation scores.
- `protocolo.json` — data hash, split, configuration, and experiment metadata.
- `comparacion_oro.png` — actual prices and model forecasts with a metric comparison.
- `entrenamiento_qnn.png` — QNN training-loss curve.
- `modelo_*.npz` — saved parameters for the trained models.

## Limitations and next steps

- Exact state-vector simulation on CPU is not equivalent to execution on quantum hardware.
- No quantum advantage is claimed or demonstrated.
- The QNN's predictive performance is modest and below several baselines in the reported run.
- A single long recursive forecast is sensitive to regime changes and accumulated forecast error.
- The current feature set is intentionally small; further feature and architecture experiments should be selected using training-only temporal validation.
- The reported holdout period is not a pristine blind test because it was inspected during development.

## Reproducibility

The script records the input file's SHA-256 hash and software versions in `protocolo.json`. For a reproducible comparison, keep the input dataset fixed, retain the generated protocol file, and report any changes to the split, hyperparameters, features, or circuit architecture.
