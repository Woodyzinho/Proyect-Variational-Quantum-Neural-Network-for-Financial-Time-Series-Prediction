# Methodology

## 1. Research objective

This experiment studies whether a classically simulated variational quantum neural network (QNN) or a quantum fidelity-kernel model can forecast the daily closing price of gold from historical price information. Both are compared with a classical radial-basis-function (RBF) kernel and two simple statistical baselines.

The task is framed as one-step log-return prediction followed by a recursive multi-step price forecast. The experiment is exploratory: it evaluates one historical split and does not claim quantum advantage.

## 2. Data and preprocessing

The input file is a local CSV (`final_gold_data.csv`) with at least:

- `timestamp`: observation date;
- `close`: closing price.

The script parses dates, converts closing prices to numeric values, sorts observations chronologically, rejects missing/duplicate dates and non-finite or non-positive closing prices, and optionally checks `currency=usd` and `unit=ounce` when those columns exist. The reported run used a semicolon delimiter (`;`). The CSV itself is not included; its original provider and licensing terms have not been independently verified here.

The reported dataset contained **6,177 observations**. The model input is the closing-price series only; other CSV columns are not used by the forecasting models.

### 2.1 Log returns

For closing prices \(P_t\), the model target is the one-period log return:

\[
r_t = \log(P_t)-\log(P_{t-1}).
\]

Each supervised example uses the previous 20 known returns to predict the next return. Four features are calculated:

1. most recent log return, \(r_{t-1}\);
2. mean of the latest 5 returns;
3. mean of the latest 20 returns;
4. population standard deviation of the latest 20 returns.

Feature means and standard deviations, and target mean and standard deviation, are estimated using only the relevant training window. Near-zero feature scales are replaced with 1 to avoid division by zero.

## 3. Chronological split and validation

The data are sorted by timestamp and split chronologically using:

\[
N_{train}=\lfloor 0.20N\rfloor.
\]

For the reported run:

| Partition | Observations | Share |
|---|---:|---:|
| Training | 1,235 | 19.9935% |
| Holdout | 4,942 | 80.0065% |
| Total | 6,177 | 100% |

The training segment ended on **2005-08-17**. The remaining observations were forecast recursively from this single origin; the models were not refitted during the holdout period.

Hyperparameter selection is performed only inside the first 20% training segment using three expanding-window validation blocks of 126 observations each. The validation score is the root mean squared error (RMSE) of log price over each block. For the quantum and RBF kernel models, the regularization candidates are \(\alpha\in\{0.1,1,10\}\), while the decay candidates are \(\tau\in\{21,63,126,252,\infty\}\) observations. For the QNN, the decay value is selected over the same five candidates; its epoch count, batch size, learning rate and seed are fixed in the script.

The reported run selected \(\tau=21\) observations for the QNN, quantum-kernel and RBF forecasts. The kernel models selected \(\alpha=10\).

## 4. Forecast damping and recursive rollout

After predicting a raw next log return, the code applies a mean-reverting damping term:

\[
\widehat r_{t+h}=\bar r_{train}+\exp(-h/\tau)\left(\widetilde r_{t+h}-\bar r_{train}\right),
\]

where \(\widetilde r\) is the model's raw return prediction, \(\bar r_{train}\) is the mean training log return, and \(h\) is the forecast step from the origin. When \(\tau=\infty\), no damping is applied.

The predicted return is converted to a price by accumulating log returns:

\[
\widehat P_{t+h}=\widehat P_{t+h-1}\exp(\widehat r_{t+h}).
\]

Each predicted return is appended to the rolling history and used to create the next forecast. This creates a single-origin recursive forecast over the full holdout horizon.

## 5. Models

### 5.1 Variational quantum neural network (QNN)

The QNN is a hybrid quantum-classical model simulated exactly using NumPy state vectors on a CPU. It is not executed on a quantum processor.

- **Qubits:** 4 (state-vector dimension \(2^4=16\)).
- **Data embedding:** the four standardized features are encoded with single-qubit RY rotations using angles \(2\arctan(z_j)\).
- **Variational ansatz:** two layers, each applying trainable RZ rotations, a nearest-neighbour CZ chain \((0,1),(1,2),(2,3)\), and trainable RY rotations.
- **Trainable circuit parameters:** \(2\times4\times2=16\) angles.
- **Measurements:** expectation values of Pauli-Z on each of the four qubits.
- **Classical readout:** a trainable linear layer with four weights and one bias.
- **Optimization:** Adam, 80 epochs, mini-batch size 128, learning rate 0.02, seed 42. Circuit-angle gradients are computed with the parameter-shift rule. The readout weights and bias are optimized together with the circuit parameters.

The training objective is mean squared error (MSE) on standardized log returns, with a small L2 penalty on the readout weights. The baseline MSE is the error obtained by predicting the training-period mean return for every training sample.

### 5.2 Quantum fidelity-kernel model

A separate fixed quantum feature map encodes the four standardized features in a four-qubit state vector. It uses two layers of data-dependent RY/RZ rotations with a CZ chain. The kernel is the state fidelity:

\[
K(x,z)=|\langle\phi(x)|\phi(z)\rangle|^2.
\]

Kernel Ridge Regression (KRR) is fitted to the standardized log-return target. Unlike the QNN, this model does not train variational circuit angles; the feature map is fixed and KRR coefficients are fitted classically.

### 5.3 Classical RBF kernel

A classical RBF kernel is used with Kernel Ridge Regression. Its fixed kernel parameter in the script is \(\gamma=1/4\), corresponding to the four input features. The regularization parameter \(\alpha\) is selected through the training-only temporal validation procedure.

### 5.4 Statistical baselines

- **Historical drift:** extrapolates the mean log return observed in the training segment.
- **Persistence:** holds the last training closing price constant throughout the forecast horizon.

## 6. Evaluation metrics

The final forecasts are compared with the observed closing prices over the 4,942-observation holdout using:

- **MAE:** mean absolute error in USD per ounce;
- **RMSE:** root mean squared error in USD per ounce;
- **MAPE:** mean absolute percentage error;
- **R²:** coefficient of determination.

The annual summary reports mean observed and predicted prices for each calendar year represented in the holdout. The first and last years (2005 and 2025) are partial periods in the reported dataset.

## 7. Reported configuration and results

The reported QNN run used the configuration described above and selected a 21-observation damping time constant. Its training MSE decreased from a mean-return baseline of 1.000000 to 0.986694, a 1.331% reduction. This is a small improvement over the training baseline.

The reported holdout metrics are:

| Model | MAE (USD/oz) | RMSE (USD/oz) | MAPE | R² |
|---|---:|---:|---:|---:|
| Variational QNN | 334.0174 | 407.5078 | 23.7533% | 0.3096 |
| Quantum fidelity kernel | 320.4933 | 396.9641 | 23.2712% | 0.3449 |
| Classical RBF | 326.3044 | 401.1979 | 23.4680% | 0.3308 |
| Historical drift | **317.2561** | **394.8546** | **23.1620%** | **0.3518** |
| Persistence | 949.9480 | 1069.0725 | 63.4286% | -3.7515 |

The historical-drift baseline achieved the best overall holdout metrics. The quantum fidelity-kernel model outperformed the RBF baseline by a small margin, while the variational QNN did not outperform the quantum-kernel, RBF or historical-drift models.

A separate training-only readout diagnostic compared the Adam-trained QNN readout with ordinary least squares while keeping the fitted circuit parameters fixed:

| Readout | Training MSE | Prediction standard deviation | Correlation with target |
|---|---:|---:|---:|
| Adam | 0.986694 | 0.124909 | 0.116482 |
| Ordinary least squares | 0.986406 | 0.116593 | 0.116594 |

The near-identical results indicate that replacing the linear readout optimizer alone does not materially improve the fit. The low training correlation and low prediction variability suggest that the current feature-map/circuit/readout combination extracts only a limited predictive signal from the selected inputs. This observation is diagnostic, not proof of a single underlying cause.

## 8. Computational implementation

All quantum circuits are simulated by exact state-vector operations implemented with NumPy on a CPU. The experiment uses no QPU, no noise model, and no finite-shot measurement sampling. Classical optimization, matrix operations and kernel regression are also executed on the classical computer. Consequently, the term *quantum* refers to the mathematical circuit/state representation used by the simulator; the results do not establish a computational or predictive quantum advantage.

## 9. Limitations and reproducibility considerations

1. **No quantum hardware:** exact CPU simulation is not hardware execution and does not demonstrate quantum advantage.
2. **Modest QNN fit:** the QNN reduces the normalized training MSE only slightly and has low correlation with the training target.
3. **Holdout has been inspected:** the 80% holdout period was already examined during project development. The reported metrics are retrospective and exploratory, not an untouched blind-test result.
4. **Single forecast origin:** recursive errors accumulate and the model cannot adapt to structural breaks or changing market regimes during the holdout.
5. **Limited predictors:** only closing-price-derived return features are used; macroeconomic variables, market drivers and external features are excluded.
6. **Data provenance:** the raw input CSV and its provider/license information are not included or independently verified.
7. **No formal uncertainty estimates:** the reported point forecasts do not include prediction intervals or uncertainty calibration.

For a stronger follow-up study, reserve a new untouched period or define a pre-registered rolling-origin backtest, compare multiple forecast origins, and report runtime and uncertainty metrics alongside predictive accuracy.
