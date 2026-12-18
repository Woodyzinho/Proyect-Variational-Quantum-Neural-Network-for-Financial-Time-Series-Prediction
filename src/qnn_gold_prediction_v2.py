from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits


TRAIN_FRACTION = 0.20
WINDOW = 20
N_QUBITS = 4
LAYERS = 2
ALPHAS = (0.1, 1.0, 10.0)
DECAYS = (21.0, 63.0, 126.0, 252.0, float("inf"))
CV_FOLDS = 3
CV_HORIZON = 126  # Observaciones por bloque; aproximadamente medio año bursátil.
QNN_EPOCHS = 80
QNN_BATCH_SIZE = 128
QNN_LEARNING_RATE = 0.02
QNN_SEED = 42
FEATURE_NAMES = ("retorno_ultimo", "retorno_medio_5", "retorno_medio_20", "volatilidad_20")
MODEL_LABELS = {
    "qnn": "QNN variacional (simulada)",
    "cuantico": "Kernel cuántico (simulado)",
    "rbf": "RBF clásico híbrido",
    "deriva": "Deriva logarítmica histórica",
    "persistencia": "Último cierre constante",
}


def load_data(path: Path, sep: str = ";") -> pd.DataFrame:
    """Validación estricta: no se rellenan huecos usando valores del futuro."""
    df = pd.read_csv(path, sep=sep)
    if not {"timestamp", "close"}.issubset(df.columns):
        raise ValueError("El CSV debe contener timestamp y close; revisa --sep.")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
    df["close"] = pd.to_numeric(df["close"], errors="raise")
    if df["timestamp"].isna().any() or df["timestamp"].duplicated().any():
        raise ValueError("Hay fechas vacías o duplicadas; resuélvelas antes de entrenar.")
    if not np.isfinite(df["close"]).all() or (df["close"] <= 0).any():
        raise ValueError("Todos los cierres deben ser finitos y positivos.")
    for col, expected in (("currency", "usd"), ("unit", "ounce")):
        if col in df and not df[col].astype(str).str.lower().eq(expected).all():
            raise ValueError(f"Se esperaba {col}={expected} para todas las filas.")
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)


def _numeric_vector(values, name: str) -> np.ndarray:
    """Convierte escalares o arreglos anidados en un vector float64."""
    raw = np.asarray(values, dtype=object)
    parts = []
    for item in raw.reshape(-1):
        try:
            piece = np.asarray(item, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} contiene un valor que no es numérico: {item!r}") from exc
        parts.extend(piece.tolist())
    return np.asarray(parts, dtype=np.float64)


def history_features(returns: np.ndarray) -> np.ndarray:
    """Cuatro características escalares calculadas con retornos ya conocidos."""
    r = np.asarray(returns, dtype=np.float64).reshape(-1)[-WINDOW:]
    if r.size < WINDOW:
        raise ValueError(f"Se necesitan al menos {WINDOW} retornos anteriores; recibidos: {r.size}.")
    features = np.array(
        [float(r[-1]), float(np.mean(r[-5:])), float(np.mean(r)), float(np.std(r, ddof=0))],
        dtype=np.float64,
    )
    if features.shape != (N_QUBITS,):
        raise ValueError(f"history_features debía devolver ({N_QUBITS},), devolvió {features.shape}.")
    return features


def supervised(close: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """X[j] usa r[j-20:j]; y[j] es r[j], todavía desconocido en ese momento."""
    close = np.asarray(close, dtype=np.float64).reshape(-1)
    if close.size < WINDOW + 2:
        raise ValueError(f"Se necesitan al menos {WINDOW + 2} precios de cierre.")
    if not np.all(np.isfinite(close)) or np.any(close <= 0):
        raise ValueError("Los precios de cierre deben ser finitos y positivos.")
    r = np.diff(np.log(close))
    x = np.stack([history_features(r[:j]) for j in range(WINDOW, len(r))])
    x = np.asarray(x, dtype=np.float64).reshape(-1, N_QUBITS)
    y = np.asarray(r[WINDOW:], dtype=np.float64).reshape(-1)
    if x.shape[0] != y.size:
        raise ValueError(f"X e y tienen distinto número de observaciones: {x.shape} frente a {y.shape}.")
    return x, y


def ry(states: np.ndarray, angles: np.ndarray, qubit: int) -> None:
    """RY(theta) sobre vectores de estado por filas; orden de bits little endian."""
    ids = np.arange(states.shape[1])
    zero = ids[(ids & (1 << qubit)) == 0]
    one = zero | (1 << qubit)
    a, b = states[:, zero].copy(), states[:, one].copy()
    c, s = np.cos(angles[:, None] / 2), np.sin(angles[:, None] / 2)
    states[:, zero], states[:, one] = c * a - s * b, s * a + c * b


def rz(states: np.ndarray, angles: np.ndarray, qubit: int) -> None:
    ids = np.arange(states.shape[1])
    signs = np.where((ids & (1 << qubit)) == 0, -1.0, 1.0)
    states *= np.exp(0.5j * angles[:, None] * signs[None, :])


def cz(states: np.ndarray, first: int, second: int) -> None:
    ids = np.arange(states.shape[1])
    both = ((ids & (1 << first)) != 0) & ((ids & (1 << second)) != 0)
    states[:, both] *= -1


def quantum_states(z: np.ndarray) -> np.ndarray:
    """Codificación cuántica de 4 variables; dos capas RY/RZ y CZ en cadena.

    theta = 2 arctan(z) permite transformar entradas nuevas sin ajustar su escala.
    En cada capa: RY(theta_q), RZ(theta_q**2/pi), CZ(0,1), CZ(1,2), CZ(2,3).
    La segunda codificación sigue al primer entrelazamiento, por lo que este
    puede modificar la fidelidad. El último CZ común no cambia el kernel.
    """
    z = np.atleast_2d(np.asarray(z, dtype=float))
    if z.shape[1] != N_QUBITS:
        raise ValueError("Este circuito espera exactamente cuatro características.")
    theta = 2 * np.arctan(z)
    states = np.zeros((len(z), 2 ** N_QUBITS), dtype=complex)
    states[:, 0] = 1
    for _ in range(LAYERS):
        for q in range(N_QUBITS):
            ry(states, theta[:, q], q)
            rz(states, theta[:, q] ** 2 / np.pi, q)
        for q in range(N_QUBITS - 1):
            cz(states, q, q + 1)
    return states


def fidelity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """K(x,z) = |<phi(x)|phi(z)>|². Simulación exacta, sin ruido ni shots."""
    return np.abs(a.conj() @ b.T) ** 2


def apply_ry_parameter(states: np.ndarray, angle: float, qubit: int) -> None:
    """Aplica una RY con ángulo escalar entrenable a todo el minibatch."""
    ids = np.arange(states.shape[1])
    zero = ids[(ids & (1 << qubit)) == 0]
    one = zero | (1 << qubit)
    a, b = states[:, zero].copy(), states[:, one].copy()
    c, sn = np.cos(angle / 2), np.sin(angle / 2)
    states[:, zero], states[:, one] = c * a - sn * b, sn * a + c * b


def apply_rz_parameter(states: np.ndarray, angle: float, qubit: int) -> None:
    """Aplica una RZ con ángulo escalar entrenable a todo el minibatch."""
    ids = np.arange(states.shape[1])
    signs = np.where((ids & (1 << qubit)) == 0, -1.0, 1.0)
    states *= np.exp(0.5j * angle * signs[None, :])


def qnn_expectations(z: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Expectaciones <Z_q> de una QNN variacional simulada por vector de estado.

    El embedding de datos es fijo. Los ángulos theta de las puertas RY/RZ
    variacionales sí se entrenan. Cada capa aplica RZ, una cadena CZ y después
    RY; el orden hace observables los ángulos RZ frente a mediciones Pauli-Z.
    Devuelve cuatro mediciones, una por cúbit.
    """
    z = np.atleast_2d(np.asarray(z, dtype=float))
    if z.shape[1] != N_QUBITS:
        raise ValueError(f"La QNN espera {N_QUBITS} características por observación.")
    expected_shape = (LAYERS, N_QUBITS, 2)
    if theta.shape != expected_shape:
        raise ValueError(f"theta debe tener forma {expected_shape}.")

    # Codificación de las cuatro características en rotaciones RY.
    input_angles = 2.0 * np.arctan(z)
    states = np.zeros((len(z), 2 ** N_QUBITS), dtype=complex)
    states[:, 0] = 1.0
    for q in range(N_QUBITS):
        ry(states, input_angles[:, q], q)

    # Ansatz variacional: RZ -> CZ -> RY en cada capa.
    # Este orden es intencional: la rotación RY posterior a RZ/CZ convierte
    # las fases relativas en cambios de probabilidad observables en Pauli-Z.
    # Así evitamos parámetros RZ muertos en la última capa.
    for layer in range(LAYERS):
        for q in range(N_QUBITS):
            apply_rz_parameter(states, float(theta[layer, q, 1]), q)
        for q in range(N_QUBITS - 1):
            cz(states, q, q + 1)
        for q in range(N_QUBITS):
            apply_ry_parameter(states, float(theta[layer, q, 0]), q)

    probabilities = np.abs(states) ** 2
    basis = np.arange(2 ** N_QUBITS)
    z_signs = np.stack([
        np.where((basis & (1 << q)) == 0, 1.0, -1.0)
        for q in range(N_QUBITS)
    ])
    return probabilities @ z_signs.T


def qnn_batch_loss_grad(
    z: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    readout: np.ndarray,
    bias: float,
    l2: float = 1e-4,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """MSE y gradientes exactos parameter-shift para los ángulos entrenables."""
    expectations = qnn_expectations(z, theta)
    prediction = expectations @ readout + bias
    residual = prediction - y
    loss = float(np.mean(residual ** 2) + l2 * np.sum(readout ** 2))

    grad_readout = (2.0 / len(y)) * (expectations.T @ residual) + 2.0 * l2 * readout
    grad_bias = float(2.0 * np.mean(residual))
    grad_theta = np.zeros_like(theta)

    # Para una rotación RY/RZ que aparece una sola vez, la regla parameter-shift
    # exacta es d<f>/dtheta = [f(theta+pi/2)-f(theta-pi/2)]/2.
    shift = np.pi / 2.0
    for index in np.ndindex(theta.shape):
        plus = theta.copy()
        minus = theta.copy()
        plus[index] += shift
        minus[index] -= shift
        d_expectations = 0.5 * (
            qnn_expectations(z, plus) - qnn_expectations(z, minus)
        )
        d_prediction = d_expectations @ readout
        grad_theta[index] = 2.0 * np.mean(residual * d_prediction)

    return loss, grad_theta, grad_readout, grad_bias


@dataclass
class VariationalQNNForecaster:
    """Regresor híbrido con circuito variacional y lectura clásica entrenable."""
    decay: float = float("inf")
    epochs: int = QNN_EPOCHS
    batch_size: int = QNN_BATCH_SIZE
    learning_rate: float = QNN_LEARNING_RATE
    seed: int = QNN_SEED

    def __post_init__(self) -> None:
        if self.decay <= 0 or np.isnan(self.decay):
            raise ValueError("decay debe ser positivo.")
        if self.epochs < 1 or self.batch_size < 1 or self.learning_rate <= 0:
            raise ValueError("epochs, batch_size y learning_rate deben ser positivos.")

    def fit(self, close: np.ndarray, verbose: bool = False) -> "VariationalQNNForecaster":
        close = np.asarray(close, dtype=np.float64).reshape(-1)
        x, y = supervised(close)
        self.x_mean = x.mean(axis=0)
        self.x_scale = x.std(axis=0)
        self.x_scale[self.x_scale < 1e-12] = 1.0
        self.y_mean = float(y.mean())
        self.y_scale = float(y.std()) or 1.0
        z = (x - self.x_mean) / self.x_scale
        target = (y - self.y_mean) / self.y_scale
        # Referencia: predecir siempre el retorno medio del tramo de ajuste.
        self.baseline_train_mse = float(np.mean(target ** 2))

        rng = np.random.default_rng(self.seed)
        theta = rng.normal(0.0, 0.25, size=(LAYERS, N_QUBITS, 2))
        readout = rng.normal(0.0, 0.1, size=N_QUBITS)
        bias = 0.0

        # Adam para los parámetros cuánticos y la capa lineal de lectura.
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m_theta, v_theta = np.zeros_like(theta), np.zeros_like(theta)
        m_readout, v_readout = np.zeros_like(readout), np.zeros_like(readout)
        m_bias = v_bias = 0.0
        step = 0
        history = []

        for epoch in range(1, self.epochs + 1):
            order = rng.permutation(len(z))
            for start in range(0, len(z), self.batch_size):
                batch = order[start:start + self.batch_size]
                loss, g_theta, g_readout, g_bias = qnn_batch_loss_grad(
                    z[batch], target[batch], theta, readout, bias
                )
                step += 1
                m_theta = beta1 * m_theta + (1 - beta1) * g_theta
                v_theta = beta2 * v_theta + (1 - beta2) * (g_theta ** 2)
                m_readout = beta1 * m_readout + (1 - beta1) * g_readout
                v_readout = beta2 * v_readout + (1 - beta2) * (g_readout ** 2)
                m_bias = beta1 * m_bias + (1 - beta1) * g_bias
                v_bias = beta2 * v_bias + (1 - beta2) * (g_bias ** 2)

                correction1 = 1 - beta1 ** step
                correction2 = 1 - beta2 ** step
                theta -= self.learning_rate * (m_theta / correction1) / (np.sqrt(v_theta / correction2) + eps)
                readout -= self.learning_rate * (m_readout / correction1) / (np.sqrt(v_readout / correction2) + eps)
                bias -= self.learning_rate * (m_bias / correction1) / (np.sqrt(v_bias / correction2) + eps)

            epoch_prediction = qnn_expectations(z, theta) @ readout + bias
            epoch_loss = float(np.mean((epoch_prediction - target) ** 2))
            history.append(epoch_loss)
            if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == self.epochs):
                print(f"QNN época {epoch:03d}/{self.epochs}: MSE_entrenamiento={epoch_loss:.6f}", flush=True)

        self.theta = theta
        self.readout = readout
        self.bias = float(bias)
        self.loss_history = np.asarray(history, dtype=np.float64)
        self.final_train_mse = float(self.loss_history[-1])
        self.training_gain_pct = (
            100.0 * (self.baseline_train_mse - self.final_train_mse) / self.baseline_train_mse
            if self.baseline_train_mse > 0 else 0.0
        )
        if verbose:
            print(
                "Diagnóstico QNN: "
                f"MSE referencia (retorno medio)={self.baseline_train_mse:.6f}; "
                f"MSE final={self.final_train_mse:.6f}; "
                f"mejora={self.training_gain_pct:.3f}%",
                flush=True,
            )
        self.last_returns = np.diff(np.log(close))[-WINDOW:]
        self.mean_log_return = float(np.diff(np.log(close)).mean())
        self.last_close = float(close[-1])
        return self

    def predict_return(self, recent_returns: np.ndarray) -> float:
        """Predice el siguiente retorno logarítmico con una sola observación."""
        features = _numeric_vector(history_features(recent_returns), "features")
        x_mean = _numeric_vector(self.x_mean, "self.x_mean")
        x_scale = _numeric_vector(self.x_scale, "self.x_scale")

        expected = (N_QUBITS,)
        if features.shape != expected or x_mean.shape != expected or x_scale.shape != expected:
            raise ValueError(
                'Se esperaban cuatro características. '
                f'features={features.shape}, x_mean={x_mean.shape}, x_scale={x_scale.shape}'
            )
        if not np.all(np.isfinite(features)) or not np.all(np.isfinite(x_mean)) or not np.all(np.isfinite(x_scale)):
            raise ValueError('Las características y sus escalas deben ser valores finitos.')
        if np.any(x_scale <= 0):
            raise ValueError('Todas las escalas x_scale deben ser positivas.')

        z = ((features - x_mean) / x_scale).reshape(1, N_QUBITS)
        expectations = np.asarray(qnn_expectations(z, self.theta), dtype=np.float64)
        if expectations.shape != (1, N_QUBITS):
            raise ValueError(f'La QNN devolvió una forma inesperada: {expectations.shape}.')

        weights = np.asarray(self.readout, dtype=np.float64).reshape(-1)
        if weights.shape != (N_QUBITS,):
            raise ValueError(f'La lectura clásica debe tener forma ({N_QUBITS},), no {weights.shape}.')

        normalized = float(np.dot(expectations[0], weights) + float(self.bias))
        return float(self.y_mean + self.y_scale * normalized)

    def forecast(self, horizon: int) -> np.ndarray:
        recent = self.last_returns.copy()
        log_price = np.log(self.last_close)
        predicted = np.empty(horizon)
        for h in range(horizon):
            raw_return = self.predict_return(recent)
            if np.isinf(self.decay):
                next_return = raw_return
            else:
                weight = np.exp(-h / self.decay)
                next_return = self.mean_log_return + weight * (raw_return - self.mean_log_return)
            log_price += next_return
            if not np.isfinite(log_price) or abs(log_price) > 700:
                raise FloatingPointError("El pronóstico recursivo de la QNN diverge numéricamente.")
            predicted[h] = np.exp(log_price)
            recent = np.append(recent[1:], next_return)
        return predicted

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path, model_type="variational_qnn", decay=self.decay,
            epochs=self.epochs, batch_size=self.batch_size,
            learning_rate=self.learning_rate, seed=self.seed,
            x_mean=self.x_mean, x_scale=self.x_scale,
            y_mean=self.y_mean, y_scale=self.y_scale,
            theta=self.theta, readout=self.readout, bias=self.bias,
            last_returns=self.last_returns, last_close=self.last_close,
            mean_log_return=self.mean_log_return,
            loss_history=self.loss_history,
            baseline_train_mse=self.baseline_train_mse,
            final_train_mse=self.final_train_mse,
            training_gain_pct=self.training_gain_pct,
        )

    @classmethod
    def load(cls, path: Path) -> "VariationalQNNForecaster":
        """Restaura una QNN previamente guardada, lista para pronosticar."""
        with np.load(path, allow_pickle=False) as data:
            model = cls(
                decay=float(data["decay"]), epochs=int(data["epochs"]),
                batch_size=int(data["batch_size"]),
                learning_rate=float(data["learning_rate"]), seed=int(data["seed"]),
            )
            for key in ("x_mean", "x_scale", "theta", "readout", "last_returns", "loss_history"):
                setattr(model, key, data[key])
            for key in ("y_mean", "y_scale", "bias", "last_close", "mean_log_return"):
                setattr(model, key, float(data[key]))
            for key in ("baseline_train_mse", "final_train_mse", "training_gain_pct"):
                if key in data:
                    setattr(model, key, float(data[key]))
        return model


def rbf_kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    distances = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    return np.exp(-np.maximum(distances, 0) / N_QUBITS)


@dataclass
class KernelForecaster:
    kind: str
    alpha: float
    decay: float = float("inf")

    def __post_init__(self) -> None:
        if self.kind not in ("cuantico", "rbf"):
            raise ValueError("kind debe ser cuantico o rbf.")
        if not np.isfinite(self.alpha) or self.alpha <= 0 or self.decay <= 0 or np.isnan(self.decay):
            raise ValueError("alpha debe ser finito y positivo; decay debe ser positivo.")

    def fit(self, close: np.ndarray) -> "KernelForecaster":
        close = np.asarray(close, dtype=np.float64).reshape(-1)
        x, y = supervised(close)
        # Las medias y desviaciones se ajustan exclusivamente con este tramo.
        self.x_mean = x.mean(axis=0)
        self.x_scale = x.std(axis=0)
        self.x_scale[self.x_scale < 1e-12] = 1
        self.y_mean = float(y.mean())
        self.y_scale = float(y.std()) or 1.0
        z = (x - self.x_mean) / self.x_scale
        self.train_rep = quantum_states(z) if self.kind == "cuantico" else z
        kernel = fidelity if self.kind == "cuantico" else rbf_kernel
        k = kernel(self.train_rep, self.train_rep)
        k = (k + k.T) / 2
        k.flat[::len(k) + 1] += self.alpha
        self.weights = cho_solve(cho_factor(k, lower=True), (y - self.y_mean) / self.y_scale)
        self.last_returns = np.diff(np.log(close))[-WINDOW:]
        self.mean_log_return = float(np.diff(np.log(close)).mean())
        self.last_close = float(close[-1])
        return self

    def predict_return(self, recent_returns: np.ndarray) -> float:
        z = ((history_features(recent_returns) - self.x_mean) / self.x_scale)[None, :]
        if self.kind == "cuantico":
            k = fidelity(quantum_states(z), self.train_rep)
        else:
            k = rbf_kernel(z, self.train_rep)
        return float(self.y_mean + self.y_scale * (k @ self.weights)[0])

    def forecast(self, horizon: int) -> np.ndarray:
        """La función no recibe valores reales del período que pronostica."""
        recent = self.last_returns.copy()
        log_price = np.log(self.last_close)
        predicted = np.empty(horizon)
        for h in range(horizon):
            raw_return = self.predict_return(recent)
            # Modelo híbrido: a largo plazo, el retorno esperado converge a la
            # media histórica del entrenamiento. tau también se elige solo en CV.
            # Con tau=infinito se reproduce la versión recursiva sin amortiguar.
            if np.isinf(self.decay):
                # Evita sumar y restar la media: diferencias de redondeo mínimas
                # pueden amplificarse en una trayectoria recursiva inestable.
                r_next = raw_return
            else:
                weight = np.exp(-h / self.decay)
                r_next = self.mean_log_return + weight * (raw_return - self.mean_log_return)
            log_price += r_next
            if not np.isfinite(log_price) or abs(log_price) > 700:
                raise FloatingPointError("El pronóstico recursivo diverge numéricamente.")
            predicted[h] = np.exp(log_price)
            recent = np.append(recent[1:], r_next)
        return predicted

    def save(self, path: Path) -> None:
        np.savez_compressed(path, kind=self.kind, alpha=self.alpha, decay=self.decay,
                            x_mean=self.x_mean, x_scale=self.x_scale,
                            y_mean=self.y_mean, y_scale=self.y_scale,
                            train_rep=self.train_rep, weights=self.weights,
                            last_returns=self.last_returns, last_close=self.last_close,
                            mean_log_return=self.mean_log_return)

    @classmethod
    def load(cls, path: Path) -> "KernelForecaster":
        with np.load(path, allow_pickle=False) as data:
            model = cls(str(data["kind"]), float(data["alpha"]), float(data["decay"]))
            for key in ("x_mean", "x_scale", "train_rep", "weights", "last_returns"):
                setattr(model, key, data[key])
            for key in ("y_mean", "y_scale", "last_close", "mean_log_return"):
                setattr(model, key, float(data[key]))
        return model


def select_alpha(train: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Tres bloques temporales expansivos, todos dentro del primer 20 %."""
    n = len(train)
    if n - CV_FOLDS * CV_HORIZON <= WINDOW + 50:
        raise ValueError("Datos insuficientes para tres bloques de validación de 126 observaciones.")
    rows = []
    for kind in ("cuantico", "rbf"):
        for alpha in ALPHAS:
            for fold in range(CV_FOLDS):
                end = n - (CV_FOLDS - fold) * CV_HORIZON
                fit_close = train["close"].iloc[:end].to_numpy()
                model = KernelForecaster(kind, alpha).fit(fit_close)
                actual = train["close"].iloc[end:end + CV_HORIZON].to_numpy()
                for decay in DECAYS:
                    model.decay = decay
                    predicted = model.forecast(CV_HORIZON)
                    score = float(np.sqrt(np.mean((np.log(predicted) - np.log(actual)) ** 2)))
                    rows.append(dict(modelo=kind, alpha=alpha, tau_observaciones=decay, bloque=fold + 1,
                                     fin_ajuste=str(train["timestamp"].iloc[end - 1].date()),
                                     inicio_validacion=str(train["timestamp"].iloc[end].date()),
                                     fin_validacion=str(train["timestamp"].iloc[end + CV_HORIZON - 1].date()),
                                     n_ajuste=end, n_validacion=CV_HORIZON, RMSE_log=score))
            print(f"Validación {kind}, alpha={alpha}: cinco opciones de amortiguación evaluadas.", flush=True)
    cv = pd.DataFrame(rows)
    scores = cv.groupby(["modelo", "alpha", "tau_observaciones"], as_index=False)["RMSE_log"].mean()
    selected = {}
    for kind in ("cuantico", "rbf"):
        best = scores[scores.modelo == kind].sort_values(["RMSE_log", "alpha", "tau_observaciones"]).iloc[0]
        raw = scores[(scores.modelo == kind) & np.isinf(scores.tau_observaciones)].sort_values(["RMSE_log", "alpha"]).iloc[0]
        selected[kind] = {"alpha": float(best.alpha), "decay": float(best.tau_observaciones),
                          "alpha_sin_amortiguacion": float(raw.alpha)}
    return selected, cv


def select_qnn_decay(train: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Selecciona tau de la QNN con los mismos tres bloques temporales expansivos."""
    n = len(train)
    if n - CV_FOLDS * CV_HORIZON <= WINDOW + 50:
        raise ValueError("Datos insuficientes para tres bloques de validación QNN.")
    rows = []
    for fold in range(CV_FOLDS):
        end = n - (CV_FOLDS - fold) * CV_HORIZON
        fit_close = train["close"].iloc[:end].to_numpy()
        model = VariationalQNNForecaster(
            epochs=QNN_EPOCHS, batch_size=QNN_BATCH_SIZE,
            learning_rate=QNN_LEARNING_RATE, seed=QNN_SEED + fold,
        ).fit(fit_close, verbose=False)
        actual = train["close"].iloc[end:end + CV_HORIZON].to_numpy()
        for decay in DECAYS:
            model.decay = decay
            predicted = model.forecast(CV_HORIZON)
            score = float(np.sqrt(np.mean((np.log(predicted) - np.log(actual)) ** 2)))
            rows.append(dict(
                modelo="qnn", alpha=np.nan, tau_observaciones=decay,
                bloque=fold + 1,
                fin_ajuste=str(train["timestamp"].iloc[end - 1].date()),
                inicio_validacion=str(train["timestamp"].iloc[end].date()),
                fin_validacion=str(train["timestamp"].iloc[end + CV_HORIZON - 1].date()),
                n_ajuste=end, n_validacion=CV_HORIZON, RMSE_log=score,
                epochs=QNN_EPOCHS, batch_size=QNN_BATCH_SIZE,
                learning_rate=QNN_LEARNING_RATE,
            ))
        print(f"Validación QNN, bloque {fold + 1}: cinco opciones de amortiguación evaluadas.", flush=True)
    cv = pd.DataFrame(rows)
    scores = cv.groupby("tau_observaciones", as_index=False)["RMSE_log"].mean()
    best = scores.sort_values(["RMSE_log", "tau_observaciones"]).iloc[0]
    selected = {
        "decay": float(best.tau_observaciones),
        "epochs": QNN_EPOCHS,
        "batch_size": QNN_BATCH_SIZE,
        "learning_rate": QNN_LEARNING_RATE,
        "seed": QNN_SEED,
    }
    return selected, cv


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    e = predicted - actual
    denom = float(np.sum((actual - actual.mean()) ** 2))
    return {"MAE_USD_onza": float(np.mean(np.abs(e))),
            "RMSE_USD_onza": float(np.sqrt(np.mean(e ** 2))),
            "MAPE_pct": float(100 * np.mean(np.abs(e) / actual)),
            "R2": float(1 - np.sum(e ** 2) / denom) if denom else None}


def aggregate_annual(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, g in daily.groupby(daily["timestamp"].dt.year):
        start, end = g["timestamp"].iloc[0], g["timestamp"].iloc[-1]
        row = {"anio": int(year), "desde": str(start.date()), "hasta": str(end.date()),
               "observaciones": len(g), "periodo_parcial": start.month != 1 or end.month != 12,
               "real_promedio": float(g.real.mean()), "real_ultimo": float(g.real.iloc[-1])}
        for kind in MODEL_LABELS:
            row[f"{kind}_promedio"] = float(g[kind].mean())
            row[f"{kind}_ultimo"] = float(g[kind].iloc[-1])
            row[f"{kind}_error_promedio_pct"] = float(100 * (g[kind].mean() / g.real.mean() - 1))
            row.update({f"{kind}_{key}": value for key, value in metrics(g.real.to_numpy(), g[kind].to_numpy()).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def make_plot(df: pd.DataFrame, daily: pd.DataFrame, scores: pd.DataFrame, n_train: int, path: Path) -> None:
    colors = {"qnn": "#C0448F", "cuantico": "#7752C5", "rbf": "#16877B", "deriva": "#C78323", "persistencia": "#7B8694"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#344054", "text.color": "#17212F"})
    fig, (ax, bar) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [3.3, 1.4]})
    fig.suptitle("Oro: predicciones desde agosto de 2005 frente a valores reales", x=.065, y=.965,
                 ha="left", fontsize=17, fontweight="bold")
    fig.text(.065, .908, f"Entrenamiento: primeras {n_train:,} observaciones (≈20 %) · Evaluación: {len(daily):,} observaciones posteriores".replace(",", "."),
             fontsize=10.5, color="#526171")
    ax.axvspan(df.timestamp.iloc[0], df.timestamp.iloc[n_train - 1], color="#E9EDF3", zorder=0)
    ax.plot(df.timestamp, df.close, color="#17212F", lw=1.2, label="Real", zorder=5)
    for kind in MODEL_LABELS:
        ax.plot(daily.timestamp, daily[kind], color=colors[kind], lw=1.9 if kind == "cuantico" else 1.3,
                ls="--" if kind == "persistencia" else "-", label=MODEL_LABELS[kind])
    ax.axvline(df.timestamp.iloc[n_train - 1], color="#98A2B3", lw=1, ls=":")
    ax.set_ylabel("Precio de cierre (USD por onza)")
    ax.set_xlabel("Fecha")
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y", color="#E7EBF0", lw=.7)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    short = {"qnn": "QNN variacional", "cuantico": "Kernel cuántico", "rbf": "RBF clásico", "deriva": "Deriva histórica", "persistencia": "Último cierre"}
    order = scores.sort_values("MAPE_pct")
    bars = bar.barh([short[k] for k in order.modelo], order.MAPE_pct,
                    color=[colors[k] for k in order.modelo], height=.55)
    bar.invert_yaxis()
    bar.set_title("Error porcentual medio\nen el 80 % de prueba", loc="left", fontsize=11, pad=14)
    bar.set_xlabel("MAPE (%) · Menor es mejor")
    bar.grid(axis="x", color="#E7EBF0", lw=.7)
    bar.set_axisbelow(True)
    bar.set_xlim(0, max(order.MAPE_pct) * 1.3)
    for rect, value in zip(bars, order.MAPE_pct):
        bar.text(rect.get_width() + max(order.MAPE_pct) * .025,
                 rect.get_y() + rect.get_height() / 2, f"{value:.1f}%", va="center", fontsize=10)
    fig.subplots_adjust(left=.065, right=.965, top=.82, bottom=.22, wspace=.42)
    fig.text(.065, .095, "Origen único: los precios reales posteriores al corte solo se usan para evaluar. QNN y kernel de 4 cúbits simulados en CPU.",
             fontsize=9, color="#526171")
    fig.text(.065, .059, "Fuente: final_gold_data.csv · 2025 termina el 14 de abril. Las cifras corresponden al archivo; no se verificó su proveedor original.",
             fontsize=9, color="#526171")
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def run(csv_path: Path, output: Path, sep: str = ";") -> dict:
    output.mkdir(parents=True, exist_ok=True)
    df = load_data(csv_path, sep)
    n_train = int(np.floor(len(df) * TRAIN_FRACTION))
    train = df.iloc[:n_train].copy()
    horizon = len(df) - n_train
    if horizon < 1:
        raise ValueError("No hay observaciones reservadas para evaluación.")
    print(f"Entrenamiento: {n_train}/{len(df)} filas ({100*n_train/len(df):.4f} %), "
          f"hasta {train.timestamp.iloc[-1].date()}; prueba: {horizon} filas.", flush=True)
    # No se consulta la columna close del 80 % de prueba durante el ajuste.
    with threadpool_limits(limits=1):
        chosen, cv_kernel = select_alpha(train)
        qnn_config, cv_qnn = select_qnn_decay(train)
        cv = pd.concat([cv_kernel, cv_qnn], ignore_index=True, sort=False)
        forecasts, models, raw_forecasts = {}, {}, {}
        close_train = train.close.to_numpy()

        # QNN variacional: los ángulos del circuito se entrenan con Adam y
        # gradientes parameter-shift; la lectura lineal también es entrenable.
        qnn_model = VariationalQNNForecaster(
            decay=qnn_config["decay"], epochs=qnn_config["epochs"],
            batch_size=qnn_config["batch_size"],
            learning_rate=qnn_config["learning_rate"], seed=qnn_config["seed"],
        ).fit(close_train, verbose=True)
        forecasts["qnn"] = qnn_model.forecast(horizon)
        models["qnn"] = qnn_model
        print(f"Pronóstico completo QNN variacional, tau={qnn_config['decay']}", flush=True)

        # Se conservan los dos modelos kernel del experimento original.
        for kind in ("cuantico", "rbf"):
            config = chosen[kind]
            model = KernelForecaster(kind, config["alpha"], config["decay"]).fit(close_train)
            forecasts[kind] = model.forecast(horizon)
            models[kind] = model
            raw_model = KernelForecaster(kind, config["alpha_sin_amortiguacion"]).fit(close_train)
            raw_forecasts[kind] = raw_model.forecast(horizon)
            print(f"Pronóstico completo {kind}, alpha={config['alpha']}, tau={config['decay']}", flush=True)
        steps = np.arange(1, horizon + 1)
        mean_return = float(np.diff(np.log(close_train)).mean())
        forecasts["deriva"] = close_train[-1] * np.exp(mean_return * steps)
        forecasts["persistencia"] = np.full(horizon, close_train[-1])
    # Primera utilización de los valores reales reservados: medir los errores.
    daily = pd.DataFrame({"timestamp": df.timestamp.iloc[n_train:].to_numpy(),
                          "real": df.close.iloc[n_train:].to_numpy(), **forecasts})
    daily["cuantico_error_USD_onza"] = daily.cuantico - daily.real
    daily["cuantico_error_abs_USD_onza"] = np.abs(daily.cuantico - daily.real)
    daily["cuantico_error_abs_pct"] = 100 * daily.cuantico_error_abs_USD_onza / daily.real
    scores = pd.DataFrame([{"modelo": kind, **metrics(daily.real.to_numpy(), daily[kind].to_numpy())}
                           for kind in MODEL_LABELS])
    raw_daily = pd.DataFrame({"timestamp": daily.timestamp, "real": daily.real, **raw_forecasts})
    raw_scores = pd.DataFrame([{"modelo": kind + "_sin_amortiguacion", **metrics(daily.real.to_numpy(), raw_forecasts[kind])}
                               for kind in ("cuantico", "rbf")])
    annual = aggregate_annual(daily)
    protocol = {
        "archivo_entrada": csv_path.name, "sha256_entrada": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "objetivo": "close", "unidad": "USD por onza según currency y unit del archivo",
        "filas_totales": len(df), "filas_entrenamiento": n_train, "filas_prueba": horizon,
        "porcentaje_solicitado": 20, "porcentaje_efectivo": 100 * n_train / len(df),
        "regla_corte": "floor(N*0.20), por orden temporal de observaciones originales",
        "inicio_entrenamiento": str(train.timestamp.iloc[0].date()),
        "fin_entrenamiento": str(train.timestamp.iloc[-1].date()),
        "inicio_prueba": str(daily.timestamp.iloc[0].date()), "fin_prueba": str(daily.timestamp.iloc[-1].date()),
        "muestras_supervisadas_finales": n_train - WINDOW - 1,
        "observaciones_iniciales_para_rezagos": WINDOW + 1,
        "cierre_origen": float(close_train[-1]), "caracteristicas": list(FEATURE_NAMES),
        "ventana_retornos": WINDOW, "cubits": N_QUBITS, "capas": LAYERS,
        "simulacion": "vector de estado exacto NumPy en CPU, sin ruido, sin muestreo",
        "parametros_entrenados": "QNN: ángulos RY/RZ variacionales optimizados con Adam y parameter-shift, más lectura lineal; kernel cuántico: pesos Kernel Ridge; codificación fija",
        "qnn_arquitectura": "4 cúbits; embedding RY de 4 características; 2 capas variacionales RZ-CZ-RY; 16 ángulos entrenables; mediciones Z; lectura lineal clásica",
        "qnn_parametros_entrenables_circuito": int(LAYERS * N_QUBITS * 2),
        "qnn_parametros_entrenables_lectura_clasica": int(N_QUBITS + 1),
        "qnn_mse_referencia_entrenamiento": float(qnn_model.baseline_train_mse),
        "qnn_mse_final_entrenamiento": float(qnn_model.final_train_mse),
        "qnn_mejora_entrenamiento_pct": float(qnn_model.training_gain_pct),
        "qnn_entrenamiento": {"optimizador": "Adam", "gradiente": "parameter-shift", "epocas": QNN_EPOCHS,
                              "batch_size": QNN_BATCH_SIZE, "learning_rate": QNN_LEARNING_RATE,
                              "ansatz": "RZ-CZ-RY para evitar RZ finales no observables"},
        "kernel_cuantico": "|<phi(x)|phi(z)>|^2", "kernel_rbf_gamma": 1 / N_QUBITS,
        "alphas_candidatos": list(ALPHAS), "taus_candidatos": [21, 63, 126, 252, "infinito"],
        "configuracion_elegida_kernel": {kind: {key: (value if np.isfinite(value) else "infinito")
                                                 for key, value in config.items()} for kind, config in chosen.items()},
        "configuracion_elegida_qnn": {key: (value if not isinstance(value, float) or np.isfinite(value) else "infinito")
                                      for key, value in qnn_config.items()},
        "validacion": "3 bloques expansivos de 126 observaciones, dentro del primer 20 %; RMSE del logaritmo del precio. QNN: tau; kernels: alpha y tau",
        "protocolo_pronostico": "recursivo desde origen único; escalas, modelo y configuración congelados antes del 80 % de prueba",
        "amortiguacion": "r_pred(h)=media_retornos_train+exp(-h/tau)*(r_kernel-media_retornos_train), h=0,1,...; tau seleccionado dentro del primer 20 %",
        "registro_desarrollo": "Se observó inestabilidad en el experimento inicial sin amortiguación. Después se añadió amortiguación para ambos kernels y se eligieron alpha y tau solo con CV del entrenamiento. El 80 % ya había sido inspeccionado: esta es una evaluación retrospectiva exploratoria, no una prueba ciega independiente. Se conservan ambos resultados.",
        "retorno_log_medio_entrenamiento": mean_return,
        "comparacion_anual": "promedios y último cierre sobre las mismas fechas de prueba; 2005 y 2025 son parciales",
        "precision_real": "valores observados en el CSV proporcionado, no verificados contra su proveedor",
        "columnas_no_usadas": [c for c in df if c not in ("timestamp", "close")],
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
    }
    daily.to_csv(output / "predicciones_diarias.csv", index=False)
    annual.to_csv(output / "comparacion_anual.csv", index=False)
    scores.to_csv(output / "metricas.csv", index=False)
    cv.to_csv(output / "validacion_temporal.csv", index=False)
    pd.DataFrame({"epoca": np.arange(1, len(qnn_model.loss_history) + 1),
                  "MSE_entrenamiento_normalizado": qnn_model.loss_history}).to_csv(
                      output / "historial_entrenamiento_qnn.csv", index=False)
    raw_daily.to_csv(output / "diagnostico_sin_amortiguacion.csv", index=False)
    raw_scores.to_csv(output / "metricas_sin_amortiguacion.csv", index=False)
    (output / "protocolo.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    for kind, model in models.items():
        model.save(output / f"modelo_{kind}.npz")
    make_plot(df, daily, scores, n_train, output / "comparacion_oro.png")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(np.arange(1, len(qnn_model.loss_history) + 1), qnn_model.loss_history)
    ax.set_title("Entrenamiento de la QNN variacional")
    ax.set_xlabel("Época")
    ax.set_ylabel("MSE de entrenamiento (objetivo normalizado)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "entrenamiento_qnn.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("\nMétricas sobre todos los días del 80 % de prueba:")
    print(scores.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nComparación anual: promedio de los cierres sobre las mismas fechas de prueba:")
    print(annual[["anio", "periodo_parcial", "real_promedio", "qnn_promedio",
                  "cuantico_promedio", "rbf_promedio", "qnn_error_promedio_pct",
                  "cuantico_error_promedio_pct"]].to_string(
                      index=False, float_format=lambda value: f"{value:.2f}"))
    return {"datos": df, "diario": daily, "anual": annual, "metricas": scores,
            "validacion": cv, "protocolo": protocol, "configuracion_qnn": qnn_config, "modelos": models,
            "diario_sin_amortiguacion": raw_daily, "metricas_sin_amortiguacion": raw_scores}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=Path("final_gold_data.csv"))
    parser.add_argument("--salida", type=Path, default=Path("resultados"))
    parser.add_argument("--sep", default=";")
    args, _unknown = parser.parse_known_args()
    run(args.csv, args.salida, args.sep)


if __name__ == "__main__":
    main()
