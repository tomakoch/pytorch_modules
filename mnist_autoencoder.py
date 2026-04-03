from __future__ import annotations

import json
import math
import importlib.util
from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from custom_training_utils import (
    Adam,
    EarlyStopping,
    LinearWarmup,
    ReduceLROnPlateau,
    Trainer,
    mae_metric,
    rmse_metric,
    get_model_state
)


SEED = 42
np.random.seed(SEED)

BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
VAL_SIZE = 0.1

LATENT_DIM = 64
HIDDEN_DIM = 256
DROPOUT_P = 0.05
BN_ALPHA = 0.90

WARMUP_EPOCHS = 3
EARLY_STOPPING_PATIENCE = 2
EARLY_STOPPING_MIN_DELTA = 1e-4
PLATEAU_FACTOR = 0.5
PLATEAU_PATIENCE = 2
MIN_LR = 1e-5

MAX_TRAIN_SAMPLES = 10800
MAX_VAL_SAMPLES = 1200
MAX_TEST_SAMPLES = 2000


REQUIRED_LAYER_NAMES = [
    "Module",
    "Sequential",
    "Linear",
    "BatchNormalization",
    "Dropout",
    "Conv2d",
    "MaxPool2d",
    "Flatten",
    "ReLU",
    "Criterion",
    "MSECriterion",
]


def find_existing_file(candidates: list[str]) -> Path:
    script_dir = Path(__file__).resolve().parent
    search_roots = [Path.cwd(), script_dir, script_dir / "mnist", Path.cwd() / "mnist"]

    for root in search_roots:
        for name in candidates:
            path = root / name
            if path.exists():
                return path.resolve()

    raise FileNotFoundError(
        "Не найден файл. Искомые варианты: " + ", ".join(candidates)
    )


def read_csv_with_auto_header(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        first_line = f.readline().strip()
    has_header = any(ch.isalpha() for ch in first_line)
    return pd.read_csv(path, header=0 if has_header else None)


def load_mnist_csv(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    df = read_csv_with_auto_header(path)
    arr = df.to_numpy()

    if arr.ndim != 2:
        raise ValueError(f"CSV {path} должен быть двумерной таблицей, получено: {arr.shape}")

    if arr.shape[1] == 785:
        labels = arr[:, 0].astype(np.int64)
        pixels = arr[:, 1:]
    elif arr.shape[1] == 784:
        labels = None
        pixels = arr
    else:
        first_col = arr[:, 0]
        maybe_labels = np.all(np.isfinite(first_col.astype(np.float64))) and np.all(
            np.isin(first_col.astype(np.int64), np.arange(10))
        )
        if maybe_labels and arr.shape[1] > 784:
            labels = arr[:, 0].astype(np.int64)
            pixels = arr[:, 1:785]
        else:
            raise ValueError(
                f"Неожиданное число столбцов в {path}: {arr.shape[1]}. Ожидалось 784 или 785."
            )

    pixels = pixels.astype(np.float32)
    if pixels.max() > 1.0:
        pixels /= 255.0

    return pixels, labels


def train_val_split(
    X: np.ndarray,
    y: np.ndarray,
    val_size: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(X.shape[0])
    val_count = int(round(X.shape[0] * val_size))
    val_idx = indices[:val_count]
    train_idx = indices[val_count:]
    return X[train_idx], X[val_idx], y[train_idx], y[val_idx]


def limit_samples(X: np.ndarray, y: np.ndarray, max_samples: int | None) -> tuple[np.ndarray, np.ndarray]:
    if max_samples is None or X.shape[0] <= max_samples:
        return X, y
    return X[:max_samples], y[:max_samples]


def try_load_layers_from_py(py_path: Path):
    spec = importlib.util.spec_from_file_location("homework_modules_dynamic", py_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Не удалось создать spec для {py_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    missing = [name for name in REQUIRED_LAYER_NAMES if not hasattr(module, name)]
    if missing:
        raise ImportError(f"В {py_path} не найдены классы: {missing}")
    return {name: getattr(module, name) for name in REQUIRED_LAYER_NAMES}


def try_load_layers_from_notebook(nb_path: Path):
    namespace = {"np": np, "math": math}
    with open(nb_path, "r", encoding="utf-8") as f:
        notebook = json.load(f)

    snippets = []
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if any(f"class {name}" in src for name in REQUIRED_LAYER_NAMES):
            snippets.append(src)

    code = "\n\n".join(snippets)
    exec(code, namespace, namespace)

    missing = [name for name in REQUIRED_LAYER_NAMES if name not in namespace]
    if missing:
        raise ImportError(f"В {nb_path} не найдены классы: {missing}")
    return {name: namespace[name] for name in REQUIRED_LAYER_NAMES}


def load_custom_layers():
    py_candidates = ["homework_modules.py", "modules.py", "nn_modules.py"]
    nb_candidates = ["homework_modules.ipynb"]

    for name in py_candidates:
        try:
            path = find_existing_file([name])
            return try_load_layers_from_py(path)
        except Exception:
            pass

    for name in nb_candidates:
        try:
            path = find_existing_file([name])
            return try_load_layers_from_notebook(path)
        except Exception:
            pass

    raise FileNotFoundError(
        "Не удалось загрузить пользовательские слои. Нужен homework_modules.py или homework_modules.ipynb рядом со скриптом."
    )


L = load_custom_layers()
Module = L["Module"]
Sequential = L["Sequential"]
Linear = L["Linear"]
BatchNormalization = L["BatchNormalization"]
Dropout = L["Dropout"]
Conv2d = L["Conv2d"]
MaxPool2d = L["MaxPool2d"]
Flatten = L["Flatten"]
ReLU = L["ReLU"]
MSECriterion = L["MSECriterion"]


class ConvDenseAutoencoder(Module):
    def __init__(self, latent_dim: int = 32, hidden_dim: int = 128, dropout_p: float = 0.2):
        super(ConvDenseAutoencoder, self).__init__()

        self.encoder = Sequential()
        self.encoder.add(Conv2d(1, 8, kernel_size=3, stride=1, padding=1))
        self.encoder.add(ReLU())
        self.encoder.add(MaxPool2d(kernel_size=2, stride=2, padding=0))

        self.encoder.add(Conv2d(8, 16, kernel_size=3, stride=1, padding=1))
        self.encoder.add(ReLU())
        self.encoder.add(MaxPool2d(kernel_size=2, stride=2, padding=0))

        self.encoder.add(Flatten(start_dim=1))
        self.encoder.add(Linear(16 * 7 * 7, hidden_dim))
        self.encoder.add(BatchNormalization(alpha=BN_ALPHA))
        self.encoder.add(ReLU())
        self.encoder.add(Dropout(dropout_p))
        self.encoder.add(Linear(hidden_dim, latent_dim))
        self.encoder.add(BatchNormalization(alpha=BN_ALPHA))
        self.encoder.add(ReLU())

        self.decoder = Sequential()
        self.decoder.add(Linear(latent_dim, hidden_dim))
        self.decoder.add(BatchNormalization(alpha=BN_ALPHA))
        self.decoder.add(ReLU())
        self.decoder.add(Dropout(dropout_p))
        self.decoder.add(Linear(hidden_dim, 28 * 28))

    def updateOutput(self, input):
        latent = self.encoder.forward(input)
        self._latent = latent
        self.output = self.decoder.forward(latent)
        return self.output

    def backward(self, input, gradOutput):
        grad_latent = self.decoder.backward(self._latent, gradOutput)
        self.gradInput = self.encoder.backward(input, grad_latent)
        return self.gradInput

    def zeroGradParameters(self):
        self.encoder.zeroGradParameters()
        self.decoder.zeroGradParameters()

    def getParameters(self):
        return [self.encoder.getParameters(), self.decoder.getParameters()]

    def getGradParameters(self):
        return [self.encoder.getGradParameters(), self.decoder.getGradParameters()]

    def train(self):
        self.training = True
        self.encoder.train()
        self.decoder.train()

    def evaluate(self):
        self.training = False
        self.encoder.evaluate()
        self.decoder.evaluate()

    def __repr__(self):
        return "ConvDenseAutoencoder(\nEncoder:\n{}\nDecoder:\n{}\n)".format(self.encoder, self.decoder)


def prepare_autoencoder_data(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X_img = pixels.reshape(-1, 1, 28, 28).astype(np.float32)
    y_flat = pixels.astype(np.float32)
    return X_img, y_flat


def plot_history(history: dict):
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(14, 4))

    plt.subplot(1, 3, 1)
    plt.plot(epochs, history["train_loss"], label="train_loss")
    if len(history["val_loss"]) > 0 and history["val_loss"][0] is not None:
        plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("MSE loss")
    plt.legend()

    plt.subplot(1, 3, 2)
    train_mae = history.get("train_mae", [])
    val_mae = history.get("val_mae", [])
    if len(train_mae) > 0 and train_mae[0] is not None:
        plt.plot(epochs, train_mae, label="train_mae")
    if len(val_mae) > 0 and val_mae[0] is not None:
        plt.plot(epochs, val_mae, label="val_mae")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.title("MAE")
    plt.legend()

    plt.subplot(1, 3, 3)
    plt.plot(epochs, history["lr"], label="lr")
    plt.xlabel("Epoch")
    plt.ylabel("Learning rate")
    plt.title("LR schedule")
    plt.legend()

    plt.tight_layout()
    plt.show()


def show_reconstructions(
    y_test_flat: np.ndarray,
    y_pred_flat: np.ndarray,
    n_samples: int = 10,
):
    n_samples = min(n_samples, y_test_flat.shape[0])
    fig, axes = plt.subplots(2, n_samples, figsize=(1.8 * n_samples, 4))

    for i in range(n_samples):
        original = y_test_flat[i].reshape(28, 28)
        reconstruction = np.clip(y_pred_flat[i].reshape(28, 28), 0.0, 1.0)

        axes[0, i].imshow(original, cmap="gray")
        axes[0, i].axis("off")
        axes[0, i].set_title("Original")

        axes[1, i].imshow(reconstruction, cmap="gray")
        axes[1, i].axis("off")
        axes[1, i].set_title("Recon")

    plt.tight_layout()
    plt.show()



def main():

    train_csv = find_existing_file(["mnist_train.csv", "train.csv"])
    test_csv = find_existing_file(["mnist_test.csv", "test.csv"])

    train_pixels, _ = load_mnist_csv(train_csv)
    test_pixels, _ = load_mnist_csv(test_csv)

    X_train_img, y_train_flat = prepare_autoencoder_data(train_pixels)
    X_test_img, y_test_flat = prepare_autoencoder_data(test_pixels)

    X_train_img, X_val_img, y_train_flat, y_val_flat = train_val_split(
        X_train_img, y_train_flat, val_size=VAL_SIZE, seed=SEED
    )

    X_train_img, y_train_flat = limit_samples(X_train_img, y_train_flat, MAX_TRAIN_SAMPLES)
    X_val_img, y_val_flat = limit_samples(X_val_img, y_val_flat, MAX_VAL_SAMPLES)
    X_test_img, y_test_flat = limit_samples(X_test_img, y_test_flat, MAX_TEST_SAMPLES)

    print("Shapes:")
    print("  X_train:", X_train_img.shape, "y_train:", y_train_flat.shape)
    print("  X_val:  ", X_val_img.shape, "y_val:  ", y_val_flat.shape)
    print("  X_test: ", X_test_img.shape, "y_test: ", y_test_flat.shape)

    model = ConvDenseAutoencoder(
        latent_dim=LATENT_DIM,
        hidden_dim=HIDDEN_DIM,
        dropout_p=DROPOUT_P,
    )
    print(model)

    criterion = MSECriterion()
    optimizer = Adam(model, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    warmup = LinearWarmup(optimizer, warmup_epochs=WARMUP_EPOCHS, start_lr=1e-4, target_lr=LEARNING_RATE)
    scheduler = ReduceLROnPlateau(
        optimizer,
        factor=PLATEAU_FACTOR,
        patience=PLATEAU_PATIENCE,
        min_lr=MIN_LR,
        min_delta=1e-5,
    )
    early_stopping = EarlyStopping(
        patience=EARLY_STOPPING_PATIENCE,
        min_delta=EARLY_STOPPING_MIN_DELTA,
        mode="min",
    )

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        metric_fn=mae_metric,
        metric_name="mae",
        scheduler=scheduler,
        warmup=warmup,
        early_stopping=early_stopping,
        monitor="val_loss",
        monitor_mode="min",
        restore_best_weights=True,
    )

    history = trainer.fit(
        X_train_img,
        y_train_flat,
        X_val=X_val_img,
        y_val=y_val_flat,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        verbose=1,
        seed=SEED,
    )

    with open("best_mnist_autoencoder_with_utils.pkl", "wb") as f:
        pickle.dump(get_model_state(model), f)

    test_report = trainer.evaluate(X_test_img, y_test_flat, batch_size=BATCH_SIZE)
    y_pred_flat = trainer.predict(X_test_img, batch_size=BATCH_SIZE)
    test_rmse = rmse_metric(y_test_flat, y_pred_flat)

    metrics = {
        "best_epoch": trainer.best_epoch + 1 if trainer.best_epoch is not None else None,
        "best_val_loss": trainer.best_value,
        "test_loss": test_report["loss"],
        "test_mae": test_report["mae"],
        "test_rmse": test_rmse,
        "final_lr": optimizer.lr,
        "train_samples": int(X_train_img.shape[0]),
        "val_samples": int(X_val_img.shape[0]),
        "test_samples": int(X_test_img.shape[0]),
    }

    print("\nFinal metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    plot_history(history)
    show_reconstructions(y_test_flat, y_pred_flat, n_samples=10)


if __name__ == "__main__":
    main()
