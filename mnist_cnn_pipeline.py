from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from custom_training_utils import (
    Adam,
    EarlyStopping,
    LinearWarmup,
    ReduceLROnPlateau,
    Trainer,
    accuracy_metric,
    get_model_state,
)


SEED = 42
BATCH_SIZE = 64
TRAIN_LIMIT = 12000
TEST_LIMIT = 2000
EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
VAL_SIZE = 0.1

# np.random.seed(SEED)


def find_file(filename: str) -> Path:
    base_candidates = [
        Path.cwd(),
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parent / "mnist",
        Path.cwd() / "mnist",
    ]
    for base in base_candidates:
        candidate = base / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find {filename}. Checked: {base_candidates}")


def load_homework_classes(notebook_path: Path) -> Dict[str, object]:
    wanted_markers = [
        "import numpy as np",
        "class Module",
        "class Sequential",
        "class Linear",
        "class LogSoftMax",
        "class Dropout",
        "class Conv2d",
        "class MaxPool2d",
        "class Flatten",
        "class ReLU",
        "class Criterion",
        "class ClassNLLCriterion",
    ]

    with open(notebook_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    env: Dict[str, object] = {"np": np, "pd": pd, "math": math}
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if any(marker in src for marker in wanted_markers):
            exec(src, env)

    required = [
        "Module",
        "Sequential",
        "Linear",
        "LogSoftMax",
        "Dropout",
        'Conv2d',
        "MaxPool2d",
        "Flatten",
        "ReLU",
        "Criterion",
        "ClassNLLCriterion",
    ]
    missing = [name for name in required if name not in env]
    if missing:
        raise RuntimeError(f"Could not load required classes from notebook: {missing}")

    return env

def stratified_subset(X: np.ndarray, y: np.ndarray, max_samples: int | None, seed: int):
    if max_samples is None or max_samples >= len(X):
        return X, y

    rng = np.random.default_rng(seed)
    unique_classes = np.unique(y)
    n_classes = len(unique_classes)

    base = max_samples // n_classes
    remainder = max_samples % n_classes

    selected_indices = []

    for i, cls in enumerate(unique_classes):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)

        take = base + (1 if i < remainder else 0)
        take = min(take, len(cls_idx))

        selected_indices.extend(cls_idx[:take].tolist())

    selected_indices = np.array(selected_indices)
    rng.shuffle(selected_indices)

    return X[selected_indices], y[selected_indices]

def stable_train_val_split(X: np.ndarray, y: np.ndarray, val_size: float, seed: int):
    rng = np.random.default_rng(seed)
    train_indices: List[int] = []
    val_indices: List[int] = []
    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        n_val = max(1, int(round(len(cls_idx) * val_size)))
        val_indices.extend(cls_idx[:n_val].tolist())
        train_indices.extend(cls_idx[n_val:].tolist())
    train_indices = np.array(train_indices)
    val_indices = np.array(val_indices)
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return X[train_indices], X[val_indices], y[train_indices], y[val_indices]


def load_mnist_csv(train_path: Path, test_path: Path):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    y_train = train_df.iloc[:, 0].to_numpy(dtype=np.int64)
    X_train = train_df.iloc[:, 1:].to_numpy(dtype=np.float32)
    y_test = test_df.iloc[:, 0].to_numpy(dtype=np.int64)
    X_test = test_df.iloc[:, 1:].to_numpy(dtype=np.float32)

    if X_train.shape[1] != 784 or X_test.shape[1] != 784:
        raise ValueError("Expected 784 pixel columns after dropping the first label column.")

    X_train = (X_train / 255.0).reshape(-1, 1, 28, 28).astype(np.float32)
    X_test = (X_test / 255.0).reshape(-1, 1, 28, 28).astype(np.float32)
    return X_train, y_train, X_test, y_test


def to_one_hot(y: np.ndarray, num_classes: int = 10) -> np.ndarray:
    y = y.reshape(-1).astype(np.int64)
    out = np.zeros((y.shape[0], num_classes), dtype=np.float32)
    out[np.arange(y.shape[0]), y] = 1.0
    return out


def plot_random_samples(X, y, n=16):
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), size=n, replace=False)
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(X[i, 0], cmap="gray")
        ax.set_title(f"label={y[i]}")
        ax.axis("off")
    fig.suptitle("Random MNIST train samples")
    plt.tight_layout()
    plt.show()  
    plt.close(fig)


def plot_class_distribution(y_train, y_test):
    train_counts = np.bincount(y_train, minlength=10)
    test_counts = np.bincount(y_test, minlength=10)
    x = np.arange(10)
    width = 0.35
    fig = plt.figure(figsize=(10, 5))
    plt.bar(x - width / 2, train_counts, width=width, label="train")
    plt.bar(x + width / 2, test_counts, width=width, label="test")
    plt.xticks(x)
    plt.xlabel("Digit")
    plt.ylabel("Count")
    plt.title("Class distribution")
    plt.legend()
    plt.tight_layout()
    plt.show()
    plt.close(fig)


def plot_average_digits(X, y):
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for digit in range(10):
        avg_img = X[y == digit].mean(axis=0)[0]
        ax = axes.ravel()[digit]
        ax.imshow(avg_img, cmap="gray")
        ax.set_title(f"avg {digit}")
        ax.axis("off")
    fig.suptitle("Average image for each class")
    plt.tight_layout()
    plt.show()
    plt.close(fig)


def plot_training_curves(history):
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["train_loss"], label="train_loss")
    axes[0].plot(epochs, history["val_loss"], label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, history["train_accuracy"], label="train_accuracy")
    axes[1].plot(epochs, history["val_accuracy"], label="val_accuracy")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    plt.tight_layout()
    plt.show()
    plt.close(fig)


def confusion_matrix_np(y_true, y_pred, num_classes=10):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def plot_confusion_matrix(cm):
    fig = plt.figure(figsize=(7, 6))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
    plt.tight_layout()
    plt.show()
    plt.close(fig)


def plot_misclassified_examples(X, y_true, y_pred, n=16):
    wrong = np.where(y_true != y_pred)[0]
    if len(wrong) == 0:
        return
    rng = np.random.default_rng(SEED)
    shown = wrong[rng.choice(len(wrong), size=min(n, len(wrong)), replace=False)]
    rows = int(math.ceil(len(shown) / 4))
    fig, axes = plt.subplots(rows, 4, figsize=(10, 2.5 * rows))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for ax, idx in zip(axes, shown):
        ax.imshow(X[idx, 0], cmap="gray")
        ax.set_title(f"true={y_true[idx]}, pred={y_pred[idx]}")
        ax.axis("off")
    plt.tight_layout()
    plt.show()
    plt.close(fig)


def build_cnn(env):
    Sequential = env["Sequential"]
    Conv2d = env["Conv2d"]
    ReLU = env["ReLU"]
    MaxPool2d = env["MaxPool2d"]
    Flatten = env["Flatten"]
    Linear = env["Linear"]
    Dropout = env["Dropout"]
    LogSoftMax = env["LogSoftMax"]

    model = Sequential()
    model.add(Conv2d(1, 8, kernel_size=3, stride=1, padding="same", bias=True, padding_mode="zeros"))
    model.add(ReLU())
    model.add(MaxPool2d(kernel_size=2, stride=2, padding=0))
    model.add(Conv2d(8, 16, kernel_size=3, stride=1, padding="same", bias=True, padding_mode="zeros"))
    model.add(ReLU())
    model.add(MaxPool2d(kernel_size=2, stride=2, padding=0))
    model.add(Flatten(start_dim=1))
    model.add(Linear(16 * 7 * 7, 128))
    model.add(ReLU())
    model.add(Dropout(0.2))
    model.add(Linear(128, 10))
    model.add(LogSoftMax())
    return model


def main():

    train_csv = find_file("mnist_train.csv")
    test_csv = find_file("mnist_test.csv")
    notebook_path = find_file("homework_modules.ipynb")

    env = load_homework_classes(notebook_path)
    ClassNLLCriterion = env["ClassNLLCriterion"]

    X_train_full, y_train_full, X_test, y_test = load_mnist_csv(train_csv, test_csv)

    X_train_full, y_train_full = stratified_subset(
        X_train_full, y_train_full, TRAIN_LIMIT, SEED
    )
    X_test, y_test = stratified_subset(
        X_test, y_test, TEST_LIMIT, SEED
    )

    X_train, X_val, y_train, y_val = stable_train_val_split(
        X_train_full, y_train_full, VAL_SIZE, SEED
    )

    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_val:   {X_val.shape}, y_val:   {y_val.shape}")
    print(f"X_test:  {X_test.shape}, y_test:  {y_test.shape}")

    plot_random_samples(X_train_full, y_train_full)
    plot_class_distribution(y_train_full, y_test)
    plot_average_digits(X_train_full, y_train_full)

    model = build_cnn(env)
    criterion = ClassNLLCriterion()
    optimizer = Adam(model, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    warmup = LinearWarmup(optimizer=optimizer, warmup_epochs=5, start_lr=1e-4, target_lr=LEARNING_RATE)
    scheduler = ReduceLROnPlateau(optimizer=optimizer, factor=0.5, patience=2, min_lr=1e-5, min_delta=1e-4)
    early_stopping = EarlyStopping(patience=4, min_delta=1e-4, mode="min")

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        metric_fn=accuracy_metric,
        metric_name="accuracy",
        scheduler=scheduler,
        warmup=warmup,
        early_stopping=early_stopping,
        monitor="val_loss",
        monitor_mode="min",
        restore_best_weights=True,
        target_transform=to_one_hot,
    )

    history = trainer.fit(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        verbose=1,
        seed=SEED,
    )

    plot_training_curves(history)

    val_metrics = trainer.evaluate(X_val, y_val, batch_size=BATCH_SIZE)
    test_metrics = trainer.evaluate(X_test, y_test, batch_size=BATCH_SIZE)

    print("\nValidation metrics:")
    print(val_metrics)
    print("\nTest metrics:")
    print(test_metrics)

    test_proba = trainer.predict(X_test, batch_size=BATCH_SIZE)
    test_pred = np.argmax(test_proba, axis=1)

    cm = confusion_matrix_np(y_test, test_pred, num_classes=10)
    plot_confusion_matrix(cm)
    plot_misclassified_examples(X_test, y_test, test_pred)    
    with open("best_mnist_cnn_with_utils.pkl", "wb") as f:
        pickle.dump(get_model_state(model), f)

    summary_df = pd.DataFrame([
        {
            "best_epoch_0_based": trainer.best_epoch,
            "best_monitored_value": trainer.best_value,
            "val_loss": val_metrics.get("loss"),
            "val_accuracy": val_metrics.get("accuracy"),
            "test_loss": test_metrics.get("loss"),
            "test_accuracy": test_metrics.get("accuracy"),
        }
    ])

    print("\nTraining summary:")
    display(summary_df)
    


if __name__ == "__main__":
    main()
