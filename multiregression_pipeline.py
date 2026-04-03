import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler

# IMPORTANT:
# Before running this file, first execute the cells from homework_modules.ipynb
# where Sequential, Linear, ReLU, LeakyReLU, ELU, SoftPlus, Gelu,
# BatchNormalization, Dropout, and MSECriterion are defined.
# Then run this file from the same notebook environment.

from custom_training_utils import (
    Adam,
    Trainer,
    LinearWarmup,
    StepLRScheduler,
    EarlyStopping,
    rmse_metric,
    mae_metric,
    r2_metric,
)


# =========================
# 1. Loading your prepared CSV splits
# =========================
DATA_DIR = "regression_dataset"


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed")]
    if unnamed:
        df = df.drop(columns=unnamed)
    return df


def load_split(name: str) -> np.ndarray:
    df = pd.read_csv(f"{DATA_DIR}/{name}.csv")
    df = _clean_df(df)
    return df.values.astype(np.float32)


X_train = load_split("X_train")
X_val = load_split("X_val")
X_test = load_split("X_test")

y_train = load_split("y_train")
y_val = load_split("y_val")
y_test = load_split("y_test")

print("X_train:", X_train.shape)
print("X_val:  ", X_val.shape)
print("X_test: ", X_test.shape)
print("y_train:", y_train.shape)
print("y_val:  ", y_val.shape)
print("y_test: ", y_test.shape)

# =========================
# немного eda
# =========================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Если названий признаков нет, создадим технические
feature_names = [f"x_{i}" for i in range(X_train.shape[1])]
target_names = [f"y_{i}" for i in range(y_train.shape[1])]

X_train_df = pd.DataFrame(X_train, columns=feature_names)
y_train_df = pd.DataFrame(y_train, columns=target_names)

print("\nFeature summary:")
display(X_train_df.describe().T.head(10))

print("\nTarget summary:")
display(y_train_df.describe().T)

print("\nMissing values in X_train:", X_train_df.isna().sum().sum())
print("Missing values in y_train:", y_train_df.isna().sum().sum())

# --

fig, axes = plt.subplots(1, y_train.shape[1], figsize=(5 * y_train.shape[1], 4))

if y_train.shape[1] == 1:
    axes = [axes]

for i, col in enumerate(target_names):
    axes[i].hist(y_train_df[col], bins=30)
    axes[i].set_title(f"Target: {col}")
    axes[i].set_xlabel("Value")
    axes[i].set_ylabel("Count")
    axes[i].grid(True)

plt.tight_layout()
plt.show()

# ----

plt.figure(figsize=(8, 4))
plt.boxplot([y_train_df[col] for col in target_names], labels=target_names)
plt.title("Target distributions (boxplot)")
plt.ylabel("Value")
plt.grid(True)
plt.show()

# -------

fig, axes = plt.subplots(1, y_train.shape[1], figsize=(5 * y_train.shape[1], 4))

if y_train.shape[1] == 1:
    axes = [axes]

for i in range(y_train.shape[1]):
    axes[i].hist(y_train[:, i], bins=25, alpha=0.5, label="train")
    axes[i].hist(y_val[:, i], bins=25, alpha=0.5, label="val")
    axes[i].hist(y_test[:, i], bins=25, alpha=0.5, label="test")
    axes[i].set_title(target_names[i])
    axes[i].legend()
    axes[i].grid(True)

plt.tight_layout()
plt.show()

# -------

target_stats = pd.DataFrame({
    "target": target_names,
    "mean": np.mean(y_train, axis=0),
    "std": np.std(y_train, axis=0),
    "min": np.min(y_train, axis=0),
    "max": np.max(y_train, axis=0),
    "range": np.max(y_train, axis=0) - np.min(y_train, axis=0),
})

display(target_stats)


# =========================
# 2. Scaling
# =========================
# For regression with FCNN, scaling both X and y usually helps.

x_scaler = StandardScaler()
y_scaler = StandardScaler()

X_train_scaled = x_scaler.fit_transform(X_train).astype(np.float32)
X_val_scaled = x_scaler.transform(X_val).astype(np.float32)
X_test_scaled = x_scaler.transform(X_test).astype(np.float32)

y_train_scaled = y_scaler.fit_transform(y_train).astype(np.float32)
y_val_scaled = y_scaler.transform(y_val).astype(np.float32)
y_test_scaled = y_scaler.transform(y_test).astype(np.float32)


# =========================
# 3. Model builder
# =========================
# Output layer must stay linear for regression.


def get_activation(name: str):
    name = name.lower()
    if name == "relu":
        return ReLU()
    if name == "leaky_relu":
        return LeakyReLU(slope=0.03)
    if name == "elu":
        return ELU(alpha=1.0)
    if name == "softplus":
        return SoftPlus()
    if name == "gelu":
        return Gelu()
    raise ValueError(f"Unknown activation: {name}")


MODEL_CONFIGS = {
    "small": {
        "hidden_dims": [64],
        "dropout": 0.05,
        "activation": "elu",
        "use_batchnorm": True,
    },
    "medium": {
        "hidden_dims": [128, 64],
        "dropout": 0.10,
        "activation": "elu",
        "use_batchnorm": True,
    },
    "large": {
        "hidden_dims": [256, 128, 64],
        "dropout": 0.15,
        "activation": "gelu",
        "use_batchnorm": True,
    },
}



def build_regression_model(input_dim: int, output_dim: int, config: dict):
    model = Sequential()

    prev_dim = input_dim
    hidden_dims = config["hidden_dims"]
    dropout_p = config.get("dropout", 0.0)
    activation_name = config.get("activation", "relu")
    use_batchnorm = config.get("use_batchnorm", False)

    for hidden_dim in hidden_dims:
        model.add(Linear(prev_dim, hidden_dim))

        if use_batchnorm:
            model.add(BatchNormalization(alpha=0.9))

        model.add(get_activation(activation_name))

        if dropout_p > 0.0:
            model.add(Dropout(dropout_p))

        prev_dim = hidden_dim

    model.add(Linear(prev_dim, output_dim))
    return model


# =========================
# 4. Plotting helper
# =========================


def plot_history(history, metric_name="rmse", title_prefix=""):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 4))
    plt.plot(epochs, history["train_loss"], label="train_loss")
    plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{title_prefix} Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

    train_metric_key = f"train_{metric_name}"
    val_metric_key = f"val_{metric_name}"
    if train_metric_key in history and val_metric_key in history:
        plt.figure(figsize=(8, 4))
        plt.plot(epochs, history[train_metric_key], label=train_metric_key)
        plt.plot(epochs, history[val_metric_key], label=val_metric_key)
        plt.xlabel("Epoch")
        plt.ylabel(metric_name)
        plt.title(f"{title_prefix} {metric_name.upper()}")
        plt.legend()
        plt.grid(True)
        plt.show()


# =========================
# 5. Training one model
# =========================


def train_one_model(model_name: str, config: dict, epochs: int = 200, batch_size: int = 32):
    input_dim = X_train_scaled.shape[1]
    output_dim = y_train_scaled.shape[1]

    model = build_regression_model(input_dim, output_dim, config)
    criterion = MSECriterion()
    optimizer = Adam(model, lr=1e-3)

    warmup = LinearWarmup(
        optimizer=optimizer,
        warmup_epochs=5,
        start_lr=1e-4,
        target_lr=1e-3,
    )

    scheduler = StepLRScheduler(
        optimizer=optimizer,
        step_size=20,
        gamma=0.5,
        min_lr=1e-5,
    )

    early_stopping = EarlyStopping(
        patience=20,
        min_delta=1e-4,
        mode="min",
    )

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        metric_fn=rmse_metric,
        metric_name="rmse",
        scheduler=scheduler,
        warmup=warmup,
        early_stopping=early_stopping,
        monitor="val_loss",
        monitor_mode="min",
        restore_best_weights=True,
        target_transform=None,
        inverse_target_transform=lambda y: y_scaler.inverse_transform(y),
    )

    history = trainer.fit(
        X_train_scaled,
        y_train_scaled,
        X_val=X_val_scaled,
        y_val=y_val_scaled,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=1,
        seed=42,
    )

    val_metrics = trainer.evaluate(X_val_scaled, y_val_scaled, batch_size=batch_size)
    test_metrics = trainer.evaluate(X_test_scaled, y_test_scaled, batch_size=batch_size)

    y_pred_test = trainer.predict(X_test_scaled, batch_size=batch_size)
    y_pred_val = trainer.predict(X_val_scaled, batch_size=batch_size)

    # extra metrics in original target scale
    test_rmse = rmse_metric(y_test, y_pred_test)
    test_mae = mae_metric(y_test, y_pred_test)
    test_r2 = r2_metric(y_test, y_pred_test)

    val_rmse = rmse_metric(y_val, y_pred_val)
    val_mae = mae_metric(y_val, y_pred_val)
    val_r2 = r2_metric(y_val, y_pred_val)

    print(f"\n[{model_name.upper()}]")
    print("Best epoch:", trainer.best_epoch + 1 if trainer.best_epoch is not None else None)
    print("Scaled val metrics:", val_metrics)
    print("Scaled test metrics:", test_metrics)
    print(f"Original-scale VAL  RMSE: {val_rmse:.6f} | MAE: {val_mae:.6f} | R2: {val_r2:.6f}")
    print(f"Original-scale TEST RMSE: {test_rmse:.6f} | MAE: {test_mae:.6f} | R2: {test_r2:.6f}")

    plot_history(history, metric_name="rmse", title_prefix=model_name)

    return {
        "model_name": model_name,
        "model": model,
        "trainer": trainer,
        "history": history,
        "val_rmse": val_rmse,
        "val_mae": val_mae,
        "val_r2": val_r2,
        "test_rmse": test_rmse,
        "test_mae": test_mae,
        "test_r2": test_r2,
        "y_pred_test": y_pred_test,
    }


# =========================
# 6. Train small / medium / large
# =========================
results = {}

for model_name, config in MODEL_CONFIGS.items():
    print("\n" + "=" * 80)
    print(f"Training model: {model_name}")
    print("Config:", config)
    print("=" * 80)

    results[model_name] = train_one_model(
        model_name=model_name,
        config=config,
        epochs=120,
        batch_size=32,
    )


# =========================
# 7. Compare models
# =========================
summary = []
for name, res in results.items():
    summary.append({
        "model": name,
        "val_rmse": res["val_rmse"],
        "val_mae": res["val_mae"],
        "val_r2": res["val_r2"],
        "test_rmse": res["test_rmse"],
        "test_mae": res["test_mae"],
        "test_r2": res["test_r2"],
    })

summary_df = pd.DataFrame(summary).sort_values("val_rmse")
print("\nModel comparison:")
print(summary_df)

best_model_name = summary_df.iloc[0]["model"]
print(f"\nBest model by val_rmse: {best_model_name}")


# =========================
# 8. Optional: inspect a few predictions
# =========================
best_preds = results[best_model_name]["y_pred_test"]

preview = pd.DataFrame(
    np.hstack([y_test[:5], best_preds[:5]]),
    columns=[
        *[f"true_{i}" for i in range(y_test.shape[1])],
        *[f"pred_{i}" for i in range(y_test.shape[1])],
    ],
)
print("\nPreview of true vs predicted targets:")
print(preview)
