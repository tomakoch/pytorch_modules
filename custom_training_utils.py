import numpy as np


class Adam:
    """
    Adam optimizer for custom numpy-based modules.

    Expected model interface:
        - model.getParameters()
        - model.getGradParameters()
        - model.zeroGradParameters()
    """

    def __init__(
        self,
        model,
        lr=1e-3,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
    ):
        self.model = model
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)

        if not (0.0 <= self.beta1 < 1.0):
            raise ValueError("beta1 must be in [0, 1)")
        if not (0.0 <= self.beta2 < 1.0):
            raise ValueError("beta2 must be in [0, 1)")
        if self.lr <= 0.0:
            raise ValueError("lr must be > 0")
        if self.eps <= 0.0:
            raise ValueError("eps must be > 0")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be >= 0")

        self.t = 0
        self.state = {}

    def zero_grad(self):
        self.model.zeroGradParameters()

    def set_lr(self, new_lr):
        new_lr = float(new_lr)
        if new_lr <= 0.0:
            raise ValueError("new_lr must be > 0")
        self.lr = new_lr

    def _is_param_array(self, x):
        return isinstance(x, np.ndarray)

    def _iter_param_grad_pairs(self, params=None, grads=None):
        if params is None:
            params = self.model.getParameters()
        if grads is None:
            grads = self.model.getGradParameters()

        if self._is_param_array(params):
            if not self._is_param_array(grads):
                raise TypeError("Gradient structure does not match parameter structure.")
            if params.shape != grads.shape:
                raise ValueError(
                    f"Gradient shape {grads.shape} does not match parameter shape {params.shape}."
                )
            yield params, grads
            return

        if isinstance(params, (list, tuple)):
            if not isinstance(grads, (list, tuple)):
                raise TypeError("Gradient structure does not match parameter structure.")
            if len(params) != len(grads):
                raise ValueError(
                    f"Gradient structure length {len(grads)} does not match parameter structure length {len(params)}."
                )
            for p, g in zip(params, grads):
                yield from self._iter_param_grad_pairs(p, g)
            return

        raise TypeError(
            f"Unsupported parameter container type: {type(params)}. Expected numpy array, list, or tuple."
        )

    def _get_state_for_param(self, param):
        pid = id(param)
        if pid not in self.state:
            self.state[pid] = {
                "m": np.zeros_like(param, dtype=np.float64),
                "v": np.zeros_like(param, dtype=np.float64),
            }
        return self.state[pid]

    def step(self):
        self.t += 1

        for param, grad in self._iter_param_grad_pairs():
            if grad is None:
                continue

            state = self._get_state_for_param(param)
            grad64 = grad.astype(np.float64, copy=False)

            if self.weight_decay != 0.0:
                grad64 = grad64 + self.weight_decay * param.astype(np.float64, copy=False)

            state["m"] = self.beta1 * state["m"] + (1.0 - self.beta1) * grad64
            state["v"] = self.beta2 * state["v"] + (1.0 - self.beta2) * (grad64 * grad64)

            m_hat = state["m"] / (1.0 - self.beta1 ** self.t)
            v_hat = state["v"] / (1.0 - self.beta2 ** self.t)
            update = self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

            param[...] = (
                param.astype(np.float64, copy=False) - update
            ).astype(param.dtype, copy=False)

    def state_dict(self):
        pairs = list(self._iter_param_grad_pairs())
        exported_states = []

        for param, _ in pairs:
            state = self._get_state_for_param(param)
            exported_states.append({
                "m": state["m"].copy(),
                "v": state["v"].copy(),
            })

        return {
            "lr": self.lr,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
            "t": self.t,
            "states": exported_states,
        }

    def load_state_dict(self, state_dict):
        self.lr = float(state_dict["lr"])
        self.beta1 = float(state_dict["beta1"])
        self.beta2 = float(state_dict["beta2"])
        self.eps = float(state_dict["eps"])
        self.weight_decay = float(state_dict.get("weight_decay", 0.0))
        self.t = int(state_dict["t"])

        pairs = list(self._iter_param_grad_pairs())
        saved_states = state_dict["states"]

        if len(pairs) != len(saved_states):
            raise ValueError(
                f"State contains {len(saved_states)} parameter states, but current model has {len(pairs)} parameters."
            )

        self.state = {}
        for (param, _), saved in zip(pairs, saved_states):
            m = saved["m"]
            v = saved["v"]
            if m.shape != param.shape or v.shape != param.shape:
                raise ValueError(
                    f"Loaded state shape does not match parameter shape {param.shape}."
                )
            self.state[id(param)] = {
                "m": m.astype(np.float64, copy=True),
                "v": v.astype(np.float64, copy=True),
            }

    def __repr__(self):
        return (
            f"Adam(lr={self.lr}, beta1={self.beta1}, beta2={self.beta2}, "
            f"eps={self.eps}, weight_decay={self.weight_decay}, t={self.t})"
        )



def iterate_minibatches(X, y=None, batch_size=32, shuffle=True, seed=None):
    n = X.shape[0]
    indices = np.arange(n)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_idx = indices[start:end]
        if y is None:
            yield X[batch_idx]
        else:
            yield X[batch_idx], y[batch_idx]



def recursive_copy_structure(obj):
    if isinstance(obj, np.ndarray):
        return obj.copy()
    if isinstance(obj, list):
        return [recursive_copy_structure(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(recursive_copy_structure(x) for x in obj)
    return obj



def recursive_assign_structure(dst, src):
    if isinstance(dst, np.ndarray):
        dst[...] = src
        return
    if isinstance(dst, list):
        if len(dst) != len(src):
            raise ValueError("Structure length mismatch during restore.")
        for d, s in zip(dst, src):
            recursive_assign_structure(d, s)
        return
    if isinstance(dst, tuple):
        if len(dst) != len(src):
            raise ValueError("Structure length mismatch during restore.")
        for d, s in zip(dst, src):
            recursive_assign_structure(d, s)
        return
    raise TypeError(f"Unsupported structure type: {type(dst)}")



def get_model_state(model):
    return recursive_copy_structure(model.getParameters())



def load_model_state(model, state):
    recursive_assign_structure(model.getParameters(), state)



def mse_metric(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))



def mae_metric(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))



def rmse_metric(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))



def r2_metric(y_true, y_pred):
    y_true_mean = np.mean(y_true, axis=0, keepdims=True)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true_mean) ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)



def accuracy_metric(y_true, y_pred_proba):
    pred_labels = np.argmax(y_pred_proba, axis=1)
    if y_true.ndim == 2:
        true_labels = np.argmax(y_true, axis=1)
    else:
        true_labels = y_true
    return float(np.mean(pred_labels == true_labels))


class LinearWarmup:
    def __init__(self, optimizer, warmup_epochs, start_lr=1e-5, target_lr=None):
        self.optimizer = optimizer
        self.warmup_epochs = int(warmup_epochs)
        self.start_lr = float(start_lr)
        self.target_lr = float(target_lr) if target_lr is not None else float(optimizer.lr)
        if self.warmup_epochs < 0:
            raise ValueError("warmup_epochs must be >= 0")

    def step(self, epoch):
        if self.warmup_epochs <= 0:
            return
        if epoch < self.warmup_epochs:
            progress = (epoch + 1) / self.warmup_epochs
            new_lr = self.start_lr + progress * (self.target_lr - self.start_lr)
            self.optimizer.set_lr(new_lr)
        elif epoch == self.warmup_epochs:
            self.optimizer.set_lr(self.target_lr)


class StepLRScheduler:
    def __init__(self, optimizer, step_size=10, gamma=0.5, min_lr=1e-6):
        self.optimizer = optimizer
        self.step_size = int(step_size)
        self.gamma = float(gamma)
        self.min_lr = float(min_lr)
        if self.step_size <= 0:
            raise ValueError("step_size must be > 0")
        if not (0.0 < self.gamma < 1.0):
            raise ValueError("gamma must be in (0, 1)")

    def step(self, epoch):
        if (epoch + 1) % self.step_size == 0:
            new_lr = max(self.optimizer.lr * self.gamma, self.min_lr)
            self.optimizer.set_lr(new_lr)


class ReduceLROnPlateau:
    def __init__(self, optimizer, factor=0.5, patience=5, min_lr=1e-6, min_delta=0.0):
        self.optimizer = optimizer
        self.factor = float(factor)
        self.patience = int(patience)
        self.min_lr = float(min_lr)
        self.min_delta = float(min_delta)
        self.best = None
        self.bad_epochs = 0

        if not (0.0 < self.factor < 1.0):
            raise ValueError("factor must be in (0, 1)")
        if self.patience < 1:
            raise ValueError("patience must be >= 1")

    def step(self, value):
        if self.best is None or value < self.best - self.min_delta:
            self.best = value
            self.bad_epochs = 0
            return
        self.bad_epochs += 1
        if self.bad_epochs >= self.patience:
            new_lr = max(self.optimizer.lr * self.factor, self.min_lr)
            self.optimizer.set_lr(new_lr)
            self.bad_epochs = 0


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0, mode="min"):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.best = None
        self.bad_epochs = 0
        self.should_stop = False

        if self.patience < 1:
            raise ValueError("patience must be >= 1")
        if self.mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")

    def step(self, value):
        improved = False
        if self.best is None:
            improved = True
        elif self.mode == "min" and value < self.best - self.min_delta:
            improved = True
        elif self.mode == "max" and value > self.best + self.min_delta:
            improved = True

        if improved:
            self.best = value
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
            if self.bad_epochs >= self.patience:
                self.should_stop = True
        return improved


class Trainer:
    def __init__(
        self,
        model,
        criterion,
        optimizer,
        metric_fn=None,
        metric_name="metric",
        scheduler=None,
        warmup=None,
        early_stopping=None,
        monitor="val_loss",
        monitor_mode="min",
        restore_best_weights=True,
        target_transform=None,
        inverse_target_transform=None,
    ):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.metric_fn = metric_fn
        self.metric_name = metric_name
        self.scheduler = scheduler
        self.warmup = warmup
        self.early_stopping = early_stopping
        self.monitor = monitor
        self.monitor_mode = monitor_mode
        self.restore_best_weights = restore_best_weights
        self.target_transform = target_transform
        self.inverse_target_transform = inverse_target_transform

        if self.monitor_mode not in ("min", "max"):
            raise ValueError("monitor_mode must be 'min' or 'max'")

        self.best_state = None
        self.best_epoch = None
        self.best_value = None
        self.history = {
            "train_loss": [],
            "val_loss": [],
            f"train_{self.metric_name}": [],
            f"val_{self.metric_name}": [],
            "lr": [],
        }

    def _compute_metric(self, y_true, y_pred):
        if self.metric_fn is None:
            return None
        y_true_metric = y_true
        y_pred_metric = y_pred
        if self.inverse_target_transform is not None:
            y_true_metric = self.inverse_target_transform(y_true_metric)
            y_pred_metric = self.inverse_target_transform(y_pred_metric)
        return self.metric_fn(y_true_metric, y_pred_metric)

    def _forward_loss(self, X_batch, y_batch):
        preds = self.model.forward(X_batch)
        loss = self.criterion.forward(preds, y_batch)
        return preds, loss

    def _train_one_epoch(self, X_train, y_train, batch_size=32, shuffle=True, seed=None):
        self.model.train()
        batch_losses = []
        all_preds = []
        all_targets = []

        for X_batch, y_batch in iterate_minibatches(
            X_train, y_train, batch_size=batch_size, shuffle=shuffle, seed=seed
        ):
            y_batch_used = y_batch
            if self.target_transform is not None:
                y_batch_used = self.target_transform(y_batch)

            self.optimizer.zero_grad()
            preds, loss = self._forward_loss(X_batch, y_batch_used)
            grad_loss = self.criterion.backward(preds, y_batch_used)
            self.model.backward(X_batch, grad_loss)
            self.optimizer.step()

            batch_losses.append(loss)
            all_preds.append(preds.copy())
            all_targets.append(y_batch_used.copy())

        epoch_loss = float(np.mean(batch_losses))
        all_preds = np.concatenate(all_preds, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        epoch_metric = self._compute_metric(all_targets, all_preds)
        return epoch_loss, epoch_metric

    def _validate_one_epoch(self, X_val, y_val, batch_size=32):
        self.model.evaluate()
        batch_losses = []
        all_preds = []
        all_targets = []

        for X_batch, y_batch in iterate_minibatches(
            X_val, y_val, batch_size=batch_size, shuffle=False
        ):
            y_batch_used = y_batch
            if self.target_transform is not None:
                y_batch_used = self.target_transform(y_batch)

            preds, loss = self._forward_loss(X_batch, y_batch_used)
            batch_losses.append(loss)
            all_preds.append(preds.copy())
            all_targets.append(y_batch_used.copy())

        epoch_loss = float(np.mean(batch_losses))
        all_preds = np.concatenate(all_preds, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        epoch_metric = self._compute_metric(all_targets, all_preds)
        return epoch_loss, epoch_metric

    def fit(
        self,
        X_train,
        y_train,
        X_val=None,
        y_val=None,
        epochs=20,
        batch_size=32,
        shuffle=True,
        verbose=1,
        seed=42,
    ):
        has_val = X_val is not None and y_val is not None

        for epoch in range(epochs):
            if self.warmup is not None:
                self.warmup.step(epoch)

            train_loss, train_metric = self._train_one_epoch(
                X_train, y_train, batch_size=batch_size, shuffle=shuffle, seed=seed + epoch
            )

            if has_val:
                val_loss, val_metric = self._validate_one_epoch(X_val, y_val, batch_size=batch_size)
            else:
                val_loss, val_metric = None, None

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history[f"train_{self.metric_name}"].append(train_metric)
            self.history[f"val_{self.metric_name}"].append(val_metric)
            self.history["lr"].append(self.optimizer.lr)

            if self.monitor == "train_loss":
                current_value = train_loss
            elif self.monitor == "val_loss":
                current_value = val_loss if has_val else train_loss
            elif self.monitor == f"train_{self.metric_name}":
                current_value = train_metric
            elif self.monitor == f"val_{self.metric_name}":
                current_value = val_metric if has_val else train_metric
            else:
                raise ValueError(f"Unsupported monitor: {self.monitor}")

            improved = False
            if self.best_value is None:
                improved = True
            elif self.monitor_mode == "min" and current_value < self.best_value:
                improved = True
            elif self.monitor_mode == "max" and current_value > self.best_value:
                improved = True

            if improved:
                self.best_value = current_value
                self.best_epoch = epoch
                self.best_state = get_model_state(self.model)

            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    monitored_for_scheduler = val_loss if has_val else train_loss
                    self.scheduler.step(monitored_for_scheduler)
                else:
                    self.scheduler.step(epoch)

            if self.early_stopping is not None:
                self.early_stopping.step(current_value)
                if self.early_stopping.should_stop:
                    if verbose:
                        print(f"Early stopping at epoch {epoch + 1}")
                    break

            if verbose:
                msg = f"Epoch {epoch + 1}/{epochs} | lr={self.optimizer.lr:.6f} | train_loss={train_loss:.6f}"
                if train_metric is not None:
                    msg += f" | train_{self.metric_name}={train_metric:.6f}"
                if has_val:
                    msg += f" | val_loss={val_loss:.6f}"
                    if val_metric is not None:
                        msg += f" | val_{self.metric_name}={val_metric:.6f}"
                print(msg)

        if self.restore_best_weights and self.best_state is not None:
            load_model_state(self.model, self.best_state)

        return self.history

    def evaluate(self, X, y, batch_size=32):
        loss, metric = self._validate_one_epoch(X, y, batch_size=batch_size)
        return {
            "loss": loss,
            self.metric_name: metric,
        }

    def predict(self, X, batch_size=32):
        self.model.evaluate()
        preds = []
        for X_batch in iterate_minibatches(X, y=None, batch_size=batch_size, shuffle=False):
            batch_pred = self.model.forward(X_batch)
            preds.append(batch_pred.copy())
        preds = np.concatenate(preds, axis=0)
        if self.inverse_target_transform is not None:
            preds = self.inverse_target_transform(preds)
        return preds
