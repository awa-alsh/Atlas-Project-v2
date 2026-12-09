"""Model families of the machine learning engine (spec V2.0.11, built as V2.0.18).

Nine families in the order of work the spec gives: a regularized linear model
first, then three kinds of gradient-boosted trees, then five neural networks.
Each has a written list of settings it may be tried with, and one function
that fits it:

    fit(family, setting, data, target, fit_rows, stop_rows, predict_rows, objective)
        -> (scores on the stop rows, scores on the predict rows, details)

`data["held"]` is the feature matrix of one timeframe, one row per bar, held
inside the limits of the training rows, with NaN where a feature has no value.
`data["standard"]` is the same matrix less the training rows' mean, divided by
their standard deviation, with zero where there was no value. The trees read
the first, the linear model and the networks the second. The three row masks
come from `predictor.fold_rows`: fit rows and stop rows lie inside the training
window, and nothing here ever sees the target of a predict row.

A score is a number that is larger when the model expects the price to rise:
the predicted move or outcome, or the log-odds of a rise.

A network for sequences reads, for a bar, the standardized features of that
bar and of the `lookback - 1` bars before it. A window never reaches forward.
"""

from __future__ import annotations

import hashlib

import numpy as np

SEED = 17
LINEAR = ("linear",)
TREES = ("xgboost", "lightgbm", "catboost")
NETS = ("mlp", "tcn", "gru", "lstm", "transformer")
FAMILIES = LINEAR + TREES + NETS
# Trees: boosting rounds at most, and rounds without improvement on the stop rows before stopping.
ROUNDS = 600
PATIENCE = 50
# Networks: passes over the fit rows at most, and passes without improvement on the stop rows before stopping.
MAX_EPOCHS = 30
EPOCH_PATIENCE = 4

# The settings a family may be tried with. The first value of each is the written default; a search draws from the rest.
# Written before any model of this engine was trained. Changing a list makes new settings, which are new experiments.
_NET = {"dropout": (0.1, 0.0, 0.3), "lr": (0.001, 0.0003, 0.003), "weight_decay": (0.0001, 0.0, 0.01), "batch": (512, 256, 1024)}
SPACES = {
    "linear": {"alpha": (100.0, 10.0, 1000.0, 1.0, 10000.0)},
    "xgboost": {"max_depth": (5, 3, 4, 6, 2), "eta": (0.03, 0.05, 0.1), "min_child_weight": (200, 50, 100, 400), "subsample": (0.7, 0.5, 0.9),
                "colsample_bytree": (0.7, 0.5, 0.9), "lambda": (5.0, 1.0, 20.0)},
    "lightgbm": {"num_leaves": (15, 7, 31), "learning_rate": (0.03, 0.05, 0.1), "min_data_in_leaf": (200, 50, 100, 400), "feature_fraction": (0.7, 0.5, 0.9),
                 "bagging_fraction": (0.7, 0.5, 0.9), "lambda_l2": (5.0, 1.0, 20.0)},
    "catboost": {"depth": (4, 3, 6), "learning_rate": (0.03, 0.05, 0.1), "l2_leaf_reg": (10.0, 3.0, 30.0), "rsm": (0.7, 0.5, 1.0)},
    "mlp": {"width": (64, 32, 128), "depth": (2, 1, 3), **_NET},
    "tcn": {"width": (32, 16, 64), "depth": (3, 2, 4), "lookback": (32, 16, 64), **_NET},
    "gru": {"width": (32, 16, 64), "depth": (1, 2), "lookback": (32, 16, 64), **_NET},
    "lstm": {"width": (32, 16, 64), "depth": (1, 2), "lookback": (32, 16, 64), **_NET},
    "transformer": {"width": (32, 16, 64), "heads": (2, 4), "depth": (1, 2), "lookback": (32, 16, 64), **_NET},
}


def group(family: str) -> str:
    if family in LINEAR:
        return "linear"
    if family in TREES:
        return "trees"
    if family in NETS:
        return "nets"
    raise ValueError(f"a model family is one of {FAMILIES}")


def training_rule(family: str) -> dict:
    """How a family is fitted, apart from its setting. Part of what a model is."""
    kind = group(family)
    if kind == "linear":
        return {"penalty": "L2", "loss": "squared error for a move or an outcome, cross-entropy for a direction"}
    if kind == "trees":
        return {"rounds": ROUNDS, "early_stopping_rounds": PATIENCE, "loss": "squared error for a move or an outcome, cross-entropy for a direction"}
    return {"max_epochs": MAX_EPOCHS, "early_stopping_epochs": EPOCH_PATIENCE, "optimizer": "AdamW", "gradient_clip": 1.0,
            "loss": "Huber for a move or an outcome, cross-entropy for a direction"}


def _pick(family: str, seed: int, draw: int, name: str, size: int) -> int:
    """A reproducible choice that does not depend on any library's random numbers, so that two computers draw the same settings."""
    return int(hashlib.sha256(f"{family}|{seed}|{draw}|{name}".encode("utf-8")).hexdigest()[:12], 16) % size


def settings(family: str, count: int, seed: int = SEED) -> list:
    """The first `count` settings of a family: its written default, then distinct draws from its list in a fixed order."""
    group(family)
    space = SPACES[family]
    names = list(space)
    out = [{name: space[name][0] for name in names}]
    total = int(np.prod([len(space[name]) for name in names]))
    wanted = max(1, min(int(count), total))
    if len(names) == 1:
        return [{names[0]: value} for value in space[names[0]][:wanted]]
    draw = 0
    while len(out) < wanted and draw < 10_000:
        candidate = {name: space[name][_pick(family, seed, draw, name, len(space[name]))] for name in names}
        draw += 1
        if candidate not in out:
            out.append(candidate)
    return out


def resolve_device(device: str) -> str:
    """`auto` is the graphics card when torch can see one, the processor otherwise."""
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def fit(family: str, setting: dict, data: dict, target: np.ndarray, fit_rows: np.ndarray, stop_rows: np.ndarray, predict_rows: np.ndarray, objective: str,
        *, device: str = "cpu", seed: int = SEED) -> tuple:
    """Fit one setting of one family on the fit rows, stopping on the stop rows where the family does. Scores for the stop rows and the predict rows."""
    kind = group(family)
    if kind == "linear":
        return _linear(setting, data, target, fit_rows, stop_rows, predict_rows, objective)
    if kind == "trees":
        return {"xgboost": _xgboost, "lightgbm": _lightgbm, "catboost": _catboost}[family](setting, data, target, fit_rows, stop_rows, predict_rows, objective, device, seed)
    return _network(family, setting, data, target, fit_rows, stop_rows, predict_rows, objective, device, seed)


# ----- linear ---------------------------------------------------------------------


def _logistic(x: np.ndarray, y: np.ndarray, alpha: float, steps: int = 40) -> tuple:
    """L2-penalized logistic regression by Newton's method. The intercept is not penalized."""
    rows, columns = x.shape
    design = np.hstack([x, np.ones((rows, 1))])
    penalty = np.eye(columns + 1) * float(alpha)
    penalty[columns, columns] = 0.0
    weights = np.zeros(columns + 1)
    rate = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
    weights[columns] = np.log(rate / (1 - rate))
    for _ in range(steps):
        probability = 1.0 / (1.0 + np.exp(-np.clip(design @ weights, -30, 30)))
        gradient = design.T @ (probability - y) + penalty @ weights
        hessian = (design * (probability * (1 - probability))[:, None]).T @ design + penalty + 1e-8 * np.eye(columns + 1)
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if np.abs(step).max() < 1e-9:
            break
    return weights[:columns], float(weights[columns])


def _linear(setting, data, target, fit_rows, stop_rows, predict_rows, objective) -> tuple:
    x = data["standard"]
    alpha = float(setting["alpha"])
    fitted, aim = x[fit_rows].astype(np.float64), target[fit_rows].astype(np.float64)
    if objective == "direction":
        weights, intercept = _logistic(fitted, aim, alpha)
    else:
        intercept = float(aim.mean())
        weights = np.linalg.solve(fitted.T @ fitted + alpha * np.eye(fitted.shape[1]), fitted.T @ (aim - intercept))

    def scores(rows: np.ndarray) -> np.ndarray:
        return x[rows].astype(np.float64) @ weights + intercept

    return scores(stop_rows), scores(predict_rows), {"fit_rows": int(fit_rows.sum())}


# ----- gradient-boosted trees -----------------------------------------------------


def _xgboost(setting, data, target, fit_rows, stop_rows, predict_rows, objective, device, seed) -> tuple:
    import xgboost as xgb

    x = data["held"]
    params = {"tree_method": "hist", "objective": "binary:logistic" if objective == "direction" else "reg:squarederror", "max_bin": 128, "seed": int(seed),
              "device": device, "verbosity": 0, **{name: setting[name] for name in SPACES["xgboost"]}}
    try:
        train = xgb.QuantileDMatrix(x[fit_rows], target[fit_rows].astype(np.float32), max_bin=128)
        halt = xgb.QuantileDMatrix(x[stop_rows], target[stop_rows].astype(np.float32), ref=train, max_bin=128)
        booster = xgb.train(params, train, num_boost_round=ROUNDS, evals=[(halt, "stop")], early_stopping_rounds=PATIENCE, verbose_eval=False)
    except xgb.core.XGBoostError:
        if device == "cpu":
            raise
        return _xgboost(setting, data, target, fit_rows, stop_rows, predict_rows, objective, "cpu", seed)
    used = int(booster.best_iteration) + 1

    def scores(rows: np.ndarray) -> np.ndarray:
        return booster.predict(xgb.DMatrix(x[rows]), iteration_range=(0, used), output_margin=True).astype(np.float64)

    return scores(stop_rows), scores(predict_rows), {"trees": used, "device": device}


def _lightgbm(setting, data, target, fit_rows, stop_rows, predict_rows, objective, device, seed) -> tuple:
    import lightgbm as lgb

    x = data["held"]
    params = {"objective": "binary" if objective == "direction" else "regression", "bagging_freq": 1, "verbose": -1, "seed": int(seed), "deterministic": True,
              "force_row_wise": True, **{name: setting[name] for name in SPACES["lightgbm"]}}
    train = lgb.Dataset(x[fit_rows], target[fit_rows].astype(np.float32), params={"verbose": -1})
    halt = lgb.Dataset(x[stop_rows], target[stop_rows].astype(np.float32), reference=train)
    booster = lgb.train(params, train, num_boost_round=ROUNDS, valid_sets=[halt], callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
    used = int(booster.best_iteration) if booster.best_iteration and booster.best_iteration > 0 else int(booster.current_iteration())
    used = max(used, 1)

    def scores(rows: np.ndarray) -> np.ndarray:
        return np.asarray(booster.predict(x[rows], num_iteration=used, raw_score=True), dtype=np.float64)

    return scores(stop_rows), scores(predict_rows), {"trees": used, "device": "cpu"}


def _catboost(setting, data, target, fit_rows, stop_rows, predict_rows, objective, device, seed) -> tuple:
    import catboost as cb

    x = data["held"]
    params = {"loss_function": "Logloss" if objective == "direction" else "RMSE", "iterations": ROUNDS, "od_type": "Iter", "od_wait": PATIENCE, "use_best_model": True,
              "random_seed": int(seed), "verbose": False, "allow_writing_files": False, **{name: setting[name] for name in SPACES["catboost"]}}
    model = cb.CatBoost(params)
    model.fit(cb.Pool(x[fit_rows], target[fit_rows].astype(np.float32)), eval_set=cb.Pool(x[stop_rows], target[stop_rows].astype(np.float32)))
    best = model.get_best_iteration()

    def scores(rows: np.ndarray) -> np.ndarray:
        return np.asarray(model.predict(x[rows], prediction_type="RawFormulaVal"), dtype=np.float64)

    return scores(stop_rows), scores(predict_rows), {"trees": int(model.tree_count_ if best is None else best + 1), "device": "cpu"}


# ----- neural networks ------------------------------------------------------------


def build_network(family: str, setting: dict, features: int):
    """The network of a family for one setting. Small on purpose: the rows are tens of thousands, not millions."""
    import torch
    from torch import nn

    width, depth, dropout = int(setting["width"]), int(setting["depth"]), float(setting["dropout"])

    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(width)
            self.inner = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, width))

        def forward(self, x):
            return x + self.inner(self.norm(x))

    class MLP(nn.Module):
        """A residual network on the features of the bar itself."""

        def __init__(self):
            super().__init__()
            self.enter = nn.Linear(features, width)
            self.blocks = nn.Sequential(*[Residual() for _ in range(depth)])
            self.leave = nn.Linear(width, 1)

        def forward(self, x):
            return self.leave(self.blocks(self.enter(x)))

    class Dilated(nn.Module):
        def __init__(self, dilation: int):
            super().__init__()
            self.first = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
            self.second = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
            self.drop = nn.Dropout(dropout)

        def forward(self, x):
            inner = self.drop(nn.functional.gelu(self.first(x)))
            return x + self.drop(nn.functional.gelu(self.second(inner)))

    class TCN(nn.Module):
        """Temporal convolutions with doubling dilation over the window; the last position is the bar being decided."""

        def __init__(self):
            super().__init__()
            self.enter = nn.Conv1d(features, width, 1)
            self.blocks = nn.Sequential(*[Dilated(2 ** level) for level in range(depth)])
            self.leave = nn.Linear(width, 1)

        def forward(self, x):
            return self.leave(self.blocks(self.enter(x.transpose(1, 2)))[:, :, -1])

    class Recurrent(nn.Module):
        def __init__(self):
            super().__init__()
            cell = nn.GRU if family == "gru" else nn.LSTM
            self.cells = cell(features, width, num_layers=depth, batch_first=True, dropout=dropout if depth > 1 else 0.0)
            self.drop = nn.Dropout(dropout)
            self.leave = nn.Linear(width, 1)

        def forward(self, x):
            states, _ = self.cells(x)
            return self.leave(self.drop(states[:, -1]))

    class Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.enter = nn.Linear(features, width)
            self.place = nn.Parameter(torch.zeros(1, int(setting["lookback"]), width))
            layer = nn.TransformerEncoderLayer(width, int(setting["heads"]), dim_feedforward=2 * width, dropout=dropout, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(width)
            self.leave = nn.Linear(width, 1)

        def forward(self, x):
            return self.leave(self.norm(self.encoder(self.enter(x) + self.place)[:, -1]))

    return {"mlp": MLP, "tcn": TCN, "gru": Recurrent, "lstm": Recurrent, "transformer": Transformer}[family]()


def _network(family, setting, data, target, fit_rows, stop_rows, predict_rows, objective, device, seed) -> tuple:
    import torch

    batch = int(setting["batch"])
    for attempt in range(3):
        try:
            return _train_network(family, setting, data, target, fit_rows, stop_rows, predict_rows, objective, device, seed, batch)
        except RuntimeError as exc:
            # The graphics card's memory is measured by running out of it: half the batch, twice at most.
            if "out of memory" not in str(exc).lower() or attempt == 2:
                raise
            torch.cuda.empty_cache()
            batch = max(32, batch // 2)
    raise RuntimeError("unreachable")


def _train_network(family, setting, data, target, fit_rows, stop_rows, predict_rows, objective, device, seed, batch) -> tuple:
    import torch
    from torch import nn

    torch.manual_seed(int(seed))
    place = torch.device(device)
    x = torch.as_tensor(data["standard"], dtype=torch.float32, device=place)
    y = torch.as_tensor(np.nan_to_num(np.asarray(target, dtype=np.float64), nan=0.0), dtype=torch.float32, device=place)
    lookback = int(setting.get("lookback", 1))
    model = build_network(family, setting, int(x.shape[1])).to(place)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(setting["lr"]), weight_decay=float(setting["weight_decay"]))
    loss_of = nn.BCEWithLogitsLoss() if objective == "direction" else nn.SmoothL1Loss()
    back = torch.arange(lookback - 1, -1, -1, device=place)

    def inputs(rows):
        if lookback == 1:
            return x[rows]
        # Row t reads rows t - lookback + 1 to t, oldest first. Before the first bar there is nothing; the first bar stands in.
        return x[(rows[:, None] - back[None, :]).clamp_min(0)]

    def scores(rows) -> np.ndarray:
        model.eval()
        parts = []
        with torch.no_grad():
            for start in range(0, len(rows), 4096):
                parts.append(model(inputs(rows[start:start + 4096])).reshape(-1).float().cpu())
        return torch.cat(parts).numpy().astype(np.float64) if parts else np.zeros(0)

    fitted = torch.as_tensor(np.flatnonzero(fit_rows), device=place)
    stopping = torch.as_tensor(np.flatnonzero(stop_rows), device=place)
    predicted = torch.as_tensor(np.flatnonzero(predict_rows), device=place)
    shuffle = torch.Generator().manual_seed(int(seed))
    best_loss, best_state, without, epochs = float("inf"), None, 0, 0
    for _ in range(int(MAX_EPOCHS)):
        model.train()
        order = fitted[torch.randperm(len(fitted), generator=shuffle).to(place)]
        for start in range(0, len(order), batch):
            part = order[start:start + batch]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_of(model(inputs(part)).reshape(-1), y[part])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        epochs += 1
        held_out = float(loss_of(torch.as_tensor(scores(stopping), dtype=torch.float32, device=place), y[stopping]))
        if not np.isfinite(held_out):
            break
        if held_out < best_loss - 1e-7:
            best_loss, without = held_out, 0
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        else:
            without += 1
            if without >= int(EPOCH_PATIENCE):
                break
    if best_state is None:
        raise FloatingPointError("the network's loss on the stop rows was never a finite number")
    model.load_state_dict(best_state)
    details = {"epochs": epochs, "device": str(place), "batch": int(batch), "parameters": int(sum(value.numel() for value in model.parameters()))}
    return scores(stopping), scores(predicted), details
