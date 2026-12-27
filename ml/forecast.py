"""Time-aware count forecasting with persistence, linear and multivariate LSTM modes."""

from collections import deque
from pathlib import Path

import numpy as np

FEATURE_NAMES = [
    "count",
    "count_delta",
    "density_mean",
    "density_max_zone",
    "kinematic_score",
]


class TrendForecast:
    name = "linear_trend_baseline"
    input_size = 1

    def __init__(self, max_history=60):
        self.history = deque(maxlen=max_history)

    def update(self, timestamp, count, features=None):
        if not self.history or timestamp > self.history[-1][0]:
            self.history.append(
                (float(timestamp), float(count), list(features or [count]))
            )

    def predict(self, horizon=10):
        if len(self.history) < 5 or self.history[-1][0] - self.history[0][0] < 4:
            return {
                "method": self.name,
                "status": "warming_up",
                "horizon_seconds": horizon,
                "count": None,
            }
        values = np.asarray([[r[0], r[1]] for r in self.history])
        t = values[:, 0] - values[-1, 0]
        slope = float(np.polyfit(t, values[:, 1], 1)[0])
        return {
            "method": self.name,
            "status": "experimental",
            "horizon_seconds": horizon,
            "count": round(max(0.0, float(values[-1, 1] + slope * horizon)), 1),
            "slope_per_second": round(slope, 3),
        }


def make_lstm(input_size=1, hidden_size=None, num_layers=1, dropout=0.0):
    from torch import nn

    class CountLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            hidden = int(hidden_size) if hidden_size is not None else (32 if input_size == 1 else 64)
            eff_dropout = float(dropout) if num_layers > 1 else 0.0
            self.input_norm = nn.LayerNorm(input_size) if num_layers > 1 or hidden_size is not None else nn.Identity()
            self.lstm = nn.LSTM(
                input_size,
                hidden,
                num_layers=num_layers,
                batch_first=True,
                dropout=eff_dropout,
            )
            self.out_dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
            self.head = (
                nn.Linear(hidden, 1)
                if input_size == 1 and num_layers == 1 and hidden_size is None
                else nn.Sequential(
                    nn.Linear(hidden, max(16, hidden // 2)),
                    nn.SiLU() if hidden_size is not None else nn.ReLU(),
                    self.out_dropout,
                    nn.Linear(max(16, hidden // 2), 1),
                )
            )

        def forward(self, x):
            x = self.input_norm(x)
            output, _ = self.lstm(x)
            return self.head(output[:, -1]).squeeze(-1)

    return CountLSTM()


class CountForecaster(TrendForecast):
    def __init__(self, checkpoint):
        super().__init__(max_history=1801)
        self.model = None
        self.config = {}
        if Path(checkpoint).exists():
            import torch

            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.config = saved["metadata"]
            if self.config.get("unit","seconds")!="seconds":
                raise ValueError("Frame-based forecasts require a validated time conversion")
            self.input_size = int(self.config.get("input_size", 1))
            self.model = make_lstm(
                self.input_size,
                hidden_size=self.config.get("hidden_size"),
                num_layers=int(self.config.get("num_layers", 1)),
                dropout=float(self.config.get("dropout", 0.0)),
            )
            self.model.load_state_dict(saved["state_dict"])
            self.model.eval()

    def update(self, timestamp, count, features=None):
        if self.input_size == 1:
            features = [float(count)]
        else:
            features = list(features or [])
            if len(features) != self.input_size:
                raise ValueError(
                    f"Forecast expects {self.input_size} features, received {len(features)}"
                )
        return super().update(timestamp, count, features)

    def predict(self, horizon=10):
        if self.model is None:
            return super().predict(horizon)
        import torch

        c = self.config
        window = int(c["window"])
        if (
            len(self.history) < 2
            or self.history[-1][0] - self.history[0][0] < window - 1
        ):
            return {
                "method": "count_lstm",
                "status": "warming_up",
                "horizon_seconds": c["horizon"],
                "count": None,
            }
        times = np.asarray([r[0] for r in self.history], dtype=np.float32)
        values = np.asarray([r[2] for r in self.history], dtype=np.float32)
        target_times = np.arange(window, dtype=np.float32) - (window - 1) + times[-1]
        sequence = np.stack(
            [
                np.interp(target_times, times, values[:, i])
                for i in range(self.input_size)
            ],
            axis=1,
        )
        if c.get("source")=="runtime_events":
            indices=times.searchsorted(target_times,side="right")-1
            if min(indices)<0 or max(target_times-times[indices])>.75:
                return dict(method="count_lstm",status="insufficient_sampling",count=None,horizon_seconds=c["horizon"])
            sequence=values[indices].copy()
        if self.input_size >= 2 and c.get("recompute_delta", self.input_size == 5):
            sequence[:, 1] = np.diff(sequence[:, 0], prepend=sequence[0, 0])
        mean = np.asarray(c.get("feature_mean", [c.get("mean")]), dtype=np.float32)
        std = np.maximum(
            np.asarray(c.get("feature_std", [c.get("std")]), dtype=np.float32), 1e-6
        )
        with torch.inference_mode():
            raw = self.model(
                torch.tensor((sequence - mean) / std, dtype=torch.float32)[None]
            ).item()
        if c.get("residual", False):
            target_scale = float(c.get("target_std", std[0]))
            target_offset = float(c.get("target_mean", 0.0))
            predicted = float(sequence[-1, 0]) + raw * target_scale + target_offset
        else:
            predicted = raw * float(std[0]) + float(mean[0])
        return {
            "method": "count_lstm",
            "status": "experimental",
            "horizon_seconds": c["horizon"],
            "count": round(max(0.0, predicted), 1),
            "residual": bool(c.get("residual", False)),
            "training_source": c.get("source", c.get("source_csv", "unspecified")),
            "feature_names": c.get("feature_names", FEATURE_NAMES),
        }


class PersistenceForecast(TrendForecast):
    name = "persistence_baseline"

    def predict(self, horizon=3):
        return {
            "method": self.name,
            "status": "comparison_baseline",
            "horizon_seconds": horizon,
            "count": round(self.history[-1][1], 1) if self.history else None,
        }


def create_forecaster(mode, checkpoint):
    if mode == "lstm":
        return CountForecaster(checkpoint)
    if mode == "linear":
        return TrendForecast()
    return PersistenceForecast()
