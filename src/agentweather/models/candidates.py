"""Calendar-only challengers with deterministic inputs and training-only state."""

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agentweather.models.reference import bounded, calendar
from agentweather.schemas.weather import Output

SEQUENCE = 24
LSTM_HIDDEN = 12


def _sequence(times: pd.DatetimeIndex, zone: str) -> np.ndarray:
    offsets = pd.to_timedelta(np.tile(np.arange(1 - SEQUENCE, 1), len(times)), unit="h")
    flat = times.repeat(SEQUENCE) + offsets
    return calendar(flat, zone).reshape(len(times), SEQUENCE, -1).astype(np.float32)


def _torch_model(torch, outputs):
    class LastState(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.recurrent = torch.nn.LSTM(6, LSTM_HIDDEN, batch_first=True)
            self.output = torch.nn.Linear(LSTM_HIDDEN, outputs)

        def forward(self, values):
            states, _ = self.recurrent(values)
            return self.output(states[:, -1])

    return LastState()


@dataclass
class FittedCalendarModel:
    name: str
    output: Output
    zone: str
    trained_through: pd.Timestamp
    mean: np.ndarray
    scale: np.ndarray
    model: Any

    def predict(self, times: pd.DatetimeIndex) -> np.ndarray:
        if not len(times) or times.min() <= self.trained_through:
            raise ValueError("test predictions must follow the fitted reference window")
        if self.name == "sarimax":
            start = self.trained_through + pd.Timedelta(hours=1)
            future = pd.date_range(start, times.max(), freq="h")
            inputs = calendar(future, self.zone)
            prediction = np.column_stack(
                [item.forecast(len(future), exog=inputs) for item in self.model]
            )[future.get_indexer(times)]
        elif self.name == "lstm":
            import torch

            with torch.inference_mode():
                prediction = self.model(torch.from_numpy(_sequence(times, self.zone))).numpy()
        else:
            prediction = self.model.predict(calendar(times, self.zone)).reshape(len(times), -1)
        result = prediction * self.scale + self.mean
        if self.output == Output.WIND_DIRECTION:
            # A near-zero mean vector has no defensible bearing.
            angle = np.degrees(np.arctan2(result[:, 0], result[:, 1]))
            return np.where(np.linalg.norm(result, axis=1) > 1e-8, angle % 360, np.nan)
        return bounded(self.output, result[:, 0])

    def save(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        metadata = {
            "name": self.name,
            "output": self.output.value,
            "timezone": self.zone,
            "trained_through": self.trained_through.isoformat(),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "sequence_hours": SEQUENCE if self.name == "lstm" else None,
            "feature_signature": "valid-local-hour-fourier-1-2-and-day-of-year-fourier-1:v1",
        }
        if self.name == "lstm":
            import torch

            torch.save(self.model.state_dict(), root / "weights.pt")
        else:
            # These are local trusted artifacts. Never deserialize untrusted pickles.
            (root / "model.pkl").write_bytes(pickle.dumps(self.model))
        (root / "model.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def fit_candidate(
    name: str, output: Output, train: pd.Series, *, zone: str, seed: int, epochs: int
) -> FittedCalendarModel:
    values = train.to_numpy(dtype=float).reshape(-1, 1)
    if output == Output.WIND_DIRECTION:
        radians = np.radians(values[:, 0])
        values = np.column_stack((np.sin(radians), np.cos(radians)))
    mean = np.nanmean(values, axis=0)
    scale = np.nanstd(values, axis=0)
    scale[scale == 0] = 1
    standardized = (values - mean) / scale
    present = np.isfinite(standardized).all(axis=1)
    times = pd.DatetimeIndex(train.index)
    inputs = calendar(times, zone)
    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(
            n_estimators=80,
            max_depth=10,
            min_samples_leaf=12,
            random_state=seed,
            n_jobs=1,
        )
        target = standardized[present]
        model.fit(inputs[present], target.ravel() if target.shape[1] == 1 else target)
    elif name == "sarimax":
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        model = [
            SARIMAX(column, exog=inputs, order=(1, 0, 0), trend="c").fit(disp=False, maxiter=100)
            for column in standardized.T
        ]
        if not all(item.mle_retvals["converged"] for item in model):
            raise RuntimeError("SARIMAX optimizer did not converge")
    elif name == "lstm":
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(seed)
        model = _torch_model(torch, standardized.shape[1])
        optimizer = torch.optim.Adam(model.parameters(), lr=0.008)
        source = torch.from_numpy(_sequence(times[present], zone))
        target = torch.tensor(standardized[present], dtype=torch.float32)
        for _ in range(epochs):
            for start in range(0, len(source), 128):
                optimizer.zero_grad()
                residual = model(source[start : start + 128]) - target[start : start + 128]
                (residual**2).mean().backward()
                optimizer.step()
        model.eval()
    else:
        raise ValueError("unsupported candidate")
    return FittedCalendarModel(name, output, zone, times.max(), mean, scale, model)
