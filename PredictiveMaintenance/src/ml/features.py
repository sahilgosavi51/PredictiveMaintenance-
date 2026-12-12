from collections import deque
from dataclasses import dataclass
import math
from typing import Mapping, Optional
import numpy as np
import pandas as pd


SENSOR_COLUMNS: tuple[str, ...] = (
    "temperature_c",
    "vibration_mm_s",
    "pressure_bar",
    "rpm",
    "current_amps",
    "acoustic_db",
    "oil_viscosity_cst",
)

SENSOR_METADATA: dict[str, dict[str, object]] = {
    "temperature_c": {"label": "Temperature", "unit": "°C", "baseline_mean": 66.0, "baseline_std": 3.5},
    "vibration_mm_s": {"label": "Vibration", "unit": "mm/s", "baseline_mean": 1.85, "baseline_std": 0.35},
    "pressure_bar": {"label": "Pressure", "unit": "bar", "baseline_mean": 102.0, "baseline_std": 3.0},
    "rpm": {"label": "Speed", "unit": "RPM", "baseline_mean": 1500.0, "baseline_std": 28.0},
    "current_amps": {"label": "Motor Current", "unit": "A", "baseline_mean": 21.0, "baseline_std": 1.6},
    "acoustic_db": {"label": "Acoustic Level", "unit": "dB", "baseline_mean": 62.5, "baseline_std": 2.8},
    "oil_viscosity_cst": {"label": "Oil Viscosity", "unit": "cSt", "baseline_mean": 46.0, "baseline_std": 1.4},
}


def build_feature_names(sensor_columns: tuple[str, ...] = SENSOR_COLUMNS) -> list[str]:
    names: list[str] = []
    for col in sensor_columns:
        names.extend(
            [
                col,
                f"{col}_roll_mean",
                f"{col}_roll_std",
                f"{col}_delta",
            ]
        )
    return names


FEATURE_NAMES: list[str] = build_feature_names()


def compute_batch_features(
    df: pd.DataFrame,
    group_col: str = "run_id",
    order_col: str = "cycle",
    window_size: int = 10,
) -> pd.DataFrame:
    """
    Compute rolling features identically to the live streaming sliding window.
    Forward-fills missing sensor readings per trajectory before rolling calculations.
    """
    ordered = df.sort_values([group_col, order_col]).reset_index(drop=True).copy()

    # Forward-fill missing readings within each machine trajectory; backfill any leading NaN with global median.
    for col in SENSOR_COLUMNS:
        ordered[col] = ordered.groupby(group_col)[col].ffill()
        median_val = float(ordered[col].median()) if not ordered[col].dropna().empty else float(
            SENSOR_METADATA[col]["baseline_mean"]  # type: ignore[arg-type]
        )
        ordered[col] = ordered[col].fillna(median_val)

    feature_frames: dict[str, pd.Series] = {}
    grouped = ordered.groupby(group_col, sort=False)

    for col in SENSOR_COLUMNS:
        series_group = grouped[col]
        roll_mean = series_group.transform(lambda s: s.rolling(window=window_size, min_periods=1).mean())
        roll_std = series_group.transform(lambda s: s.rolling(window=window_size, min_periods=1).std(ddof=0)).fillna(0.0)
        lagged = series_group.transform(lambda s: s.shift(window_size - 1).fillna(s.iloc[0]))
        delta = ordered[col] - lagged

        feature_frames[col] = ordered[col]
        feature_frames[f"{col}_roll_mean"] = roll_mean
        feature_frames[f"{col}_roll_std"] = roll_std
        feature_frames[f"{col}_delta"] = delta

    return pd.DataFrame(feature_frames, index=ordered.index)[FEATURE_NAMES]


@dataclass
class WindowComputation:
    features_df: pd.DataFrame
    clean_sensors: dict[str, float]
    imputed_sensors: list[str]


class MachineStateBuffer:
    """Per-machine sliding window buffer for live streaming inference."""

    def __init__(self, window_size: int, baseline_medians: Mapping[str, float]) -> None:
        self.window_size = window_size
        self.baseline_medians = dict(baseline_medians)
        self._history: deque[dict[str, float]] = deque(maxlen=window_size)
        self._last_valid: dict[str, float] = {}

    def push_and_featurize(self, raw_sensors: Mapping[str, Optional[float]]) -> WindowComputation:
        clean_sensors: dict[str, float] = {}
        imputed_sensors: list[str] = []

        for col in SENSOR_COLUMNS:
            val = raw_sensors.get(col)
            if val is not None and math.isfinite(float(val)):
                numeric = float(val)
                clean_sensors[col] = numeric
                self._last_valid[col] = numeric
            else:
                fallback = self._last_valid.get(col, self.baseline_medians[col])
                clean_sensors[col] = float(fallback)
                imputed_sensors.append(col)

        self._history.append(clean_sensors)

        row_features: dict[str, float] = {}
        for col in SENSOR_COLUMNS:
            values = np.array([entry[col] for entry in self._history], dtype=np.float64)
            row_features[col] = float(values[-1])
            row_features[f"{col}_roll_mean"] = float(np.mean(values))
            row_features[f"{col}_roll_std"] = float(np.std(values, ddof=0))
            row_features[f"{col}_delta"] = float(values[-1] - values[0])

        features_df = pd.DataFrame([row_features], columns=FEATURE_NAMES)
        return WindowComputation(
            features_df=features_df,
            clean_sensors=clean_sensors,
            imputed_sensors=imputed_sensors,
        )

    def reset(self) -> None:
        self._history.clear()
        self._last_valid.clear()
