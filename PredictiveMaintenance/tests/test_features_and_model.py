from pathlib import Path
import numpy as np
import pandas as pd
from src.ml.features import (
    FEATURE_NAMES,
    MachineStateBuffer,
    SENSOR_COLUMNS,
    SENSOR_METADATA,
    compute_batch_features,
)
from src.ml.predictor import FailurePredictor
from src.schemas import SensorPayload


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_batch_and_streaming_feature_parity_with_missing_values() -> None:
    baseline_medians = {col: float(SENSOR_METADATA[col]["baseline_mean"]) for col in SENSOR_COLUMNS}
    sequence = [
        {
            "temperature_c": 65.0,
            "vibration_mm_s": 1.8,
            "pressure_bar": 102.0,
            "rpm": 1500.0,
            "current_amps": 21.0,
            "acoustic_db": 62.0,
            "oil_viscosity_cst": 46.0,
        },
        {
            "temperature_c": 68.0,
            "vibration_mm_s": None,  # Missing sensor packet -> forward-fill to 1.8
            "pressure_bar": 100.5,
            "rpm": 1490.0,
            "current_amps": 22.0,
            "acoustic_db": 64.0,
            "oil_viscosity_cst": 45.2,
        },
        {
            "temperature_c": 74.0,
            "vibration_mm_s": 3.2,
            "pressure_bar": 97.0,
            "rpm": 1470.0,
            "current_amps": 24.5,
            "acoustic_db": 69.0,
            "oil_viscosity_cst": 43.0,
        },
    ]

    df = pd.DataFrame(
        [
            {"run_id": "R1", "cycle": idx, **{k: (np.nan if v is None else v) for k, v in row.items()}}
            for idx, row in enumerate(sequence)
        ]
    )
    batch_features = compute_batch_features(df, group_col="run_id", order_col="cycle", window_size=5)

    buffer = MachineStateBuffer(window_size=5, baseline_medians=baseline_medians)
    stream_rows = []
    imputed_at_step_1: list[str] = []
    for idx, row in enumerate(sequence):
        res = buffer.push_and_featurize(row)
        if idx == 1:
            imputed_at_step_1 = res.imputed_sensors
        stream_rows.append(res.features_df.iloc[0])

    assert imputed_at_step_1 == ["vibration_mm_s"]
    stream_features = pd.DataFrame(stream_rows)[FEATURE_NAMES].reset_index(drop=True)
    pd.testing.assert_frame_equal(batch_features[FEATURE_NAMES], stream_features, atol=1e-9)


def test_predictor_distinguishes_healthy_vs_degrading_machine() -> None:
    predictor = FailurePredictor(
        model_path=ROOT_DIR / "artifacts" / "model.joblib",
        metrics_path=ROOT_DIR / "artifacts" / "model_metrics.json",
    )

    # Feed a short sequence of nominal healthy readings
    healthy_result = None
    for _ in range(5):
        healthy_result = predictor.predict(
            SensorPayload(
                machine_id="M-TEST-OK",
                temperature_c=65.5,
                vibration_mm_s=1.8,
                pressure_bar=102.0,
                rpm=1505.0,
                current_amps=20.8,
                acoustic_db=62.0,
                oil_viscosity_cst=46.0,
            )
        )
    assert healthy_result is not None
    assert 0.0 <= healthy_result.failure_probability <= 1.0
    assert healthy_result.failure_probability < 0.30
    assert healthy_result.status == "HEALTHY"

    # Feed a progressive degradation sequence culminating in severe fault levels
    degraded_result = None
    for step in range(8):
        frac = (step + 1) / 8.0
        degraded_result = predictor.predict(
            SensorPayload(
                machine_id="M-TEST-FAIL",
                temperature_c=67.0 + 28.0 * frac,
                vibration_mm_s=1.9 + 5.8 * frac,
                pressure_bar=102.0 - 20.0 * frac,
                rpm=1500.0 - 95.0 * frac,
                current_amps=21.0 + 13.0 * frac,
                acoustic_db=62.5 + 23.0 * frac,
                oil_viscosity_cst=46.0 - 12.0 * frac,
            )
        )

    assert degraded_result is not None
    assert degraded_result.failure_probability >= 0.70
    assert degraded_result.predicted_failure_24h is True
    assert degraded_result.status == "CRITICAL"
    assert len(degraded_result.drifted_sensors) >= 2
    assert len(degraded_result.top_drivers) == 3
