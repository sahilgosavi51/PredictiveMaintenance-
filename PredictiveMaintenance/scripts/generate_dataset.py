from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.features import SENSOR_COLUMNS, SENSOR_METADATA


def generate_historical_telemetry(
    n_failure_runs: int = 60,
    n_healthy_runs: int = 15,
    missing_rate: float = 0.03,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    failure_archetypes = ("bearing_wear", "hydraulic_leak", "thermal_overload")

    total_runs = n_failure_runs + n_healthy_runs
    for run_idx in range(total_runs):
        run_id = f"RUN-{run_idx + 1:03d}"
        machine_id = f"M-{101 + (run_idx % 5)}"
        is_healthy_run = run_idx >= n_failure_runs
        n_cycles = int(rng.integers(110, 185))
        archetype = str(rng.choice(failure_archetypes))

        # Slight unit-to-unit baseline offset (simulates normal equipment differences)
        temp_offset = float(rng.normal(0.0, 1.5))
        vib_offset = float(rng.normal(0.0, 0.12))
        press_offset = float(rng.normal(0.0, 1.2))
        rpm_offset = float(rng.normal(0.0, 12.0))
        curr_offset = float(rng.normal(0.0, 0.6))
        acoust_offset = float(rng.normal(0.0, 1.1))
        oil_offset = float(rng.normal(0.0, 0.5))

        onset_offset = int(rng.integers(32, 46))
        onset_cycle = n_cycles - onset_offset

        for cycle in range(n_cycles):
            # Mild ambient diurnal cycle
            diurnal = float(np.sin(cycle / 12.0 * np.pi))

            temp = 66.0 + temp_offset + 1.2 * diurnal + float(rng.normal(0.0, 1.6))
            vib = 1.85 + vib_offset + float(rng.normal(0.0, 0.22))
            press = 102.0 + press_offset + float(rng.normal(0.0, 1.8))
            rpm = 1500.0 + rpm_offset + float(rng.normal(0.0, 18.0))
            curr = 21.0 + curr_offset + 0.4 * diurnal + float(rng.normal(0.0, 0.9))
            acoust = 62.5 + acoust_offset + float(rng.normal(0.0, 1.8))
            oil = 46.0 + oil_offset - (0.008 * cycle) + float(rng.normal(0.0, 0.7))

            if not is_healthy_run and cycle >= onset_cycle:
                denom = max(1, (n_cycles - 1) - onset_cycle)
                progress = min(1.0, (cycle - onset_cycle) / denom)
                sev = progress ** 1.35

                if archetype == "bearing_wear":
                    vib += sev * float(rng.uniform(4.2, 6.8))
                    acoust += sev * float(rng.uniform(16.0, 25.0))
                    temp += sev * float(rng.uniform(16.0, 26.0))
                    curr += sev * float(rng.uniform(6.0, 11.0))
                    rpm -= sev * float(rng.uniform(45.0, 95.0))
                    oil -= sev * float(rng.uniform(6.0, 11.0))
                elif archetype == "hydraulic_leak":
                    press -= sev * float(rng.uniform(16.0, 28.0))
                    oil -= sev * float(rng.uniform(9.0, 15.0))
                    temp += sev * float(rng.uniform(12.0, 22.0))
                    vib += sev * float(rng.uniform(2.0, 4.0))
                    curr += sev * float(rng.uniform(4.0, 8.5))
                    acoust += sev * float(rng.uniform(10.0, 17.0))
                else:  # thermal_overload
                    temp += sev * float(rng.uniform(22.0, 35.0))
                    curr += sev * float(rng.uniform(9.0, 16.0))
                    oil -= sev * float(rng.uniform(10.0, 16.0))
                    vib += sev * float(rng.uniform(2.6, 4.8))
                    press += sev * float(rng.uniform(10.0, 19.0))
                    rpm -= sev * float(rng.uniform(65.0, 130.0))
                    acoust += sev * float(rng.uniform(11.0, 20.0))

            label = 1 if (not is_healthy_run and (n_cycles - 1 - cycle) <= 24) else 0

            record: dict[str, object] = {
                "run_id": run_id,
                "machine_id": machine_id,
                "cycle": cycle,
                "temperature_c": round(max(10.0, temp), 3),
                "vibration_mm_s": round(max(0.1, vib), 3),
                "pressure_bar": round(max(20.0, press), 3),
                "rpm": round(max(300.0, rpm), 2),
                "current_amps": round(max(2.0, curr), 3),
                "acoustic_db": round(max(30.0, acoust), 3),
                "oil_viscosity_cst": round(max(12.0, oil), 3),
                "failure_within_24h": label,
            }

            # Inject realistic random missing sensor packets
            for col in SENSOR_COLUMNS:
                if rng.random() < missing_rate:
                    record[col] = np.nan

            rows.append(record)

    return pd.DataFrame(rows)


def main() -> None:
    output_path = ROOT_DIR / "data" / "historical_telemetry.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_historical_telemetry()
    df.to_csv(output_path, index=False)

    pos_rate = float(df["failure_within_24h"].mean()) * 100.0
    print(f"Generated {len(df)} telemetry rows across {df['run_id'].nunique()} runs -> {output_path}")
    print(f"Positive failure_within_24h rate: {pos_rate:.2f}%")
    print(f"Baseline sensor metadata keys: {list(SENSOR_METADATA.keys())}")


if __name__ == "__main__":
    main()
