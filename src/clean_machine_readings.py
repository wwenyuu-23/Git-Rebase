"""
Machine Maintenance Prediction - Data Cleaning
------------------------------------------------
This module:
1. Loads the original machine readings CSV.
2. Inspects the dataset and records data-quality findings.
3. Adds a temperature-missing indicator BEFORE imputing temperature.
4. Imputes missing temperature with each machine's median temperature.
5. Preserves the original vibration field and creates vibration_abs = ABS(vibration).
6. Does NOT remove high absolute vibration values or other statistical outliers.
7. Parses timestamps and validates categorical/target values.
8. Saves a separate cleaned CSV and a text cleaning report.

Run as a script:
    python src/clean_machine_readings.py   (from the repo root)

Or reuse the functions:
    from src.clean_machine_readings import clean_readings, run_cleaning

The original CSV is never overwritten. The notebooks run this file by its path,
so it must not import other project modules.
"""

from pathlib import Path

import pandas as pd

# The script lives in <repo>/src/. The original CSV is read from
# <repo>/data/ and output files are also saved in <repo>/data/.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
INPUT_FILE = DATA_DIR / "proj_machine_readings.csv"
OUTPUT_FILE = DATA_DIR / "cleaned_machine_readings.csv"
REPORT_FILE = DATA_DIR / "data_cleaning_output.txt"

# Raw timestamps are day-first (e.g. 15/1/2025 19:33). Without an explicit
# format pandas guesses month-first, which turns day > 12 into NaT and
# silently swaps day/month for the rest.
TIMESTAMP_FORMAT = "%d/%m/%Y %H:%M"

EXPECTED_COLUMNS = [
    "timestamp", "machine_id", "temperature", "vibration",
    "humidity", "pressure", "energy_consumption",
    "machine_status", "anomaly_flag",
    "predicted_remaining_life", "failure_type",
    "downtime_risk", "maintenance_required",
]

# Categories described in the project problem statement.
EXPECTED_VALUES = {
    "machine_status": {0, 1, 2},
    "anomaly_flag": {0, 1},
    "failure_type": {
        "Normal", "Vibration Issue", "Overheating",
        "Pressure Drop", "Electrical Fault",
    },
    "maintenance_required": {0, 1},
}

NUMERIC_SENSOR_COLUMNS = [
    "temperature", "vibration", "vibration_abs",
    "humidity", "pressure", "energy_consumption",
]


# ------------------------------------------------------------
# Cleaning steps: each takes a DataFrame and changes nothing in it
# ------------------------------------------------------------

def check_expected_columns(df):
    """Raise ValueError if a column the project needs is missing."""
    missing_columns = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Expected columns missing from CSV: {missing_columns}")


def add_temperature_missing(df):
    """Add temperature_missing (1 = reading was missing). Must run BEFORE imputation."""
    return df.assign(temperature_missing=df["temperature"].isna().astype("int8"))


def machine_median_temperature(df):
    """Return temperature with gaps filled by the same machine's median.

    Values stay missing for a machine that has no temperature readings at all.
    """
    return df.groupby("machine_id")["temperature"].transform(
        lambda machine_values: machine_values.fillna(machine_values.median())
    )


def impute_temperature(df):
    """Fill missing temperatures with machine medians, then the overall median as a fallback."""
    temperature = machine_median_temperature(df)
    return df.assign(temperature=temperature.fillna(temperature.median()))


def add_vibration_abs(df):
    """Add vibration_abs = |vibration|, keeping the original signed column."""
    return df.assign(vibration_abs=df["vibration"].abs())


def parse_timestamps(df):
    """Convert day-first timestamp strings to datetimes; invalid ones become NaT, not dropped."""
    return df.assign(
        timestamp=pd.to_datetime(df["timestamp"], format=TIMESTAMP_FORMAT, errors="coerce")
    )


def clean_readings(df):
    """Return a cleaned copy of the raw machine readings.

    The input DataFrame is not modified. No outliers or rows with invalid
    timestamps are removed; only exact duplicate rows are dropped.
    """
    check_expected_columns(df)
    cleaned = add_temperature_missing(df)
    cleaned = impute_temperature(cleaned)
    cleaned = add_vibration_abs(cleaned)
    cleaned = cleaned.drop_duplicates()
    return parse_timestamps(cleaned)


# ------------------------------------------------------------
# Report sections: each returns lines of text
# ------------------------------------------------------------

def _report_load(raw, input_name):
    """Step 1: shape, columns and first rows of the raw data."""
    rule = "=" * 72
    return [
        rule,
        "MACHINE MAINTENANCE DATA CLEANING REPORT",
        rule,
        "\nSTEP 1 - LOAD DATASET",
        f"Input file: {input_name}",
        f"Dataset shape (rows, columns): {raw.shape}",
        f"Column names: {raw.columns.tolist()}",
        "\nFirst five rows:",
        raw.head().to_string(index=False),
        "\nOriginal data types:",
        raw.dtypes.to_string(),
    ]


def _report_missing_values(raw):
    """Step 2: missing values before cleaning."""
    missing = raw.isna().sum()
    summary = pd.DataFrame({
        "missing_count": missing,
        "missing_percent": (missing / len(raw) * 100).round(2),
    })
    return ["\nSTEP 2 - MISSING VALUE INSPECTION (BEFORE CLEANING)", summary.to_string()]


def _report_temperature(raw, cleaned):
    """Steps 3 and 4: missing-temperature indicator and imputation."""
    missing_count = int(raw["temperature"].isna().sum())
    indicator = add_temperature_missing(raw)["temperature_missing"]
    lines = [
        "\nSTEP 3 - TEMPERATURE MISSING INDICATOR",
        f"temperature_missing = 1 for {missing_count:,} "
        "originally missing temperature readings.",
        f"Indicator counts:\n{indicator.value_counts().sort_index().to_string()}",
    ]
    if machine_median_temperature(raw).isna().any():
        lines.append(
            "\nFallback applied: remaining missing temperatures were filled "
            "with the overall median because their machine had no usable "
            "temperature values."
        )
    return lines + [
        "\nSTEP 4 - TEMPERATURE IMPUTATION",
        f"Missing temperatures before imputation: {missing_count:,}",
        f"Missing temperatures after imputation: {int(cleaned['temperature'].isna().sum()):,}",
        "Temperature was imputed using machine-specific medians.",
        "The temperature_missing indicator was retained to identify "
        "originally missing readings.",
    ]


def _report_vibration(raw):
    """Step 5: vibration handling and its link with failure_type."""
    by_failure = add_vibration_abs(raw).groupby(
        "failure_type", observed=False
    )["vibration_abs"].agg(["count", "median", "mean", "max"])
    return [
        "\nSTEP 5 - VIBRATION HANDLING",
        "Original 'vibration' column has been retained unchanged.",
        "Created 'vibration_abs' = ABS(vibration).",
        f"Negative values in original vibration: {(raw['vibration'] < 0).sum():,}",
        "No vibration readings were removed or replaced merely because "
        "they were negative or statistically extreme.",
        "Vibration is treated as a questionable sensor: its relationship "
        "with the 'Vibration Issue' failure_type should be interpreted "
        "cautiously because the observed relationship is weak/almost absent.",
        "\nAbsolute vibration summary by failure_type (diagnostic only):",
        by_failure.to_string(),
    ]


def _report_duplicates(raw):
    """Step 6: exact duplicates (removed) and repeated machine + time rows (only reported)."""
    exact = int(raw.duplicated().sum())
    repeated = int(raw.duplicated(subset=["machine_id", "timestamp"]).sum())
    return [
        "\nSTEP 6 - DUPLICATE CHECKS",
        f"Exact duplicate rows found: {exact:,}",
        "Repeated machine_id + timestamp rows (reported, not automatically removed): "
        f"{repeated:,}",
        f"Removed {exact:,} exact duplicate rows." if exact > 0
        else "No exact duplicate rows needed to be removed.",
    ]


def _report_timestamps(cleaned):
    """Step 7: timestamps that could not be parsed."""
    invalid = int(cleaned["timestamp"].isna().sum())
    lines = [
        "\nSTEP 7 - TIMESTAMP CONVERSION",
        "Converted timestamp to pandas datetime.",
        f"Invalid/missing timestamps after conversion: {invalid:,}",
    ]
    if invalid > 0:
        lines.append(
            "Attention: invalid timestamps were found. They were not automatically deleted."
        )
    return lines


def _report_categories(cleaned):
    """Step 8: unexpected category values and the target distribution."""
    lines = ["\nSTEP 8 - CATEGORY AND TARGET VALIDATION"]
    for column, allowed_values in EXPECTED_VALUES.items():
        observed = set(cleaned[column].dropna().unique())
        lines.append(
            f"{column}: observed={sorted(observed, key=str)}; "
            f"unexpected={sorted(observed - allowed_values, key=str)}"
        )

    target = cleaned["maintenance_required"]
    percentages = target.value_counts(normalize=True, dropna=False).sort_index() * 100
    summary = pd.DataFrame({
        "count": target.value_counts(dropna=False).sort_index(),
        "percentage": percentages.round(2),
    })
    return lines + ["\nTarget distribution:", summary.to_string()]


def outlier_summary(cleaned):
    """IQR fences and the number of readings outside them, per sensor (diagnostic only)."""
    rows = []
    for column in NUMERIC_SENSOR_COLUMNS:
        values = cleaned[column].dropna()
        if values.empty:
            continue
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        lower_fence, upper_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append({
            "column": column,
            "min": values.min(),
            "max": values.max(),
            "IQR_lower_fence": lower_fence,
            "IQR_upper_fence": upper_fence,
            "outside_IQR_fences": int(((values < lower_fence) | (values > upper_fence)).sum()),
        })
    return pd.DataFrame(rows).set_index("column")


def _report_outliers(cleaned):
    """Step 9: outliers are reported only, because high values may be genuine fault signals."""
    return [
        "\nSTEP 9 - OUTLIER INSPECTION (NO AUTOMATIC REMOVAL)",
        outlier_summary(cleaned).round(3).to_string(),
        "No high absolute values were removed, capped, or changed merely "
        "because they were statistical outliers.",
    ]


def _report_final_validation(cleaned):
    """Step 10: final shape, missing values and duplicates."""
    return [
        "\nSTEP 10 - FINAL VALIDATION",
        f"Final dataset shape: {cleaned.shape}",
        "\nFinal missing-value counts:",
        cleaned.isna().sum().to_string(),
        f"\nFinal exact duplicate count: {cleaned.duplicated().sum():,}",
        f"temperature_missing indicator total: {int(cleaned['temperature_missing'].sum()):,}",
        f"vibration_abs missing count: {int(cleaned['vibration_abs'].isna().sum()):,}",
    ]


def _report_saved(cleaned, output_name):
    """Step 11: the saved file and notes for the modelling stage."""
    return [
        "\nSTEP 11 - SAVE OUTPUT",
        f"Cleaned dataset saved to: {output_name}",
        f"Cleaned dataset rows: {len(cleaned):,}",
        f"Cleaned dataset columns: {len(cleaned.columns):,}",
        "\nIMPORTANT MODELLING NOTES",
        "1. Do not use post-event or target-derived columns as predictors "
        "without checking when they become available; they may cause data leakage.",
        "2. Keep the original vibration field and vibration_abs separate. "
        "Assess their usefulness during EDA/model validation.",
        "3. Fit any future train/test preprocessing (including imputation, "
        "scaling, encoding and resampling) using training data only.",
        "4. This cleaning script does not balance the target classes and "
        "does not remove statistical outliers.",
    ]


def build_report(raw, cleaned, input_name, output_name):
    """Return the full cleaning report as a list of text lines."""
    return [
        *_report_load(raw, input_name),
        *_report_missing_values(raw),
        *_report_temperature(raw, cleaned),
        *_report_vibration(raw),
        *_report_duplicates(raw),
        *_report_timestamps(cleaned),
        *_report_categories(cleaned),
        *_report_outliers(cleaned),
        *_report_final_validation(cleaned),
        *_report_saved(cleaned, output_name),
    ]


# ------------------------------------------------------------
# Running the stage
# ------------------------------------------------------------

def run_cleaning(input_path=INPUT_FILE, output_path=OUTPUT_FILE, report_path=REPORT_FILE):
    """Read the raw CSV, save the cleaned CSV and text report, and return the cleaned data."""
    input_path, output_path, report_path = Path(input_path), Path(output_path), Path(report_path)
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}\n"
            "Place proj_machine_readings.csv in the repo's data/ folder."
        )
    if input_path.resolve() in (output_path.resolve(), report_path.resolve()):
        raise ValueError("The original CSV must not be overwritten: choose another output path.")

    raw = pd.read_csv(input_path)
    cleaned = clean_readings(raw)
    cleaned.to_csv(output_path, index=False)

    report = "\n".join(build_report(raw, cleaned, input_path.name, output_path.name))
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nFull run output saved to: {report_path.name}")
    return cleaned


if __name__ == "__main__":
    run_cleaning()
