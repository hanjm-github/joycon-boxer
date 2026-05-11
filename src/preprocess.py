"""Convert raw Joy-Con sensor CSV files into model-ready feature rows."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ModuleNotFoundError:  # Dependencies are checked again in main().
    np = None
    pd = None


RAW_REQUIRED_COLUMNS = [
    "session_id",
    "sample_index",
    "label",
    "timestamp",
    "hand",
    "acc_x",
    "acc_y",
    "acc_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
]

SENSOR_COLUMNS = [
    "acc_x",
    "acc_y",
    "acc_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
]

DERIVED_COLUMNS = ["acc_magnitude", "gyro_magnitude"]
TIME_SERIES_CHANNELS = SENSOR_COLUMNS
FEATURE_INPUT_COLUMNS = [*SENSOR_COLUMNS, *DERIVED_COLUMNS]
GROUP_COLUMNS = ["session_id", "sample_index", "label"]
METADATA_COLUMNS = ["session_id", "sample_index", "label", "hand"]
FEATURE_STATS = ["mean", "std", "min", "max", "range", "energy", "peak_count"]


class PreprocessError(RuntimeError):
    """Raised when raw data cannot be converted into features."""


@dataclass(frozen=True)
class TimeSeriesDataset:
    """Fixed-length tensor dataset for sequence models."""

    X: "np.ndarray"
    y: "np.ndarray"
    sessions: "np.ndarray"
    sample_indices: "np.ndarray"
    labels: list[str]
    channels: list[str]
    timesteps: int
    row_count: int


def preprocess_raw_data(
    input_path: str | Path = "data/raw",
    output_path: str | Path = "data/processed/features.csv",
    smooth_window: int = 1,
    min_rows: int = 2,
    verbose: bool = False,
) -> "pd.DataFrame":
    """Read raw CSV files, extract features, write a processed feature CSV."""

    _require_dependencies()
    if smooth_window <= 0:
        raise ValueError("smooth_window must be greater than 0.")
    if min_rows <= 0:
        raise ValueError("min_rows must be greater than 0.")

    raw, raw_file_count, skipped_paths = _load_raw_frames_with_stats(input_path, allow_skip=True)
    cleaned = clean_raw_frame(raw, smooth_window=smooth_window)
    features = extract_feature_frame(cleaned, min_rows=min_rows)

    if features.empty:
        raise PreprocessError(
            f"No feature rows were created. Try lowering --min-rows below {min_rows} "
            "or collect longer samples."
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output, index=False)

    if verbose:
        print(f"Loaded {raw_file_count} compatible raw CSV file(s).")
        if skipped_paths:
            print(f"Skipped {len(skipped_paths)} incompatible CSV file(s):")
            for skipped in skipped_paths:
                print(f"  - {skipped}")
        print(f"Clean rows: {len(cleaned)}")
        print(f"Feature rows: {len(features)}")
        print(f"Labels: {features['label'].value_counts().to_dict()}")
        print(f"Wrote {output}")

    return features


def build_time_series_dataset(
    input_path: str | Path = "data/raw",
    timesteps: int = 60,
    channels: Sequence[str] | None = None,
    min_rows: int = 2,
    smooth_window: int = 1,
) -> TimeSeriesDataset:
    """Build a fixed-length time-series tensor from raw Joy-Con CSV files."""

    _require_dependencies()
    if timesteps <= 1:
        raise ValueError("timesteps must be greater than 1.")
    if min_rows <= 0:
        raise ValueError("min_rows must be greater than 0.")
    if smooth_window <= 0:
        raise ValueError("smooth_window must be greater than 0.")

    selected_channels = list(channels or TIME_SERIES_CHANNELS)
    allowed_channels = {*SENSOR_COLUMNS, *DERIVED_COLUMNS}
    invalid_channels = [channel for channel in selected_channels if channel not in allowed_channels]
    if invalid_channels:
        raise ValueError(f"invalid time-series channel(s): {', '.join(invalid_channels)}")

    raw = _load_raw_frames(input_path, allow_skip=True)
    cleaned = clean_raw_frame(raw, smooth_window=smooth_window)

    tensors: list["np.ndarray"] = []
    labels: list[str] = []
    sessions: list[str] = []
    sample_indices: list[int] = []

    for (session_id, sample_index, label), group in cleaned.groupby(GROUP_COLUMNS, sort=False):
        group = group.sort_values("timestamp")
        if len(group) < min_rows:
            continue

        tensors.append(_resample_group(group, selected_channels, timesteps))
        labels.append(str(label))
        sessions.append(str(session_id))
        sample_indices.append(int(sample_index))

    if not tensors:
        raise PreprocessError(
            "No time-series samples were created. Collect longer samples or lower --min-rows."
        )

    return TimeSeriesDataset(
        X=np.stack(tensors).astype("float32"),
        y=np.asarray(labels),
        sessions=np.asarray(sessions),
        sample_indices=np.asarray(sample_indices),
        labels=sorted(set(labels)),
        channels=selected_channels,
        timesteps=timesteps,
        row_count=int(len(cleaned)),
    )


def build_time_series_tensor_from_frame(
    raw: "pd.DataFrame",
    timesteps: int,
    channels: Sequence[str],
    min_rows: int = 2,
    smooth_window: int = 1,
) -> "np.ndarray":
    """Build one fixed-length tensor from an in-memory raw sensor frame."""

    _require_dependencies()
    if timesteps <= 1:
        raise ValueError("timesteps must be greater than 1.")
    if min_rows <= 0:
        raise ValueError("min_rows must be greater than 0.")

    cleaned = clean_raw_frame(raw, smooth_window=smooth_window)
    tensors = []
    for _, group in cleaned.groupby(GROUP_COLUMNS, sort=False):
        group = group.sort_values("timestamp")
        if len(group) >= min_rows:
            tensors.append(_resample_group(group, channels, timesteps))

    if not tensors:
        raise PreprocessError("Raw frame did not contain enough valid rows for a tensor.")

    return np.stack(tensors).astype("float32")


def clean_raw_frame(raw: "pd.DataFrame", smooth_window: int = 1) -> "pd.DataFrame":
    """Clean raw sensor rows and add magnitude columns."""

    _require_dependencies()
    missing = _missing_columns(raw)
    if missing:
        raise PreprocessError(f"raw data is missing required columns: {', '.join(missing)}")

    frame = raw[RAW_REQUIRED_COLUMNS].copy()
    frame = frame.dropna(subset=["session_id", "label", "hand"])
    for column in ["session_id", "label", "hand"]:
        frame[column] = frame[column].astype(str).str.strip()
    frame = frame[
        (frame["session_id"] != "")
        & (frame["label"] != "")
        & (frame["hand"] != "")
    ]

    for column in ["sample_index", "timestamp", *SENSOR_COLUMNS]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.dropna(subset=["session_id", "sample_index", "label", "timestamp", *SENSOR_COLUMNS])
    frame["sample_index"] = frame["sample_index"].astype(int)
    frame = frame.sort_values([*GROUP_COLUMNS, "timestamp"]).reset_index(drop=True)

    if smooth_window > 1 and not frame.empty:
        frame[SENSOR_COLUMNS] = frame.groupby(GROUP_COLUMNS, group_keys=False)[
            SENSOR_COLUMNS
        ].transform(
            lambda group: group.rolling(
                window=smooth_window, center=True, min_periods=1
            ).mean()
        )

    frame["acc_magnitude"] = np.sqrt(
        frame["acc_x"] ** 2 + frame["acc_y"] ** 2 + frame["acc_z"] ** 2
    )
    frame["gyro_magnitude"] = np.sqrt(
        frame["gyro_x"] ** 2 + frame["gyro_y"] ** 2 + frame["gyro_z"] ** 2
    )
    return frame


def extract_feature_frame(raw: "pd.DataFrame", min_rows: int = 2) -> "pd.DataFrame":
    """Build one feature row per session_id/sample_index/label group."""

    _require_dependencies()
    feature_rows: list[dict[str, object]] = []

    for (session_id, sample_index, label), group in raw.groupby(GROUP_COLUMNS, sort=False):
        group = group.sort_values("timestamp")
        if len(group) < min_rows:
            continue

        row: dict[str, object] = {
            "session_id": session_id,
            "sample_index": int(sample_index),
            "label": label,
            "hand": _format_hand_value(group["hand"]),
            "duration": float(group["timestamp"].max() - group["timestamp"].min()),
            "row_count": int(len(group)),
        }

        for column in FEATURE_INPUT_COLUMNS:
            values = group[column].to_numpy(dtype=float)
            row.update(_feature_stats(column, values))

        feature_rows.append(row)

    if not feature_rows:
        return pd.DataFrame(columns=[*METADATA_COLUMNS, "duration", "row_count"])

    features = pd.DataFrame(feature_rows)
    ordered_columns = [
        *METADATA_COLUMNS,
        "duration",
        "row_count",
        *[
            f"{column}_{stat}"
            for column in FEATURE_INPUT_COLUMNS
            for stat in FEATURE_STATS
        ],
    ]
    return features[ordered_columns]


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        features = preprocess_raw_data(
            input_path=args.input,
            output_path=args.output,
            smooth_window=args.smooth_window,
            min_rows=args.min_rows,
            verbose=args.verbose,
        )
    except (PreprocessError, ValueError, FileNotFoundError) as exc:
        print(f"preprocess error: {exc}", file=sys.stderr)
        return 2
    except ModuleNotFoundError as exc:
        print(f"preprocess error: missing dependency {exc.name!r}", file=sys.stderr)
        print("Install dependencies with `python -m pip install -r requirements.txt`.", file=sys.stderr)
        return 2

    print(f"Wrote {len(features)} feature rows to {Path(args.output)}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess raw Joy-Con CSV files into RandomForest feature rows."
    )
    parser.add_argument(
        "--input",
        default="data/raw",
        help="Input raw CSV file or directory. Defaults to data/raw.",
    )
    parser.add_argument(
        "--output",
        default="data/processed/features.csv",
        help="Output feature CSV path. Defaults to data/processed/features.csv.",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=1,
        help="Optional centered rolling mean window in rows. 1 disables smoothing.",
    )
    parser.add_argument(
        "--min-rows",
        type=int,
        default=2,
        help="Minimum sensor rows required for one motion sample. Defaults to 2.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print loaded files, skipped files, and label counts.",
    )
    return parser


def _feature_stats(prefix: str, values: "np.ndarray") -> dict[str, float]:
    value_range = float(np.max(values) - np.min(values))
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values, ddof=0)),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_range": value_range,
        f"{prefix}_energy": float(np.mean(values**2)),
        f"{prefix}_peak_count": float(_peak_count(values)),
    }


def _peak_count(values: "np.ndarray") -> int:
    if len(values) < 3:
        return 0

    magnitudes = np.abs(values)
    threshold = float(np.mean(magnitudes) + np.std(magnitudes, ddof=0))
    peaks = 0
    for index in range(1, len(magnitudes) - 1):
        if (
            magnitudes[index] > threshold
            and magnitudes[index] > magnitudes[index - 1]
            and magnitudes[index] >= magnitudes[index + 1]
        ):
            peaks += 1
    return peaks


def _format_hand_value(hand_series: "pd.Series") -> str:
    hands = sorted(str(hand) for hand in hand_series.dropna().unique())
    return "+".join(hands) if hands else ""


def _resample_group(
    group: "pd.DataFrame",
    channels: Sequence[str],
    timesteps: int,
) -> "np.ndarray":
    timestamps = group["timestamp"].to_numpy(dtype=float)
    values = group[list(channels)].to_numpy(dtype=float)

    if len(timestamps) == 1 or timestamps[-1] <= timestamps[0]:
        source_positions = np.linspace(0.0, 1.0, len(timestamps))
    else:
        source_positions = (timestamps - timestamps[0]) / (timestamps[-1] - timestamps[0])

    unique_positions, unique_indices = np.unique(source_positions, return_index=True)
    unique_values = values[unique_indices]
    target_positions = np.linspace(0.0, 1.0, timesteps)
    resampled = np.empty((timesteps, len(channels)), dtype="float32")

    for channel_index in range(len(channels)):
        resampled[:, channel_index] = np.interp(
            target_positions,
            unique_positions,
            unique_values[:, channel_index],
        )

    return resampled


def _resolve_input_paths(input_path: str | Path) -> list[Path]:
    path = Path(input_path)
    if path.is_file():
        return [path]
    if path.is_dir():
        csv_paths = sorted(path.glob("*.csv"))
        if not csv_paths:
            raise FileNotFoundError(f"No CSV files found in {path}.")
        return csv_paths
    raise FileNotFoundError(f"Input path does not exist: {path}")


def _load_raw_frames(
    input_path: str | Path,
    allow_skip: bool = True,
) -> "pd.DataFrame":
    raw, _, _ = _load_raw_frames_with_stats(input_path, allow_skip=allow_skip)
    return raw


def _load_raw_frames_with_stats(
    input_path: str | Path,
    allow_skip: bool = True,
) -> tuple["pd.DataFrame", int, list[Path]]:
    csv_paths = _resolve_input_paths(input_path)
    raw_frames = []
    skipped_paths: list[Path] = []

    for csv_path in csv_paths:
        frame = pd.read_csv(csv_path)
        if not _has_required_columns(frame):
            if Path(input_path).is_file() or not allow_skip:
                missing = _missing_columns(frame)
                raise PreprocessError(
                    f"{csv_path} is missing required columns: {', '.join(missing)}"
                )
            skipped_paths.append(csv_path)
            continue
        frame = frame[RAW_REQUIRED_COLUMNS].copy()
        frame["source_file"] = str(csv_path)
        raw_frames.append(frame)

    if not raw_frames:
        raise PreprocessError(
            f"No compatible raw CSV files found in {Path(input_path)}. "
            "Expected columns: " + ", ".join(RAW_REQUIRED_COLUMNS)
        )

    return pd.concat(raw_frames, ignore_index=True), len(raw_frames), skipped_paths


def _has_required_columns(frame: "pd.DataFrame") -> bool:
    return not _missing_columns(frame)


def _missing_columns(frame: "pd.DataFrame") -> list[str]:
    return [column for column in RAW_REQUIRED_COLUMNS if column not in frame.columns]


def _require_dependencies() -> None:
    if np is None or pd is None:
        raise ModuleNotFoundError(
            "numpy/pandas",
            name="numpy or pandas",
        )


if __name__ == "__main__":
    raise SystemExit(main())
