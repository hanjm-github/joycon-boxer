"""Evaluate models with a train/test split made from raw Joy-Con CSVs."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ModuleNotFoundError:
    np = None
    pd = None

try:
    from .preprocess import (
        GROUP_COLUMNS,
        RAW_REQUIRED_COLUMNS,
        TIME_SERIES_CHANNELS,
        PreprocessError,
        _load_raw_frames_with_stats,
        build_time_series_dataset,
        clean_raw_frame,
        extract_feature_frame,
    )
    from .train_model import (
        TrainModelError,
        _build_cnn_network,
        _build_tabular_pipeline,
        _evaluate_predictions,
        _load_keras,
        _normalize_tensor,
        _prepare_feature_frame,
        _print_training_report,
        _require_sklearn_dependencies,
        _random_split_indices,
        _split_indices,
        _validate_common_args,
    )
except ImportError:  # Allows `python src/evaluate_raw.py ...`.
    from preprocess import (
        GROUP_COLUMNS,
        RAW_REQUIRED_COLUMNS,
        TIME_SERIES_CHANNELS,
        PreprocessError,
        _load_raw_frames_with_stats,
        build_time_series_dataset,
        clean_raw_frame,
        extract_feature_frame,
    )
    from train_model import (
        TrainModelError,
        _build_cnn_network,
        _build_tabular_pipeline,
        _evaluate_predictions,
        _load_keras,
        _normalize_tensor,
        _prepare_feature_frame,
        _print_training_report,
        _require_sklearn_dependencies,
        _random_split_indices,
        _split_indices,
        _validate_common_args,
    )


MODEL_TYPES = {"randomforest", "svm", "cnn"}


class RawEvaluationError(RuntimeError):
    """Raised when raw train/test evaluation cannot be completed."""


def evaluate_raw_split(
    model_type: str = "randomforest",
    raw_input: str | Path = "data/raw",
    test_size: float = 0.25,
    random_state: int = 42,
    n_estimators: int = 300,
    timesteps: int = 60,
    channels: Sequence[str] | None = None,
    min_rows: int = 2,
    smooth_window: int = 1,
    epochs: int = 20,
    batch_size: int = 16,
    metrics_out: str | Path | None = None,
    train_raw_out: str | Path | None = None,
    test_raw_out: str | Path | None = None,
    verbose: bool = False,
) -> dict[str, object]:
    """Split raw samples into train/test, train a model, and print metrics."""

    _require_dependencies()
    normalized_type = _normalize_model_type(model_type)
    _validate_common_args(test_size=test_size)
    if n_estimators <= 0:
        raise ValueError("n_estimators must be greater than 0.")
    if min_rows <= 0:
        raise ValueError("min_rows must be greater than 0.")
    if smooth_window <= 0:
        raise ValueError("smooth_window must be greater than 0.")
    if normalized_type == "cnn":
        return evaluate_raw_cnn_split(
            raw_input=raw_input,
            test_size=test_size,
            random_state=random_state,
            timesteps=timesteps,
            channels=channels,
            min_rows=min_rows,
            smooth_window=smooth_window,
            epochs=epochs,
            batch_size=batch_size,
            metrics_out=metrics_out,
            train_raw_out=train_raw_out,
            test_raw_out=test_raw_out,
            verbose=verbose,
        )

    raw, raw_file_count, skipped_paths = _load_raw_frames_with_stats(raw_input, allow_skip=True)
    cleaned = clean_raw_frame(raw, smooth_window=smooth_window)
    features = extract_feature_frame(cleaned, min_rows=min_rows)
    if features.empty:
        raise RawEvaluationError(
            f"No feature rows were created. Try lowering --min-rows below {min_rows} "
            "or collect longer samples."
        )

    prepared = _prepare_feature_frame(features)
    X = prepared["X"]
    y = prepared["y"]
    sessions = prepared["sessions"]
    feature_columns = prepared["feature_columns"]
    labels = sorted(y.unique())

    split, split_note = _choose_evaluation_split(
        y=y,
        sessions=sessions,
        labels=labels,
        test_size=test_size,
        random_state=random_state,
    )
    train_index = split["train_index"]
    test_index = split["test_index"]

    pipeline = _build_tabular_pipeline(normalized_type, n_estimators, random_state)
    pipeline.fit(X.iloc[train_index], y.iloc[train_index])

    y_test = y.iloc[test_index]
    y_pred = pipeline.predict(X.iloc[test_index])
    metrics = _evaluate_predictions(y_test, y_pred, labels)

    train_features = features.iloc[train_index]
    test_features = features.iloc[test_index]
    train_raw = _select_raw_rows_for_features(cleaned, train_features)
    test_raw = _select_raw_rows_for_features(cleaned, test_features)

    metadata = _build_metadata(
        model_type=normalized_type,
        raw_input=raw_input,
        raw_file_count=raw_file_count,
        skipped_paths=skipped_paths,
        raw_row_count=len(raw),
        clean_row_count=len(cleaned),
        feature_row_count=len(features),
        feature_columns=feature_columns,
        labels=labels,
        y=y,
        split=split,
        split_note=split_note,
        test_size=test_size,
        random_state=random_state,
        n_estimators=n_estimators,
        min_rows=min_rows,
        smooth_window=smooth_window,
        train_raw_rows=len(train_raw),
        test_raw_rows=len(test_raw),
        metrics_metadata=metrics["metadata"],
    )

    if train_raw_out is not None:
        _write_frame(train_raw, train_raw_out, "train raw")
        metadata["train_raw_out"] = str(train_raw_out)
    if test_raw_out is not None:
        _write_frame(test_raw, test_raw_out, "test raw")
        metadata["test_raw_out"] = str(test_raw_out)
    if metrics_out is not None:
        _write_json(metadata, metrics_out)

    if verbose:
        print(f"Loaded {raw_file_count} compatible raw CSV file(s).")
        if skipped_paths:
            print(f"Skipped {len(skipped_paths)} incompatible CSV file(s):")
            for skipped in skipped_paths:
                print(f"  - {skipped}")
        print(f"Clean rows: {len(cleaned)}")
        print(f"Feature rows: {len(features)}")

    print("Raw train/test evaluation")
    if split_note:
        print(f"Split note: {split_note}")
    _print_training_report(metadata, metrics["report_text"], labels, metrics["matrix"])
    print(f"Raw rows: train={len(train_raw)} test={len(test_raw)}")
    if metrics_out is not None:
        print(f"Saved metrics to {Path(metrics_out)}")
    return metadata


def evaluate_raw_cnn_split(
    raw_input: str | Path = "data/raw",
    test_size: float = 0.25,
    random_state: int = 42,
    timesteps: int = 60,
    channels: Sequence[str] | None = None,
    min_rows: int = 2,
    smooth_window: int = 1,
    epochs: int = 20,
    batch_size: int = 16,
    metrics_out: str | Path | None = None,
    train_raw_out: str | Path | None = None,
    test_raw_out: str | Path | None = None,
    verbose: bool = False,
) -> dict[str, object]:
    """Split raw samples into train/test and evaluate the optional 1D CNN."""

    if timesteps <= 1:
        raise ValueError("timesteps must be greater than 1.")
    if epochs <= 0:
        raise ValueError("epochs must be greater than 0.")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")

    keras, tf = _load_keras()
    raw, raw_file_count, skipped_paths = _load_raw_frames_with_stats(raw_input, allow_skip=True)
    cleaned = clean_raw_frame(raw, smooth_window=smooth_window)
    dataset = build_time_series_dataset(
        input_path=raw_input,
        timesteps=timesteps,
        channels=channels or TIME_SERIES_CHANNELS,
        min_rows=min_rows,
        smooth_window=smooth_window,
    )
    if len(dataset.labels) < 2:
        raise TrainModelError("At least two labels are required to train a CNN.")
    if len(dataset.y) < 4:
        raise TrainModelError("At least four samples are required for a train/test split.")

    y_series = pd.Series(dataset.y)
    session_series = pd.Series(dataset.sessions)
    split, split_note = _choose_evaluation_split(
        y=y_series,
        sessions=session_series,
        labels=dataset.labels,
        test_size=test_size,
        random_state=random_state,
    )
    train_index = split["train_index"]
    test_index = split["test_index"]

    label_to_index = {label: index for index, label in enumerate(dataset.labels)}
    y_encoded = np.asarray([label_to_index[label] for label in dataset.y], dtype="int64")

    X_train = dataset.X[train_index]
    X_test = dataset.X[test_index]
    y_train = y_encoded[train_index]
    y_test = y_encoded[test_index]

    channel_mean = X_train.mean(axis=(0, 1))
    channel_std = X_train.std(axis=(0, 1))
    channel_std[channel_std == 0] = 1.0
    X_train = _normalize_tensor(X_train, channel_mean, channel_std)
    X_test = _normalize_tensor(X_test, channel_mean, channel_std)

    tf.keras.utils.set_random_seed(random_state)
    model = _build_cnn_network(
        keras=keras,
        timesteps=dataset.timesteps,
        channel_count=len(dataset.channels),
        class_count=len(dataset.labels),
    )
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )

    probabilities = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)
    label_y_test = [dataset.labels[index] for index in y_test]
    label_y_pred = [dataset.labels[index] for index in y_pred]
    metrics = _evaluate_predictions(pd.Series(label_y_test), label_y_pred, dataset.labels)

    train_keys = _dataset_keys(dataset, train_index)
    test_keys = _dataset_keys(dataset, test_index)
    train_raw = _select_raw_rows_for_keys(cleaned, train_keys)
    test_raw = _select_raw_rows_for_keys(cleaned, test_keys)

    metadata = _build_cnn_metadata(
        raw_input=raw_input,
        raw_file_count=raw_file_count,
        skipped_paths=skipped_paths,
        raw_row_count=len(raw),
        clean_row_count=len(cleaned),
        dataset=dataset,
        y=y_series,
        split=split,
        split_note=split_note,
        test_size=test_size,
        random_state=random_state,
        min_rows=min_rows,
        smooth_window=smooth_window,
        train_raw_rows=len(train_raw),
        test_raw_rows=len(test_raw),
        channel_mean=channel_mean,
        channel_std=channel_std,
        label_to_index=label_to_index,
        epochs=epochs,
        batch_size=batch_size,
        history=history,
        metrics_metadata=metrics["metadata"],
    )

    if train_raw_out is not None:
        _write_frame(train_raw, train_raw_out, "train raw")
        metadata["train_raw_out"] = str(train_raw_out)
    if test_raw_out is not None:
        _write_frame(test_raw, test_raw_out, "test raw")
        metadata["test_raw_out"] = str(test_raw_out)
    if metrics_out is not None:
        _write_json(metadata, metrics_out)

    if verbose:
        print(f"Loaded {raw_file_count} compatible raw CSV file(s).")
        if skipped_paths:
            print(f"Skipped {len(skipped_paths)} incompatible CSV file(s):")
            for skipped in skipped_paths:
                print(f"  - {skipped}")
        print(f"Clean rows: {len(cleaned)}")
        print(f"Time-series samples: {len(dataset.y)}")

    print("Raw train/test evaluation")
    if split_note:
        print(f"Split note: {split_note}")
    _print_training_report(metadata, metrics["report_text"], dataset.labels, metrics["matrix"])
    print(f"Raw rows: train={len(train_raw)} test={len(test_raw)}")
    if metrics_out is not None:
        print(f"Saved metrics to {Path(metrics_out)}")
    return metadata


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        evaluate_raw_split(
            model_type=args.model_type,
            raw_input=args.raw_input,
            test_size=args.test_size,
            random_state=args.random_state,
            n_estimators=args.n_estimators,
            timesteps=args.timesteps,
            channels=_parse_channels(args.channels),
            min_rows=args.min_rows,
            smooth_window=args.smooth_window,
            epochs=args.epochs,
            batch_size=args.batch_size,
            metrics_out=args.metrics_out,
            train_raw_out=args.train_raw_out,
            test_raw_out=args.test_raw_out,
            verbose=args.verbose,
        )
    except (
        FileNotFoundError,
        ModuleNotFoundError,
        OSError,
        PreprocessError,
        RawEvaluationError,
        TrainModelError,
        ValueError,
    ) as exc:
        print(f"evaluate_raw error: {exc}", file=sys.stderr)
        if isinstance(exc, ModuleNotFoundError):
            if "tensorflow" in str(exc):
                print(
                    "Install CNN dependencies in a compatible Python environment with "
                    "`python -m pip install -r requirements-cnn.txt`.",
                    file=sys.stderr,
                )
            else:
                print("Install dependencies with `python -m pip install -r requirements.txt`.", file=sys.stderr)
        return 2

    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate RandomForest/SVM/CNN performance by splitting raw Joy-Con CSV samples."
    )
    parser.add_argument(
        "--model-type",
        choices=sorted(MODEL_TYPES),
        default="randomforest",
        help="Model type to evaluate. Defaults to randomforest.",
    )
    parser.add_argument(
        "--raw-input",
        default="data/raw",
        help="Raw CSV file or directory. Defaults to data/raw.",
    )
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--timesteps", type=int, default=60)
    parser.add_argument(
        "--channels",
        default=",".join(TIME_SERIES_CHANNELS),
        help="Comma-separated raw channels for cnn.",
    )
    parser.add_argument(
        "--min-rows",
        type=int,
        default=2,
        help="Minimum sensor rows required for one motion sample. Defaults to 2.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=1,
        help="Optional centered rolling mean window in rows. 1 disables smoothing.",
    )
    parser.add_argument(
        "--metrics-out",
        default=None,
        help="Optional JSON path to save evaluation metrics.",
    )
    parser.add_argument(
        "--train-raw-out",
        default=None,
        help="Optional CSV path to save raw rows used for training.",
    )
    parser.add_argument(
        "--test-raw-out",
        default=None,
        help="Optional CSV path to save raw rows used for testing.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print loaded files, skipped files, and row counts.",
    )
    return parser


def _build_metadata(
    model_type: str,
    raw_input: str | Path,
    raw_file_count: int,
    skipped_paths: list[Path],
    raw_row_count: int,
    clean_row_count: int,
    feature_row_count: int,
    feature_columns: Sequence[str],
    labels: list[str],
    y: "pd.Series",
    split: dict[str, object],
    split_note: str | None,
    test_size: float,
    random_state: int,
    n_estimators: int,
    min_rows: int,
    smooth_window: int,
    train_raw_rows: int,
    test_raw_rows: int,
    metrics_metadata: dict[str, object],
) -> dict[str, object]:
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "raw_train_test_evaluation",
        "model_type": model_type,
        "raw_input": str(raw_input),
        "raw_file_count": int(raw_file_count),
        "skipped_paths": [str(path) for path in skipped_paths],
        "split_strategy": split["strategy"],
        "split_note": split_note,
        "test_size": test_size,
        "random_state": random_state,
        "raw_row_count": int(raw_row_count),
        "clean_row_count": int(clean_row_count),
        "feature_row_count": int(feature_row_count),
        "row_count": int(feature_row_count),
        "train_size": int(len(split["y_train"])),
        "test_size_rows": int(len(split["y_test"])),
        "train_raw_rows": int(train_raw_rows),
        "test_raw_rows": int(test_raw_rows),
        "labels": labels,
        "label_distribution": y.value_counts().sort_index().to_dict(),
        "train_label_distribution": split["y_train"].value_counts().sort_index().to_dict(),
        "test_label_distribution": split["y_test"].value_counts().sort_index().to_dict(),
        "train_sessions": sorted(str(item) for item in set(split["train_sessions"])),
        "test_sessions": sorted(str(item) for item in set(split["test_sessions"])),
        "feature_count": int(len(feature_columns)),
        "feature_columns": list(feature_columns),
        "min_rows": min_rows,
        "smooth_window": smooth_window,
        "n_estimators": n_estimators if model_type == "randomforest" else None,
    }
    metadata.update(metrics_metadata)
    return metadata


def _build_cnn_metadata(
    raw_input: str | Path,
    raw_file_count: int,
    skipped_paths: list[Path],
    raw_row_count: int,
    clean_row_count: int,
    dataset: object,
    y: "pd.Series",
    split: dict[str, object],
    split_note: str | None,
    test_size: float,
    random_state: int,
    min_rows: int,
    smooth_window: int,
    train_raw_rows: int,
    test_raw_rows: int,
    channel_mean: "np.ndarray",
    channel_std: "np.ndarray",
    label_to_index: dict[str, int],
    epochs: int,
    batch_size: int,
    history: object,
    metrics_metadata: dict[str, object],
) -> dict[str, object]:
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "raw_train_test_evaluation",
        "model_type": "cnn",
        "raw_input": str(raw_input),
        "raw_file_count": int(raw_file_count),
        "skipped_paths": [str(path) for path in skipped_paths],
        "split_strategy": split["strategy"],
        "split_note": split_note,
        "test_size": test_size,
        "random_state": random_state,
        "raw_row_count": int(raw_row_count),
        "clean_row_count": int(clean_row_count),
        "time_series_sample_count": int(len(dataset.y)),
        "row_count": int(len(dataset.y)),
        "train_size": int(len(split["y_train"])),
        "test_size_rows": int(len(split["y_test"])),
        "train_raw_rows": int(train_raw_rows),
        "test_raw_rows": int(test_raw_rows),
        "labels": dataset.labels,
        "label_distribution": y.value_counts().sort_index().to_dict(),
        "train_label_distribution": split["y_train"].value_counts().sort_index().to_dict(),
        "test_label_distribution": split["y_test"].value_counts().sort_index().to_dict(),
        "train_sessions": sorted(str(item) for item in set(split["train_sessions"])),
        "test_sessions": sorted(str(item) for item in set(split["test_sessions"])),
        "timesteps": dataset.timesteps,
        "channels": dataset.channels,
        "channel_mean": channel_mean.astype(float).tolist(),
        "channel_std": channel_std.astype(float).tolist(),
        "label_to_index": label_to_index,
        "min_rows": min_rows,
        "smooth_window": smooth_window,
        "epochs": epochs,
        "batch_size": batch_size,
        "final_loss": float(history.history["loss"][-1]),
        "final_val_loss": float(history.history["val_loss"][-1]),
    }
    metadata.update(metrics_metadata)
    return metadata


def _choose_evaluation_split(
    y: "pd.Series",
    sessions: "pd.Series",
    labels: list[str],
    test_size: float,
    random_state: int,
) -> tuple[dict[str, object], str | None]:
    split = _split_indices(
        y=y,
        sessions=sessions,
        test_size=test_size,
        random_state=random_state,
    )
    if _test_split_has_all_labels(split, labels):
        return split, None

    fallback = _random_split_indices(
        y=y,
        sessions=sessions,
        test_size=test_size,
        random_state=random_state,
    )
    if _test_split_has_all_labels(fallback, labels):
        return (
            fallback,
            "Session split did not include every label in the test set; used stratified random split.",
        )

    return (
        split,
        "Test split does not include every label. Collect more samples per label or increase --test-size.",
    )


def _test_split_has_all_labels(split: dict[str, object], labels: list[str]) -> bool:
    return set(str(label) for label in split["y_test"].unique()) == set(labels)


def _dataset_keys(dataset: object, indices: "np.ndarray") -> "pd.DataFrame":
    return pd.DataFrame(
        {
            "session_id": dataset.sessions[indices],
            "sample_index": dataset.sample_indices[indices],
            "label": dataset.y[indices],
        }
    )


def _select_raw_rows_for_features(
    cleaned: "pd.DataFrame",
    feature_rows: "pd.DataFrame",
) -> "pd.DataFrame":
    return _select_raw_rows_for_keys(cleaned, feature_rows[GROUP_COLUMNS])


def _select_raw_rows_for_keys(
    cleaned: "pd.DataFrame",
    keys: "pd.DataFrame",
) -> "pd.DataFrame":
    keys = keys[GROUP_COLUMNS].drop_duplicates().copy()
    frame = cleaned.copy()
    frame["_raw_order"] = np.arange(len(frame))
    selected = frame.merge(keys, on=GROUP_COLUMNS, how="inner")
    selected = selected.sort_values("_raw_order").drop(columns=["_raw_order"])
    return selected[RAW_REQUIRED_COLUMNS].reset_index(drop=True)


def _write_frame(frame: "pd.DataFrame", output_path: str | Path, description: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    print(f"Saved {description} rows to {path}")


def _write_json(metadata: dict[str, object], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


def _normalize_model_type(model_type: str) -> str:
    normalized = model_type.strip().lower()
    if normalized not in MODEL_TYPES:
        raise ValueError(f"model_type must be one of: {', '.join(sorted(MODEL_TYPES))}")
    return normalized


def _parse_channels(raw_channels: str) -> tuple[str, ...]:
    return tuple(channel.strip() for channel in raw_channels.split(",") if channel.strip())


def _require_dependencies() -> None:
    missing = []
    if np is None:
        missing.append("numpy")
    if pd is None:
        missing.append("pandas")
    if missing:
        raise ModuleNotFoundError(", ".join(missing), name=", ".join(missing))
    _require_sklearn_dependencies()


if __name__ == "__main__":
    raise SystemExit(main())
