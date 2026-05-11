"""Train RandomForest, SVM, or optional 1D CNN boxing-motion models."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

try:
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.model_selection import GroupShuffleSplit, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
except ModuleNotFoundError:
    joblib = None
    np = None
    pd = None
    RandomForestClassifier = None
    SimpleImputer = None
    accuracy_score = None
    classification_report = None
    confusion_matrix = None
    GroupShuffleSplit = None
    train_test_split = None
    Pipeline = None
    StandardScaler = None
    SVC = None

try:
    from .preprocess import TIME_SERIES_CHANNELS, build_time_series_dataset
except ImportError:  # Allows `python src/train_model.py ...`.
    from preprocess import TIME_SERIES_CHANNELS, build_time_series_dataset


METADATA_COLUMNS = {"session_id", "sample_index", "label", "hand"}
MODEL_TYPES = {"randomforest", "svm", "cnn"}


class TrainModelError(RuntimeError):
    """Raised when the feature data cannot be used for model training."""


def train_model(
    model_type: str = "randomforest",
    features_path: str | Path = "data/processed/features.csv",
    raw_input: str | Path = "data/raw",
    model_out: str | Path | None = None,
    metadata_out: str | Path | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
    n_estimators: int = 300,
    timesteps: int = 60,
    channels: Sequence[str] | None = None,
    min_rows: int = 2,
    smooth_window: int = 1,
    epochs: int = 20,
    batch_size: int = 16,
) -> dict[str, object]:
    """Train, evaluate, and save the selected model type."""

    normalized_type = _normalize_model_type(model_type)
    if normalized_type == "cnn":
        return train_cnn_model(
            raw_input=raw_input,
            model_out=model_out or "models/cnn_model.keras",
            metadata_out=metadata_out or "models/cnn_model_metadata.json",
            test_size=test_size,
            random_state=random_state,
            timesteps=timesteps,
            channels=channels,
            min_rows=min_rows,
            smooth_window=smooth_window,
            epochs=epochs,
            batch_size=batch_size,
        )

    return train_tabular_model(
        model_type=normalized_type,
        features_path=features_path,
        model_out=model_out or _default_tabular_model_path(normalized_type),
        metadata_out=metadata_out or _default_tabular_metadata_path(normalized_type),
        test_size=test_size,
        random_state=random_state,
        n_estimators=n_estimators,
    )


def train_tabular_model(
    model_type: str,
    features_path: str | Path,
    model_out: str | Path,
    metadata_out: str | Path,
    test_size: float,
    random_state: int,
    n_estimators: int,
) -> dict[str, object]:
    """Train a feature-vector model, either RandomForest or SVM."""

    _require_sklearn_dependencies()
    _validate_common_args(test_size=test_size)
    if n_estimators <= 0:
        raise ValueError("n_estimators must be greater than 0.")

    features = pd.read_csv(features_path)
    prepared = _prepare_feature_frame(features)
    X = prepared["X"]
    y = prepared["y"]
    sessions = prepared["sessions"]
    feature_columns = prepared["feature_columns"]
    labels = sorted(y.unique())

    split = _split_indices(
        y=y,
        sessions=sessions,
        test_size=test_size,
        random_state=random_state,
    )
    pipeline = _build_tabular_pipeline(model_type, n_estimators, random_state)
    pipeline.fit(X.iloc[split["train_index"]], y.iloc[split["train_index"]])

    y_test = y.iloc[split["test_index"]]
    y_pred = pipeline.predict(X.iloc[split["test_index"]])
    metrics = _evaluate_predictions(y_test, y_pred, labels)

    metadata = _base_metadata(
        model_type=model_type,
        model_out=model_out,
        split=split,
        y=y,
        labels=labels,
        row_count=len(features),
        test_size=test_size,
        random_state=random_state,
    )
    metadata.update(
        {
            "features_path": str(features_path),
            "n_estimators": n_estimators if model_type == "randomforest" else None,
            "feature_count": int(len(feature_columns)),
            "feature_columns": list(feature_columns),
            **metrics["metadata"],
        }
    )

    model_payload = {
        "model_type": model_type,
        "model": pipeline,
        "feature_columns": list(feature_columns),
        "labels": labels,
        "metadata": metadata,
    }
    _save_joblib_payload(model_payload, model_out, metadata, metadata_out)
    _print_training_report(metadata, metrics["report_text"], labels, metrics["matrix"])
    print(f"Saved model to {Path(model_out)}")
    print(f"Saved metadata to {Path(metadata_out)}")
    return metadata


def train_cnn_model(
    raw_input: str | Path,
    model_out: str | Path,
    metadata_out: str | Path,
    test_size: float,
    random_state: int,
    timesteps: int,
    channels: Sequence[str] | None,
    min_rows: int,
    smooth_window: int,
    epochs: int,
    batch_size: int,
) -> dict[str, object]:
    """Train an optional Keras 1D CNN from raw time-series data."""

    _require_sklearn_dependencies()
    keras, tf = _load_keras()
    _validate_common_args(test_size=test_size)
    if epochs <= 0:
        raise ValueError("epochs must be greater than 0.")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")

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

    label_to_index = {label: index for index, label in enumerate(dataset.labels)}
    y_encoded = np.asarray([label_to_index[label] for label in dataset.y], dtype="int64")
    split = _split_indices(
        y=pd.Series(dataset.y),
        sessions=pd.Series(dataset.sessions),
        test_size=test_size,
        random_state=random_state,
    )

    X_train = dataset.X[split["train_index"]]
    X_test = dataset.X[split["test_index"]]
    y_train = y_encoded[split["train_index"]]
    y_test = y_encoded[split["test_index"]]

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

    metadata = _base_metadata(
        model_type="cnn",
        model_out=model_out,
        split=split,
        y=pd.Series(dataset.y),
        labels=dataset.labels,
        row_count=len(dataset.y),
        test_size=test_size,
        random_state=random_state,
    )
    metadata.update(
        {
            "raw_input": str(raw_input),
            "timesteps": dataset.timesteps,
            "channels": dataset.channels,
            "channel_mean": channel_mean.astype(float).tolist(),
            "channel_std": channel_std.astype(float).tolist(),
            "label_to_index": label_to_index,
            "epochs": epochs,
            "batch_size": batch_size,
            "final_loss": float(history.history["loss"][-1]),
            "final_val_loss": float(history.history["val_loss"][-1]),
            **metrics["metadata"],
        }
    )

    model_path = Path(model_out)
    metadata_path = Path(metadata_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    _print_training_report(metadata, metrics["report_text"], dataset.labels, metrics["matrix"])
    print(f"Saved model to {model_path}")
    print(f"Saved metadata to {metadata_path}")
    return metadata


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        train_model(
            model_type=args.model_type,
            features_path=args.features,
            raw_input=args.raw_input,
            model_out=args.model_out,
            metadata_out=args.metadata_out,
            test_size=args.test_size,
            random_state=args.random_state,
            n_estimators=args.n_estimators,
            timesteps=args.timesteps,
            channels=_parse_channels(args.channels),
            min_rows=args.min_rows,
            smooth_window=args.smooth_window,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
    except (TrainModelError, ValueError, FileNotFoundError) as exc:
        print(f"train_model error: {exc}", file=sys.stderr)
        return 2
    except ModuleNotFoundError as exc:
        print(f"train_model error: missing dependency {exc.name!r}", file=sys.stderr)
        if args.model_type == "cnn":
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
        description="Train a boxing-motion model from Joy-Con data."
    )
    parser.add_argument(
        "--model-type",
        choices=sorted(MODEL_TYPES),
        default="randomforest",
        help="Model type to train. Defaults to randomforest.",
    )
    parser.add_argument(
        "--features",
        default="data/processed/features.csv",
        help="Processed feature CSV path for randomforest/svm.",
    )
    parser.add_argument(
        "--raw-input",
        default="data/raw",
        help="Raw CSV file or directory for cnn. Defaults to data/raw.",
    )
    parser.add_argument(
        "--model-out",
        default=None,
        help="Output model path. Defaults depend on --model-type.",
    )
    parser.add_argument(
        "--metadata-out",
        default=None,
        help="Output metadata JSON path. Defaults depend on --model-type.",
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
    parser.add_argument("--min-rows", type=int, default=2)
    parser.add_argument("--smooth-window", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser


def _prepare_feature_frame(features: "pd.DataFrame") -> dict[str, object]:
    if "label" not in features.columns:
        raise TrainModelError("features CSV must include a label column.")
    if "session_id" not in features.columns:
        raise TrainModelError("features CSV must include a session_id column.")

    frame = features.copy()
    frame = frame.dropna(subset=["label", "session_id"])
    frame["label"] = frame["label"].astype(str).str.strip()
    frame["session_id"] = frame["session_id"].astype(str).str.strip()
    frame = frame[(frame["label"] != "") & (frame["session_id"] != "")]

    if frame["label"].nunique() < 2:
        raise TrainModelError("At least two labels are required to train a classifier.")
    if len(frame) < 4:
        raise TrainModelError("At least four feature rows are required for a train/test split.")

    candidate_columns = [column for column in frame.columns if column not in METADATA_COLUMNS]
    numeric_features = frame[candidate_columns].apply(pd.to_numeric, errors="coerce")
    feature_columns = [
        column for column in numeric_features.columns if not numeric_features[column].isna().all()
    ]
    if not feature_columns:
        raise TrainModelError("No numeric feature columns were found.")

    return {
        "X": numeric_features[feature_columns],
        "y": frame["label"],
        "sessions": frame["session_id"],
        "feature_columns": feature_columns,
    }


def _build_tabular_pipeline(
    model_type: str,
    n_estimators: int,
    random_state: int,
) -> "Pipeline":
    if model_type == "randomforest":
        classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight="balanced",
            random_state=random_state,
        )
    elif model_type == "svm":
        classifier = SVC(
            probability=True,
            class_weight="balanced",
            random_state=random_state,
        )
    else:
        raise ValueError(f"unsupported tabular model_type: {model_type}")

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ]
    )


def _split_indices(
    y: "pd.Series",
    sessions: "pd.Series",
    test_size: float,
    random_state: int,
) -> dict[str, object]:
    if sessions.nunique() >= 2:
        split = _try_session_split_indices(y, sessions, test_size, random_state)
        if split is not None:
            return split
    return _random_split_indices(y, sessions, test_size, random_state)


def _try_session_split_indices(
    y: "pd.Series",
    sessions: "pd.Series",
    test_size: float,
    random_state: int,
) -> dict[str, object] | None:
    splitter = GroupShuffleSplit(n_splits=20, test_size=test_size, random_state=random_state)
    placeholder = np.zeros((len(y), 1))

    for train_index, test_index in splitter.split(placeholder, y, groups=sessions):
        y_train = y.iloc[train_index]
        y_test = y.iloc[test_index]
        train_labels = set(y_train.unique())
        test_labels = set(y_test.unique())
        if (
            y_train.nunique() >= 2
            and y_test.nunique() >= 2
            and test_labels.issubset(train_labels)
        ):
            return _build_split_result(y, sessions, train_index, test_index, "session_group_shuffle")
    return None


def _random_split_indices(
    y: "pd.Series",
    sessions: "pd.Series",
    test_size: float,
    random_state: int,
) -> dict[str, object]:
    class_counts = y.value_counts()
    stratify = y if class_counts.min() >= 2 else None
    if stratify is None and len(y) < 6:
        raise TrainModelError(
            "Not enough rows per label for a reliable split. Collect at least two samples per label."
        )

    train_index, test_index = train_test_split(
        np.arange(len(y)),
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    strategy = "stratified_random" if stratify is not None else "random"
    return _build_split_result(y, sessions, train_index, test_index, strategy)


def _build_split_result(
    y: "pd.Series",
    sessions: "pd.Series",
    train_index: "np.ndarray",
    test_index: "np.ndarray",
    strategy: str,
) -> dict[str, object]:
    return {
        "train_index": np.asarray(train_index),
        "test_index": np.asarray(test_index),
        "y_train": y.iloc[train_index],
        "y_test": y.iloc[test_index],
        "train_sessions": sessions.iloc[train_index].unique().tolist(),
        "test_sessions": sessions.iloc[test_index].unique().tolist(),
        "strategy": strategy,
    }


def _evaluate_predictions(
    y_true: "pd.Series | list[str]",
    y_pred: "Sequence[str]",
    labels: list[str],
) -> dict[str, object]:
    accuracy = float(accuracy_score(y_true, y_pred))
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
        output_dict=True,
    )
    report_text = classification_report(y_true, y_pred, labels=labels, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "report_text": report_text,
        "matrix": matrix,
        "metadata": {
            "accuracy": accuracy,
            "classification_report": report_dict,
            "confusion_matrix": matrix.tolist(),
        },
    }


def _base_metadata(
    model_type: str,
    model_out: str | Path,
    split: dict[str, object],
    y: "pd.Series",
    labels: list[str],
    row_count: int,
    test_size: float,
    random_state: int,
) -> dict[str, object]:
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_type": model_type,
        "model_out": str(model_out),
        "split_strategy": split["strategy"],
        "test_size": test_size,
        "random_state": random_state,
        "row_count": int(row_count),
        "labels": labels,
        "label_distribution": y.value_counts().sort_index().to_dict(),
        "train_size": int(len(split["y_train"])),
        "test_size_rows": int(len(split["y_test"])),
        "train_sessions": sorted(str(item) for item in set(split["train_sessions"])),
        "test_sessions": sorted(str(item) for item in set(split["test_sessions"])),
    }


def _save_joblib_payload(
    payload: dict[str, object],
    model_out: str | Path,
    metadata: dict[str, object],
    metadata_out: str | Path,
) -> None:
    model_path = Path(model_out)
    metadata_path = Path(metadata_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, model_path)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _build_cnn_network(
    keras: object,
    timesteps: int,
    channel_count: int,
    class_count: int,
) -> object:
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(timesteps, channel_count)),
            keras.layers.Conv1D(32, kernel_size=5, padding="same", activation="relu"),
            keras.layers.MaxPooling1D(pool_size=2),
            keras.layers.Conv1D(64, kernel_size=3, padding="same", activation="relu"),
            keras.layers.GlobalAveragePooling1D(),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(class_count, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _normalize_tensor(
    tensor: "np.ndarray",
    channel_mean: "np.ndarray",
    channel_std: "np.ndarray",
) -> "np.ndarray":
    return ((tensor - channel_mean.reshape(1, 1, -1)) / channel_std.reshape(1, 1, -1)).astype("float32")


def _print_training_report(
    metadata: dict[str, object],
    report_text: str,
    labels: list[str],
    matrix: "np.ndarray",
) -> None:
    print(f"Model type: {metadata['model_type']}")
    print(f"Split strategy: {metadata['split_strategy']}")
    print(f"Label distribution: {metadata['label_distribution']}")
    print(f"Accuracy: {metadata['accuracy']:.4f}")
    print("\nClassification report:")
    print(report_text)
    print("Confusion matrix:")
    print("labels:", labels)
    print(matrix)


def _normalize_model_type(model_type: str) -> str:
    normalized = model_type.strip().lower()
    if normalized not in MODEL_TYPES:
        raise ValueError(f"model_type must be one of: {', '.join(sorted(MODEL_TYPES))}")
    return normalized


def _default_tabular_model_path(model_type: str) -> str:
    return {
        "randomforest": "models/baseline_randomforest.pkl",
        "svm": "models/baseline_svm.pkl",
    }[model_type]


def _default_tabular_metadata_path(model_type: str) -> str:
    return {
        "randomforest": "models/baseline_randomforest_metadata.json",
        "svm": "models/baseline_svm_metadata.json",
    }[model_type]


def _parse_channels(raw_channels: str) -> tuple[str, ...]:
    return tuple(channel.strip() for channel in raw_channels.split(",") if channel.strip())


def _validate_common_args(test_size: float) -> None:
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")


def _require_sklearn_dependencies() -> None:
    missing = [
        name
        for name, module in {
            "joblib": joblib,
            "numpy": np,
            "pandas": pd,
            "scikit-learn": RandomForestClassifier,
        }.items()
        if module is None
    ]
    if missing:
        raise ModuleNotFoundError(", ".join(missing), name=", ".join(missing))


def _load_keras() -> tuple[object, object]:
    try:
        import tensorflow as tf
        from tensorflow import keras
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "tensorflow",
            name="tensorflow",
        ) from exc
    return keras, tf


if __name__ == "__main__":
    raise SystemExit(main())
