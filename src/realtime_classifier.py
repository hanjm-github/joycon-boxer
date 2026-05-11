"""Run realtime Joy-Con boxing-motion classification in the console."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

try:
    import joblib
    import numpy as np
    import pandas as pd
except ModuleNotFoundError:
    joblib = None
    np = None
    pd = None

try:
    from .preprocess import (
        PreprocessError,
        build_time_series_tensor_from_frame,
        clean_raw_frame,
        extract_feature_frame,
    )
    from .sensor_reader import SensorReaderError, SensorSample, sample_stream
except ImportError:  # Allows `python src/realtime_classifier.py ...`.
    from preprocess import (
        PreprocessError,
        build_time_series_tensor_from_frame,
        clean_raw_frame,
        extract_feature_frame,
    )
    from sensor_reader import SensorReaderError, SensorSample, sample_stream


RAW_COLUMNS = [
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


class RealtimeClassifierError(RuntimeError):
    """Raised when realtime classification cannot run."""


@dataclass(frozen=True)
class RealtimeConfig:
    model_path: Path = Path("models/baseline_randomforest.pkl")
    metadata_path: Path | None = None
    side: str = "L"
    rate_hz: float = 60.0
    window_seconds: float = 1.0
    step_seconds: float = 0.2
    threshold: float = 0.75
    vote_size: int = 5
    cooldown: float = 0.4
    duration: float | None = None
    mock: bool = False
    smooth_window: int = 1

    def validate(self) -> None:
        if self.side not in {"L", "R"}:
            raise ValueError("side must be 'L' or 'R'.")
        if self.rate_hz <= 0:
            raise ValueError("rate_hz must be greater than 0.")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be greater than 0.")
        if self.step_seconds <= 0:
            raise ValueError("step_seconds must be greater than 0.")
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")
        if self.vote_size <= 0:
            raise ValueError("vote_size must be greater than 0.")
        if self.cooldown < 0:
            raise ValueError("cooldown must be 0 or greater.")
        if self.duration is not None and self.duration <= 0:
            raise ValueError("duration must be greater than 0 when provided.")
        if self.smooth_window <= 0:
            raise ValueError("smooth_window must be greater than 0.")


@dataclass(frozen=True)
class ModelBundle:
    model_type: str
    model: object
    labels: list[str]
    feature_columns: list[str] | None = None
    metadata: dict[str, object] | None = None


@dataclass(frozen=True)
class PredictionResult:
    raw_label: str
    raw_probability: float
    stable_label: str
    stable_probability: float
    counted: bool


def run_realtime_classifier(config: RealtimeConfig) -> Counter[str]:
    """Run realtime classification and return final non-idle action counts."""

    _require_common_dependencies()
    config.validate()
    bundle = load_model_bundle(config.model_path, config.metadata_path)

    print("Joy-Con realtime boxing classifier")
    print(f"model: {config.model_path}")
    print(f"model type: {bundle.model_type}")
    print(f"labels: {', '.join(bundle.labels)}")
    print(
        f"side={config.side} rate={config.rate_hz:g}Hz "
        f"window={config.window_seconds:g}s step={config.step_seconds:g}s "
        f"threshold={config.threshold:g}"
    )
    print("Press Ctrl+C to stop safely.\n")

    samples: deque[SensorSample] = deque()
    votes: deque[tuple[str, float]] = deque(maxlen=config.vote_size)
    counts: Counter[str] = Counter({label: 0 for label in bundle.labels if label != "idle"})
    last_counted_at: dict[str, float] = {}
    next_prediction_at = time.perf_counter() + config.window_seconds
    started_at = time.perf_counter()
    last_status = "warming up"

    try:
        for sample in sample_stream(
            side=config.side,
            rate_hz=config.rate_hz,
            duration=config.duration,
            mock=config.mock,
        ):
            samples.append(sample)
            cutoff = sample.timestamp - config.window_seconds
            while samples and samples[0].timestamp < cutoff:
                samples.popleft()

            now = time.perf_counter()
            if now < next_prediction_at:
                continue
            next_prediction_at = now + config.step_seconds

            if len(samples) < 2:
                _render_status("warming up", 0.0, "warming up", 0.0, counts, len(samples), False)
                continue

            result = classify_window(
                samples=list(samples),
                bundle=bundle,
                threshold=config.threshold,
                votes=votes,
                counts=counts,
                last_counted_at=last_counted_at,
                cooldown=config.cooldown,
                smooth_window=config.smooth_window,
            )
            last_status = result.stable_label
            _render_status(
                result.raw_label,
                result.raw_probability,
                result.stable_label,
                result.stable_probability,
                counts,
                len(samples),
                result.counted,
            )

        print()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except (SensorReaderError, PreprocessError) as exc:
        raise RealtimeClassifierError(str(exc)) from exc

    elapsed = time.perf_counter() - started_at
    print(f"Final status: {last_status}")
    print(f"Elapsed: {elapsed:.1f}s")
    print("Final counts:")
    _print_counts(counts)
    return counts


def load_model_bundle(
    model_path: str | Path,
    metadata_path: str | Path | None = None,
) -> ModelBundle:
    """Load either a scikit-learn joblib payload or a Keras model."""

    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file does not exist: {path}")

    if path.suffix.lower() == ".keras":
        return _load_keras_bundle(path, metadata_path)
    return _load_sklearn_bundle(path)


def classify_window(
    samples: list[SensorSample],
    bundle: ModelBundle,
    threshold: float,
    votes: deque[tuple[str, float]],
    counts: Counter[str],
    last_counted_at: dict[str, float],
    cooldown: float,
    smooth_window: int = 1,
) -> PredictionResult:
    """Classify the current sensor window and update vote/count state."""

    if bundle.model_type == "cnn":
        class_probabilities = _predict_cnn_window(samples, bundle, smooth_window=smooth_window)
    else:
        class_probabilities = _predict_sklearn_window(samples, bundle, smooth_window=smooth_window)

    raw_label = max(class_probabilities, key=class_probabilities.get)
    raw_probability = float(class_probabilities[raw_label])

    if raw_probability >= threshold:
        votes.append((raw_label, raw_probability))
        stable_label, stable_probability = _majority_vote(votes)
    else:
        stable_label = "uncertain"
        stable_probability = raw_probability

    counted = False
    if stable_label != "uncertain":
        counted = _maybe_count_label(
            label=stable_label,
            probability=stable_probability,
            threshold=threshold,
            counts=counts,
            last_counted_at=last_counted_at,
            cooldown=cooldown,
        )

    return PredictionResult(
        raw_label=raw_label,
        raw_probability=raw_probability,
        stable_label=stable_label,
        stable_probability=stable_probability,
        counted=counted,
    )


def build_feature_frame(
    samples: list[SensorSample],
    feature_columns: list[str],
    smooth_window: int = 1,
) -> "pd.DataFrame":
    """Create one tabular model input row from a realtime SensorSample window."""

    if len(samples) < 2:
        raise RealtimeClassifierError("At least two samples are required for one window.")

    raw = _samples_to_raw_frame(samples)
    cleaned = clean_raw_frame(raw, smooth_window=smooth_window)
    features = extract_feature_frame(cleaned, min_rows=2)
    if features.empty:
        raise RealtimeClassifierError("Window did not contain enough valid rows.")

    missing = [column for column in feature_columns if column not in features.columns]
    if missing:
        raise RealtimeClassifierError(
            f"Realtime features are missing trained column(s): {', '.join(missing)}"
        )

    return features[feature_columns]


def build_cnn_tensor(
    samples: list[SensorSample],
    metadata: dict[str, object],
    smooth_window: int = 1,
) -> "np.ndarray":
    """Create one normalized CNN input tensor from realtime samples."""

    if len(samples) < 2:
        raise RealtimeClassifierError("At least two samples are required for one CNN window.")

    channels = _metadata_list(metadata, "channels")
    timesteps = int(metadata.get("timesteps", 0))
    if timesteps <= 1:
        raise RealtimeClassifierError("CNN metadata must include timesteps > 1.")

    tensor = build_time_series_tensor_from_frame(
        raw=_samples_to_raw_frame(samples),
        timesteps=timesteps,
        channels=channels,
        min_rows=2,
        smooth_window=smooth_window,
    )
    mean = np.asarray(_metadata_list(metadata, "channel_mean"), dtype="float32")
    std = np.asarray(_metadata_list(metadata, "channel_std"), dtype="float32")
    if len(mean) != len(channels) or len(std) != len(channels):
        raise RealtimeClassifierError("CNN channel normalization metadata does not match channels.")
    std = np.where(std == 0, 1.0, std)
    return ((tensor - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)).astype("float32")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        config = RealtimeConfig(
            model_path=Path(args.model),
            metadata_path=Path(args.metadata) if args.metadata else None,
            side=args.side.upper(),
            rate_hz=args.rate,
            window_seconds=args.window_seconds,
            step_seconds=args.step_seconds,
            threshold=args.threshold,
            vote_size=args.vote_size,
            cooldown=args.cooldown,
            duration=args.duration,
            mock=args.mock,
            smooth_window=args.smooth_window,
        )
        run_realtime_classifier(config)
    except (
        FileNotFoundError,
        ModuleNotFoundError,
        RealtimeClassifierError,
        ValueError,
    ) as exc:
        print(f"realtime_classifier error: {exc}", file=sys.stderr)
        if isinstance(exc, ModuleNotFoundError):
            if "tensorflow" in str(exc):
                print(
                    "Install CNN dependencies in a compatible Python environment with "
                    "`python -m pip install -r requirements-cnn.txt`.",
                    file=sys.stderr,
                )
            else:
                print("Install dependencies with `python -m pip install -r requirements.txt`.", file=sys.stderr)
        if not args.mock:
            print(
                "Tip: add `--mock --duration 3` to verify the loop without Joy-Con hardware.",
                file=sys.stderr,
            )
        return 2

    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classify Joy-Con boxing motions in realtime from a trained model."
    )
    parser.add_argument(
        "--model",
        default="models/baseline_randomforest.pkl",
        help="Model path. Supports .pkl scikit payloads and .keras CNN models.",
    )
    parser.add_argument(
        "--metadata",
        default=None,
        help="Optional metadata JSON path for .keras CNN models.",
    )
    parser.add_argument("--side", choices=("L", "R", "l", "r"), default="L")
    parser.add_argument("--rate", type=float, default=60.0)
    parser.add_argument("--window-seconds", type=float, default=1.0)
    parser.add_argument("--step-seconds", type=float, default=0.2)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--vote-size", type=int, default=5)
    parser.add_argument("--cooldown", type=float, default=0.4)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--smooth-window", type=int, default=1)
    return parser


def _load_sklearn_bundle(path: Path) -> ModelBundle:
    _require_joblib_dependency()
    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise RealtimeClassifierError("Model payload must be a dict written by train_model.py.")

    missing = [key for key in ("model", "feature_columns", "labels") if key not in payload]
    if missing:
        raise RealtimeClassifierError(
            f"Model payload is missing required key(s): {', '.join(missing)}"
        )

    model = payload["model"]
    feature_columns = payload["feature_columns"]
    labels = payload["labels"]
    if not isinstance(feature_columns, list) or not feature_columns:
        raise RealtimeClassifierError("Model payload feature_columns must be a non-empty list.")
    if not isinstance(labels, list) or not labels:
        raise RealtimeClassifierError("Model payload labels must be a non-empty list.")
    if not hasattr(model, "predict_proba"):
        raise RealtimeClassifierError("Loaded model does not provide predict_proba().")

    return ModelBundle(
        model_type=str(payload.get("model_type", "sklearn")),
        model=model,
        labels=[str(label) for label in labels],
        feature_columns=[str(column) for column in feature_columns],
        metadata=payload.get("metadata", {}),
    )


def _load_keras_bundle(path: Path, metadata_path: str | Path | None) -> ModelBundle:
    keras = _load_keras()
    metadata_file = Path(metadata_path) if metadata_path else _infer_keras_metadata_path(path)
    if not metadata_file.exists():
        raise FileNotFoundError(f"CNN metadata file does not exist: {metadata_file}")

    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    labels = _metadata_list(metadata, "labels")
    if not labels:
        raise RealtimeClassifierError("CNN metadata must include labels.")

    model = keras.models.load_model(path)
    return ModelBundle(
        model_type="cnn",
        model=model,
        labels=[str(label) for label in labels],
        metadata=metadata,
    )


def _predict_sklearn_window(
    samples: list[SensorSample],
    bundle: ModelBundle,
    smooth_window: int,
) -> dict[str, float]:
    if bundle.feature_columns is None:
        raise RealtimeClassifierError("Scikit model bundle is missing feature columns.")

    feature_frame = build_feature_frame(samples, bundle.feature_columns, smooth_window=smooth_window)
    probabilities = bundle.model.predict_proba(feature_frame)[0]
    classes = [str(item) for item in bundle.model.classes_]
    return dict(zip(classes, probabilities, strict=False))


def _predict_cnn_window(
    samples: list[SensorSample],
    bundle: ModelBundle,
    smooth_window: int,
) -> dict[str, float]:
    if bundle.metadata is None:
        raise RealtimeClassifierError("CNN model bundle is missing metadata.")

    tensor = build_cnn_tensor(samples, bundle.metadata, smooth_window=smooth_window)
    probabilities = bundle.model.predict(tensor, verbose=0)[0]
    return dict(zip(bundle.labels, probabilities, strict=False))


def _samples_to_raw_frame(samples: list[SensorSample]) -> "pd.DataFrame":
    return pd.DataFrame([_sample_to_raw_row(sample) for sample in samples], columns=RAW_COLUMNS)


def _sample_to_raw_row(sample: SensorSample) -> dict[str, object]:
    return {
        "session_id": "realtime",
        "sample_index": 1,
        "label": "unknown",
        "timestamp": sample.timestamp,
        "hand": sample.hand,
        "acc_x": sample.acc_x,
        "acc_y": sample.acc_y,
        "acc_z": sample.acc_z,
        "gyro_x": sample.gyro_x,
        "gyro_y": sample.gyro_y,
        "gyro_z": sample.gyro_z,
    }


def _majority_vote(votes: deque[tuple[str, float]]) -> tuple[str, float]:
    if not votes:
        return ("uncertain", 0.0)

    label_counts = Counter(label for label, _ in votes)
    best_count = max(label_counts.values())
    candidates = {label for label, count in label_counts.items() if count == best_count}
    best_label = ""
    best_probability = -1.0
    for label, probability in votes:
        if label in candidates and probability >= best_probability:
            best_label = label
            best_probability = probability
    return best_label, best_probability


def _maybe_count_label(
    label: str,
    probability: float,
    threshold: float,
    counts: Counter[str],
    last_counted_at: dict[str, float],
    cooldown: float,
) -> bool:
    if label == "idle" or probability < threshold:
        return False

    now = time.perf_counter()
    if now - last_counted_at.get(label, -float("inf")) < cooldown:
        return False

    counts[label] += 1
    last_counted_at[label] = now
    return True


def _render_status(
    raw_label: str,
    raw_probability: float,
    stable_label: str,
    stable_probability: float,
    counts: Counter[str],
    window_rows: int,
    counted: bool,
) -> None:
    count_text = " ".join(f"{label}:{counts[label]}" for label in sorted(counts))
    marker = " +" if counted else ""
    line = (
        f"raw={raw_label}({raw_probability:.2f}) "
        f"stable={stable_label}({stable_probability:.2f}){marker} "
        f"rows={window_rows} | {count_text}"
    )
    print("\r" + line[:140].ljust(140), end="", flush=True)


def _print_counts(counts: Counter[str]) -> None:
    if not counts:
        print("  no non-idle labels in model")
        return
    for label in sorted(counts):
        print(f"  {label}: {counts[label]}")


def _infer_keras_metadata_path(model_path: Path) -> Path:
    return model_path.with_name(f"{model_path.stem}_metadata.json")


def _metadata_list(metadata: dict[str, object], key: str) -> list:
    value = metadata.get(key)
    if not isinstance(value, list):
        raise RealtimeClassifierError(f"CNN metadata must include list field {key!r}.")
    return value


def _require_common_dependencies() -> None:
    missing = []
    if np is None:
        missing.append("numpy")
    if pd is None:
        missing.append("pandas")
    if missing:
        raise ModuleNotFoundError(", ".join(missing), name=", ".join(missing))


def _require_joblib_dependency() -> None:
    if joblib is None:
        raise ModuleNotFoundError("joblib", name="joblib")


def _load_keras() -> object:
    try:
        from tensorflow import keras
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("tensorflow", name="tensorflow") from exc
    return keras


if __name__ == "__main__":
    raise SystemExit(main())
