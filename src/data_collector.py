"""Collect labeled Joy-Con boxing motion samples.

The collector records one short sensor window per prompted boxing motion and
writes the labeled rows to a session CSV. Button state is intentionally not
recorded here; the model training data only needs timestamped acc/gyro values.

Examples:
    python src/data_collector.py --mock --labels idle --samples-per-label 1 --yes
    python src/data_collector.py --side R --samples-per-label 30
    python src/data_collector.py --continuous --side R
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

try:
    from .sensor_reader import (
        SensorReaderError,
        SensorSample,
        connect_joycon,
        sample_stream,
    )
except ImportError:  # Allows `python src/data_collector.py ...`.
    from sensor_reader import SensorReaderError, SensorSample, connect_joycon, sample_stream


DEFAULT_LABELS = ("idle", "jab", "cross", "hook", "uppercut")

COLLECTION_CSV_FIELDS = [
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


@dataclass
class CollectionConfig:
    """Settings for one labeled data collection session."""

    labels: tuple[str, ...] = DEFAULT_LABELS
    samples_per_label: int = 30
    side: str = "L"
    rate_hz: float = 60.0
    countdown: float = 3.0
    sample_duration: float = 1.5
    session_id: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S"))
    output_path: str | Path | None = None
    mock: bool = False
    yes: bool = False
    continuous: bool = False
    randomize_labels: bool = True
    max_samples: int | None = None

    def __post_init__(self) -> None:
        self.labels = _normalize_labels(self.labels)
        self.side = _normalize_side(self.side)
        self.output_path = (
            Path("data/raw") / f"session_{self.session_id}.csv"
            if self.output_path is None
            else Path(self.output_path)
        )

        if not self.session_id.strip():
            raise ValueError("session_id must not be empty.")
        if self.samples_per_label <= 0:
            raise ValueError("samples_per_label must be greater than 0.")
        if self.max_samples is not None and self.max_samples <= 0:
            raise ValueError("max_samples must be greater than 0 when provided.")
        if self.rate_hz <= 0:
            raise ValueError("rate_hz must be greater than 0.")
        if self.countdown < 0:
            raise ValueError("countdown must be 0 or greater.")
        if self.sample_duration <= 0:
            raise ValueError("sample_duration must be greater than 0.")


def collect_session(config: CollectionConfig) -> int:
    """Run a collection session and return the number of sensor rows written."""

    output_path = Path(config.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    sample_index = 0

    print("Joy-Con boxing data collection")
    print(f"session_id: {config.session_id}")
    print(f"labels: {', '.join(config.labels)}")
    if config.continuous:
        order = "shuffled label rounds" if config.randomize_labels else "label order"
        sample_limit = f", max {config.max_samples} samples" if config.max_samples else ""
        print(f"mode: continuous ({order}{sample_limit})")
    else:
        print(f"samples per label: {config.samples_per_label}")
    print(f"sample duration: {config.sample_duration:g}s at {config.rate_hz:g} Hz")
    print(f"output: {output_path}")
    print("Press Ctrl+C to stop safely.\n")

    joycon = None
    if not config.mock:
        print(f"Connecting to {config.side} Joy-Con...")
        joycon = connect_joycon(config.side)
        print("Connected.\n")

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=COLLECTION_CSV_FIELDS)
        writer.writeheader()

        try:
            for step in _collection_steps(config):
                sample_index = step.sample_index
                if step.is_new_label_group:
                    print(f"=== Label: {step.label} ===")

                _prompt_ready(config, step)
                _run_countdown(config.countdown)
                _beep()
                print("Recording...")

                sample_rows = _collect_one_sample(config, step.label, sample_index, joycon)
                writer.writerows(sample_rows)
                csv_file.flush()
                rows_written += len(sample_rows)

                print(_format_saved_message(config, step, len(sample_rows)))
        except KeyboardInterrupt:
            print("\nStopped by user.")

    print(f"Saved {rows_written} rows to {output_path}")
    return rows_written


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        config = CollectionConfig(
            labels=_parse_labels(args.labels),
            samples_per_label=args.samples_per_label,
            side=args.side,
            rate_hz=args.rate,
            countdown=args.countdown,
            sample_duration=args.sample_duration,
            session_id=args.session_id or datetime.now().strftime("%Y%m%d_%H%M%S"),
            output_path=args.out,
            mock=args.mock,
            yes=args.yes,
            continuous=args.continuous,
            randomize_labels=not args.ordered,
            max_samples=args.max_samples,
        )
        collect_session(config)
    except (SensorReaderError, ValueError) as exc:
        print(f"data_collector error: {exc}", file=sys.stderr)
        if not args.mock:
            print(
                "Tip: add `--mock` to verify the collection flow without Joy-Con hardware.",
                file=sys.stderr,
            )
        return 2

    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect labeled Joy-Con boxing motion samples into a CSV file."
    )
    parser.add_argument(
        "--labels",
        default=",".join(DEFAULT_LABELS),
        help="Comma-separated labels to collect. Defaults to idle,jab,cross,hook,uppercut.",
    )
    parser.add_argument(
        "--samples-per-label",
        type=int,
        default=30,
        help="Number of motion samples to collect for each label. Defaults to 30.",
    )
    parser.add_argument(
        "--side",
        choices=("R", "L", "r", "l"),
        default="R",
        help="Joy-Con side to read. Defaults to R.",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=60.0,
        help="Target sensor sample rate in Hz. Defaults to 60.",
    )
    parser.add_argument(
        "--countdown",
        type=float,
        default=3.0,
        help="Countdown seconds before each sample. Defaults to 3.",
    )
    parser.add_argument(
        "--sample-duration",
        type=float,
        default=1.5,
        help="Seconds to record for each motion sample. Defaults to 1.5.",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Optional session id. Defaults to YYYYMMDD_HHMMSS.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output CSV path. Defaults to data/raw/session_<session_id>.csv.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Generate fake sensor samples without connecting to a Joy-Con.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Run without waiting for Enter before each sample.",
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Keep collecting prompted motions until Ctrl+C instead of stopping after each label count.",
    )
    parser.add_argument(
        "--ordered",
        action="store_true",
        help="In continuous mode, repeat labels in the given order instead of shuffling each round.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional total sample limit, useful for smoke tests with --continuous.",
    )
    return parser


@dataclass(frozen=True)
class CollectionStep:
    sample_index: int
    label: str
    label_sample_number: int
    is_new_label_group: bool = False


def _collect_one_sample(
    config: CollectionConfig,
    label: str,
    sample_index: int,
    joycon: object | None = None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for sample in sample_stream(
        side=config.side,
        rate_hz=config.rate_hz,
        duration=config.sample_duration,
        mock=config.mock,
        joycon=joycon,
    ):
        rows.append(_sample_to_collection_row(config.session_id, sample_index, label, sample))
    return rows


def _sample_to_collection_row(
    session_id: str,
    sample_index: int,
    label: str,
    sample: SensorSample,
) -> dict[str, object]:
    return {
        "session_id": session_id,
        "sample_index": sample_index,
        "label": label,
        "timestamp": sample.timestamp,
        "hand": sample.hand,
        "acc_x": sample.acc_x,
        "acc_y": sample.acc_y,
        "acc_z": sample.acc_z,
        "gyro_x": sample.gyro_x,
        "gyro_y": sample.gyro_y,
        "gyro_z": sample.gyro_z,
    }


def _prompt_ready(
    config: CollectionConfig,
    step: CollectionStep,
) -> None:
    if config.continuous:
        message = (
            f"[{step.label}] sample {step.sample_index} "
            f"(label count {step.label_sample_number}): get ready"
        )
    else:
        message = (
            f"[{step.label}] sample {step.label_sample_number}/{config.samples_per_label}: "
            "get ready"
        )
    if config.yes:
        print(message)
        return
    input(f"{message}. Press Enter to start countdown.")


def _collection_steps(config: CollectionConfig) -> Iterator[CollectionStep]:
    if config.continuous:
        yield from _continuous_collection_steps(config)
        return

    sample_index = 0
    for label in config.labels:
        for label_sample_number in range(1, config.samples_per_label + 1):
            sample_index += 1
            yield CollectionStep(
                sample_index=sample_index,
                label=label,
                label_sample_number=label_sample_number,
                is_new_label_group=label_sample_number == 1,
            )


def _continuous_collection_steps(config: CollectionConfig) -> Iterator[CollectionStep]:
    sample_index = 0
    label_counts = {label: 0 for label in config.labels}

    while True:
        labels = list(config.labels)
        if config.randomize_labels:
            random.shuffle(labels)

        for label in labels:
            if config.max_samples is not None and sample_index >= config.max_samples:
                return

            sample_index += 1
            label_counts[label] += 1
            yield CollectionStep(
                sample_index=sample_index,
                label=label,
                label_sample_number=label_counts[label],
                is_new_label_group=True,
            )


def _format_saved_message(
    config: CollectionConfig,
    step: CollectionStep,
    row_count: int,
) -> str:
    if config.continuous:
        return (
            f"Saved sample {step.sample_index} "
            f"({step.label}, label count {step.label_sample_number}, {row_count} rows)\n"
        )

    return (
        f"Saved sample {step.sample_index} "
        f"({step.label} {step.label_sample_number}/{config.samples_per_label}, "
        f"{row_count} rows)\n"
    )


def _run_countdown(seconds: float) -> None:
    whole_seconds = int(seconds)
    fractional = seconds - whole_seconds

    for remaining in range(whole_seconds, 0, -1):
        print(f"{remaining}...")
        time.sleep(1)

    if fractional > 0:
        time.sleep(fractional)


def _beep() -> None:
    try:
        import winsound

        winsound.Beep(880, 200)
    except Exception:
        print("\a", end="", flush=True)


def _parse_labels(raw_labels: str) -> tuple[str, ...]:
    return _normalize_labels(tuple(label.strip() for label in raw_labels.split(",")))


def _normalize_labels(labels: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(labels, str):
        labels = tuple(label.strip() for label in labels.split(","))
    normalized = tuple(label.strip() for label in labels if label.strip())
    if not normalized:
        raise ValueError("at least one label is required.")
    return normalized


def _normalize_side(side: str) -> str:
    normalized = side.strip().upper()
    if normalized not in {"R", "L"}:
        raise ValueError("side must be 'R' or 'L'.")
    return normalized


if __name__ == "__main__":
    raise SystemExit(main())
