"""Read Joy-Con motion sensor samples.

This module can be imported by later project stages, and it can also be run
directly from the command line:

    python src/sensor_reader.py --side R --duration 10 --rate 30
    python src/sensor_reader.py --mock --duration 1 --rate 5
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CSV_FIELDS = [
    "timestamp",
    "hand",
    "acc_x",
    "acc_y",
    "acc_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
    "button_state",
]


class SensorReaderError(RuntimeError):
    """Base error for sensor reader failures."""


class JoyConDependencyError(SensorReaderError):
    """Raised when joycon-python is not available."""


class JoyConConnectionError(SensorReaderError):
    """Raised when the Joy-Con cannot be found or opened."""


@dataclass(frozen=True)
class SensorSample:
    """One normalized Joy-Con sensor sample."""

    timestamp: float
    hand: str
    acc_x: float
    acc_y: float
    acc_z: float
    gyro_x: float
    gyro_y: float
    gyro_z: float
    button_state: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "hand": self.hand,
            "acc_x": self.acc_x,
            "acc_y": self.acc_y,
            "acc_z": self.acc_z,
            "gyro_x": self.gyro_x,
            "gyro_y": self.gyro_y,
            "gyro_z": self.gyro_z,
            "button_state": dict(self.button_state),
        }

    def to_csv_row(self) -> dict[str, Any]:
        row = self.to_dict()
        row["button_state"] = json.dumps(
            row["button_state"], ensure_ascii=False, separators=(",", ":")
        )
        return row


def connect_joycon(side: str = "R") -> Any:
    """Connect to one Joy-Con and return a pyjoycon.JoyCon instance.

    Args:
        side: "R" for right Joy-Con or "L" for left Joy-Con.

    Raises:
        JoyConDependencyError: joycon-python cannot be imported.
        JoyConConnectionError: the requested Joy-Con cannot be found/opened.
    """

    normalized_side = _normalize_side(side)

    try:
        from pyjoycon import JoyCon, get_L_id, get_R_id
    except ModuleNotFoundError as exc:
        raise JoyConDependencyError(
            "joycon-python is not installed. Install dependencies with "
            "`python -m pip install -r requirements.txt`. If installation fails "
            "on Python 3.14, create a Python 3.10 or 3.11 virtual environment."
        ) from exc
    except ImportError as exc:
        raise JoyConDependencyError(
            "pyjoycon was found, but the expected joycon-python API was not "
            "available. Reinstall with `python -m pip install joycon-python hidapi pyglm`."
        ) from exc

    get_id = get_R_id if normalized_side == "R" else get_L_id

    try:
        joycon_id = get_id()
    except Exception as exc:  # pragma: no cover - depends on local Bluetooth/HID.
        raise JoyConConnectionError(
            f"Failed to scan for the {normalized_side} Joy-Con. Check Bluetooth "
            "pairing, battery level, and whether another app is using the device."
        ) from exc

    if not joycon_id:
        raise JoyConConnectionError(
            f"No {normalized_side} Joy-Con was found. Pair it in the OS Bluetooth "
            "settings first, then run this command again."
        )

    try:
        return JoyCon(*joycon_id)
    except Exception as exc:  # pragma: no cover - depends on local Bluetooth/HID.
        raise JoyConConnectionError(
            f"Found the {normalized_side} Joy-Con but could not open it. Reconnect "
            "Bluetooth and confirm that no other process is using the device."
        ) from exc


def read_sample(joycon: Any, hand: str) -> SensorSample:
    """Read and normalize one sample from an already-connected Joy-Con."""

    normalized_hand = _normalize_side(hand)

    try:
        status = joycon.get_status()
    except AttributeError as exc:
        raise SensorReaderError("The joycon object does not provide get_status().") from exc
    except Exception as exc:  # pragma: no cover - depends on local Bluetooth/HID.
        raise SensorReaderError("Failed to read Joy-Con status.") from exc

    accel = _extract_vector(status, "accel", aliases=("accelerometer", "acc"))
    gyro = _extract_vector(status, "gyro", aliases=("gyroscope",))
    buttons = _extract_buttons(status)

    return SensorSample(
        timestamp=time.time(),
        hand=normalized_hand,
        acc_x=accel[0],
        acc_y=accel[1],
        acc_z=accel[2],
        gyro_x=gyro[0],
        gyro_y=gyro[1],
        gyro_z=gyro[2],
        button_state=buttons,
    )


def sample_stream(
    side: str = "R",
    rate_hz: float = 60.0,
    duration: float | None = None,
    mock: bool = False,
    joycon: Any | None = None,
) -> Iterator[SensorSample]:
    """Yield sensor samples at a target rate.

    Args:
        side: "R" or "L".
        rate_hz: Target sampling rate in Hz.
        duration: Optional duration in seconds. None means run forever.
        mock: Generate fake samples instead of connecting to hardware.
        joycon: Optional pre-connected Joy-Con object for tests/integration.
    """

    normalized_side = _normalize_side(side)

    if rate_hz <= 0:
        raise ValueError("rate_hz must be greater than 0.")
    if duration is not None and duration < 0:
        raise ValueError("duration must be non-negative or None.")

    interval = 1.0 / rate_hz
    started_at = time.perf_counter()
    next_tick = started_at
    connected_joycon = None if mock else joycon or connect_joycon(normalized_side)

    while True:
        elapsed = time.perf_counter() - started_at
        if duration is not None and elapsed >= duration:
            return

        if mock:
            yield _mock_sample(normalized_side, elapsed)
        else:
            yield read_sample(connected_joycon, normalized_side)

        next_tick += interval
        sleep_for = next_tick - time.perf_counter()
        if sleep_for > 0:
            time.sleep(sleep_for)
        else:
            next_tick = time.perf_counter()


def write_samples_csv(
    samples: Iterable[SensorSample],
    csv_path: str | Path,
    append: bool = False,
) -> int:
    """Write samples to CSV and return the number of written rows."""

    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_has_rows = path.exists() and path.stat().st_size > 0
    mode = "a" if append else "w"
    count = 0

    with path.open(mode, newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        if not append or not file_has_rows:
            writer.writeheader()
        for sample in samples:
            writer.writerow(sample.to_csv_row())
            count += 1

    return count


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        stream = sample_stream(
            side=args.side,
            rate_hz=args.rate,
            duration=args.duration,
            mock=args.mock,
        )

        csv_file = None
        csv_writer = None
        if args.csv:
            csv_path = Path(args.csv)
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            file_has_rows = csv_path.exists() and csv_path.stat().st_size > 0
            csv_file = csv_path.open(
                "a" if args.append else "w", newline="", encoding="utf-8"
            )
            csv_writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            if not args.append or not file_has_rows:
                csv_writer.writeheader()

        try:
            for sample in stream:
                print(_format_sample(sample), flush=True)
                if csv_writer is not None:
                    csv_writer.writerow(sample.to_csv_row())
                    csv_file.flush()
        finally:
            if csv_file is not None:
                csv_file.close()

    except KeyboardInterrupt:
        print("\nStopped by user.", file=sys.stderr)
        return 0
    except (SensorReaderError, ValueError) as exc:
        print(f"sensor_reader error: {exc}", file=sys.stderr)
        if not args.mock:
            print(
                "Tip: run `python src/sensor_reader.py --mock --duration 1 --rate 5` "
                "to verify the Python script without Joy-Con hardware.",
                file=sys.stderr,
            )
        return 2

    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read Nintendo Joy-Con accelerometer, gyroscope, and button data."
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
        help="Target sample rate in Hz. Defaults to 60.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Seconds to run. Omit to run until Ctrl+C.",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional CSV output path, for example data/raw/right_hand.csv.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to --csv instead of overwriting it.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Generate fake samples without connecting to a Joy-Con.",
    )
    return parser


def _normalize_side(side: str) -> str:
    normalized = side.strip().upper()
    if normalized not in {"R", "L"}:
        raise ValueError("side must be 'R' or 'L'.")
    return normalized


def _extract_vector(
    status: Mapping[str, Any],
    key: str,
    aliases: Sequence[str] = (),
) -> tuple[float, float, float]:
    value = None
    for candidate in (key, *aliases):
        if candidate in status:
            value = status[candidate]
            break

    if value is None:
        raise SensorReaderError(
            f"Joy-Con status did not include {key!r}. Available keys: {sorted(status)}"
        )

    if isinstance(value, Mapping):
        return (
            _number_from_mapping(value, "x", "X", 0),
            _number_from_mapping(value, "y", "Y", 1),
            _number_from_mapping(value, "z", "Z", 2),
        )

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) < 3:
            raise SensorReaderError(f"Joy-Con {key!r} vector has fewer than 3 values.")
        return (float(value[0]), float(value[1]), float(value[2]))

    if all(hasattr(value, axis) for axis in ("x", "y", "z")):
        return (float(value.x), float(value.y), float(value.z))

    raise SensorReaderError(f"Unsupported Joy-Con {key!r} value shape: {type(value)!r}")


def _number_from_mapping(
    value: Mapping[Any, Any],
    lower_key: str,
    upper_key: str,
    index_key: int,
) -> float:
    for key in (lower_key, upper_key, index_key, str(index_key)):
        if key in value:
            return float(value[key])
    raise SensorReaderError(f"Vector mapping is missing {lower_key}/{upper_key}.")


def _extract_buttons(status: Mapping[str, Any]) -> Mapping[str, Any]:
    buttons = status.get("buttons", {})
    if isinstance(buttons, Mapping):
        return _json_safe_mapping(buttons)
    return {"raw": str(buttons)}


def _json_safe_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, item in value.items():
        if isinstance(item, Mapping):
            safe[str(key)] = _json_safe_mapping(item)
        elif isinstance(item, (list, tuple)):
            safe[str(key)] = [
                nested if isinstance(nested, (str, int, float, bool, type(None))) else str(nested)
                for nested in item
            ]
        elif isinstance(item, (str, int, float, bool, type(None))):
            safe[str(key)] = item
        else:
            safe[str(key)] = str(item)
    return safe


def _mock_sample(hand: str, elapsed: float) -> SensorSample:
    phase = elapsed * math.tau
    jitter = lambda scale: random.uniform(-scale, scale)

    return SensorSample(
        timestamp=time.time(),
        hand=hand,
        acc_x=math.sin(phase) * 0.9 + jitter(0.03),
        acc_y=math.cos(phase * 0.7) * 0.45 + jitter(0.03),
        acc_z=1.0 + math.sin(phase * 0.35) * 0.2 + jitter(0.02),
        gyro_x=math.sin(phase * 1.3) * 120.0 + jitter(2.0),
        gyro_y=math.cos(phase * 1.1) * 90.0 + jitter(2.0),
        gyro_z=math.sin(phase * 0.8) * 60.0 + jitter(2.0),
        button_state={
            "mock": True,
            "a": int((elapsed % 2.0) < 0.1),
            "b": 0,
            "x": 0,
            "y": 0,
        },
    )


def _format_sample(sample: SensorSample) -> str:
    buttons = json.dumps(sample.button_state, ensure_ascii=False, separators=(",", ":"))
    return (
        f"{sample.timestamp:.6f} hand={sample.hand} "
        f"acc=({sample.acc_x:.4f},{sample.acc_y:.4f},{sample.acc_z:.4f}) "
        f"gyro=({sample.gyro_x:.4f},{sample.gyro_y:.4f},{sample.gyro_z:.4f}) "
        f"buttons={buttons}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
