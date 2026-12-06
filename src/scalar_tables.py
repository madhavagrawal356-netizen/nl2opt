"""Read explicitly headerless CSV tables of named scalar inputs."""

import csv
import math
from pathlib import Path


def read_scalar_table(path, *, expected=None):
    """Read every row, including the first; optionally require known metadata."""
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("A key-value input must be a CSV file.")
    values = {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source, strict=True)
            for row in reader:
                if not row:
                    continue
                line = reader.line_num
                if len(row) != 2 or not row[0].strip():
                    raise ValueError(f"Key-value CSV row {line} must contain a key and one value.")
                key = row[0].strip()
                if key in values:
                    raise ValueError(f"Duplicate key {key!r} at key-value CSV row {line}.")
                try:
                    value = float(row[1])
                except ValueError as error:
                    raise ValueError(f"Key-value CSV row {line} must contain a finite number.") from error
                if not math.isfinite(value):
                    raise ValueError(f"Key-value CSV row {line} must contain a finite number.")
                if expected is not None and expected.get(key) != value:
                    raise ValueError("Key-value data does not match the declared benchmark metadata.")
                values[key] = value
    except csv.Error as error:
        raise ValueError(f"Invalid key-value CSV: {error}.") from error
    if not values:
        raise ValueError("Key-value CSV is empty.")
    if expected is not None and values != expected:
        raise ValueError("Key-value data does not match the declared benchmark metadata.")
    return values


def benchmark_scalar_sources(paths, parameters):
    """Recognize a headerless file only if all its rows exactly match metadata."""
    expected = {}
    for key, raw_value in parameters.items():
        if isinstance(raw_value, bool):
            continue
        try:
            value = float(raw_value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(value):
            expected[key] = value
    if not expected:
        return {}

    matches = {}
    for name, path in paths.items():
        try:
            read_scalar_table(path, expected=expected)
        except ValueError:
            continue
        matches[name] = path
    return matches
