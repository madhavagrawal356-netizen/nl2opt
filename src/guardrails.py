"""Input, resource and usage limits for running NL2Opt as a shared web app.

Each limit can be raised with an environment variable for a private deployment.
None of these checks executes user input: compact algebra is parsed with ast,
never evaluated, and tables are read as data.
"""

import io
import json
import os
import re
import threading
import time
from contextlib import contextmanager

import pandas as pd
from pyomo import environ as pyo


def _limit(name, default, kind=int):
    try:
        value = kind(os.getenv(name, default))
    except ValueError:
        return kind(default)
    return value if value > 0 else kind(default)


MAX_DESCRIPTION_CHARS = _limit("NL2OPT_MAX_DESCRIPTION_CHARS", 12_000)
MAX_CONTEXT_CHARS = _limit("NL2OPT_MAX_CONTEXT_CHARS", 20_000)
MAX_FILES = _limit("NL2OPT_MAX_FILES", 8)
MAX_FILE_BYTES = _limit("NL2OPT_MAX_FILE_MB", 5) * 1024 * 1024
MAX_TABLE_CELLS = _limit("NL2OPT_MAX_TABLE_CELLS", 1_000_000)
MAX_VARIABLES = _limit("NL2OPT_MAX_VARIABLES", 200_000)
MAX_CONSTRAINTS = _limit("NL2OPT_MAX_CONSTRAINTS", 200_000)
MAX_TIME_LIMIT = _limit("NL2OPT_MAX_TIME_LIMIT", 30.0, float)
MIN_SECONDS_BETWEEN_RUNS = _limit("NL2OPT_MIN_SECONDS_BETWEEN_RUNS", 10.0, float)
MAX_RUNS_PER_HOUR = _limit("NL2OPT_MAX_RUNS_PER_HOUR", 30)
CONCURRENT_RUNS = _limit("NL2OPT_CONCURRENT_RUNS", 2)

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class GuardrailError(ValueError):
    """An input or usage limit was exceeded; the message says which and how to fix it."""


def clean_text(text, *, limit, what, required=True):
    """Strip control characters and enforce a length limit."""
    text = _CONTROL.sub("", text or "").strip()
    if required and not text:
        raise GuardrailError(f"Enter the {what}.")
    if len(text) > limit:
        raise GuardrailError(f"The {what} has {len(text):,} characters; the limit is {limit:,}.")
    return text


def table_name(filename, taken=()):
    """A short identifier for an uploaded file, unique among names already taken."""
    stem = re.sub(r"\.[^.]*$", "", os.path.basename(filename or ""))
    name = re.sub(r"[^0-9a-zA-Z]+", "_", stem).strip("_").lower()[:40] or "table"
    if not name[0].isalpha():
        name = f"t_{name}"
    unique, counter = name, 2
    while unique in taken:
        unique, counter = f"{name}_{counter}", counter + 1
    return unique


def check_table(filename, data):
    """Validate one uploaded CSV or JSON table and return its suffix (".csv" or ".json")."""
    suffix = os.path.splitext(filename or "")[1].casefold()
    if suffix not in {".csv", ".json"}:
        raise GuardrailError(f"{filename}: upload CSV or JSON tables only.")
    if len(data) > MAX_FILE_BYTES:
        raise GuardrailError(f"{filename} is {len(data) / 2**20:.1f} MB; the limit is "
                             f"{MAX_FILE_BYTES // 2**20} MB per file.")
    try:
        if suffix == ".csv":
            frame = pd.read_csv(io.BytesIO(data))
        else:
            records = json.loads(data.decode("utf-8-sig"))
            frame = pd.DataFrame(records if isinstance(records, list) else [records])
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as error:
        raise GuardrailError(f"{filename} could not be read as {suffix[1:].upper()}: {error}") from None
    if frame.empty or not len(frame.columns):
        raise GuardrailError(f"{filename} has no rows.")
    if frame.size > MAX_TABLE_CELLS:
        raise GuardrailError(f"{filename} has {frame.size:,} cells; the limit is {MAX_TABLE_CELLS:,}.")
    return suffix


def check_uploads(files):
    """files: (filename, bytes) pairs. Returns (table name, suffix, bytes) triples."""
    if len(files) > MAX_FILES:
        raise GuardrailError(f"Upload at most {MAX_FILES} tables.")
    checked, taken = [], set()
    for filename, data in files:
        suffix = check_table(filename, data)
        name = table_name(filename, taken)
        taken.add(name)
        checked.append((name, suffix, data))
    return checked


def check_model_size(model):
    """Refuse to hand an oversized model to the shared solver."""
    variables = sum(1 for _ in model.component_data_objects(pyo.Var, active=True))
    constraints = sum(1 for _ in model.component_data_objects(pyo.Constraint, active=True))
    if variables > MAX_VARIABLES or constraints > MAX_CONSTRAINTS:
        raise GuardrailError(f"The model has {variables:,} variables and {constraints:,} constraints; this "
                             f"server solves up to {MAX_VARIABLES:,} and {MAX_CONSTRAINTS:,}.")
    return {"variables": variables, "constraints": constraints}


def clamp_time_limit(seconds):
    return min(max(float(seconds), 1.0), MAX_TIME_LIMIT)


class RateLimiter:
    """Per-session pacing: a minimum gap between runs and a cap per rolling hour."""

    def __init__(self, *, min_gap=None, per_hour=None, clock=time.monotonic):
        self.min_gap = MIN_SECONDS_BETWEEN_RUNS if min_gap is None else min_gap
        self.per_hour = MAX_RUNS_PER_HOUR if per_hour is None else per_hour
        self.clock = clock
        self.starts = []

    def check(self):
        now = self.clock()
        self.starts = [start for start in self.starts if now - start < 3600]
        if self.starts and now - self.starts[-1] < self.min_gap:
            raise GuardrailError(f"Wait {self.min_gap - (now - self.starts[-1]):.0f} s before the next run.")
        if len(self.starts) >= self.per_hour:
            raise GuardrailError(f"This session reached {self.per_hour} runs in an hour; try again later.")
        self.starts.append(now)


_SLOTS = threading.BoundedSemaphore(CONCURRENT_RUNS)


@contextmanager
def run_slot(wait=30):
    """Limit concurrent formulate-and-solve runs on one server process."""
    if not _SLOTS.acquire(timeout=wait):
        raise GuardrailError("The server is busy with other runs; try again in a minute.")
    try:
        yield
    finally:
        _SLOTS.release()


def redact(text, secret):
    """Remove a secret (such as an API key) from text shown to the user or logged."""
    secret = (secret or "").strip()
    return text.replace(secret, "***") if len(secret) >= 4 else text
