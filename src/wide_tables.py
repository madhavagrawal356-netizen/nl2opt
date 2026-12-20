"""Validate a wide-table mapping and materialize normal, file-backed data."""

import csv
import hashlib
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from pandas import read_csv, read_json, to_numeric
from pydantic import BaseModel, ConfigDict, Field, ValidationError


WIDE_TABLE_PROMPT = """Identify wide matrices in the supplied table catalog. Do not
formulate the optimization problem. A wide matrix has value columns whose
HEADERS are members of the same index dimension (e.g. agent IDs A001, A002).
Independent attributes such as capacity and efficiency are not a matrix.
Use the provided descriptions and headers. If not clear, leave the table alone.
Classify every eligible source exactly once in unpivot or unchanged. Tables with
the same indexed headers usually both need reshaping; do not stop after the
first matrix. Use the same new index column name for a shared dimension.
Return only JSON: {"unpivot": [{"source": "rates", "row_columns": ["task_id"],
"value_columns": ["A001", "A002"], "column_index": "agent_id",
"value_column": "rate"}], "unchanged": ["settings"]}. Use exactly the available
source and column names; list every original column in either the row keys
(row_columns) or the coefficient headers (value_columns). Name the new value
column after what the source measures. Use the identifier name used by other
tables for the same dimension if known. Never output paths, data rows, or math."""


class WideTableMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    row_columns: list[str] = Field(min_length=1)
    value_columns: list[str] = Field(min_length=2)
    column_index: str = Field(min_length=1)
    value_column: str = Field(min_length=1)


class WideTablePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    unpivot: list[WideTableMapping]
    unchanged: list[str]


def _check_plan(plan, tables):
    seen = set(plan.unchanged)
    if len(seen) != len(plan.unchanged) or not seen <= tables.keys():
        raise ValueError("unchanged must list only eligible sources, without duplicates.")
    for mapping in plan.unpivot:
        name = mapping.source
        if name not in tables or name in seen:
            raise ValueError(f"Use an eligible table only once; got {name!r}.")
        seen.add(name)
        headers = tables[name]["columns"]
        provided = [*mapping.row_columns, *mapping.value_columns]
        if len(provided) != len(set(provided)) or set(provided) != set(headers):
            raise ValueError(f"{name!r}: assign each existing column exactly once. Columns: {headers}.")
        new = (mapping.column_index, mapping.value_column)
        if len(set(new)) != 2 or any(not column.strip() or column in headers for column in new):
            raise ValueError(f"{name!r}: choose two distinct new column names, not existing headers.")
    missing = tables.keys() - seen
    if missing:
        raise ValueError(f"Classify each eligible source in unpivot or unchanged. Missing: {sorted(missing)}.")


def _confirmed_csv_mappings(paths, catalog, eligible):
    """Recognize matrices whose headers exactly match a companion CSV dimension."""
    candidates = {name: table for name, table in eligible.items() if Path(paths[name]).suffix.lower() == ".csv"}
    if not candidates or len(catalog) < 2:
        return []
    max_width = max(len(table["columns"]) for table in candidates.values())
    dimensions = {}
    for entry in catalog:
        name = entry["name"]
        if Path(paths[name]).suffix.lower() != ".csv":
            continue
        try:
            # A matching dimension has one row per coefficient header; a
            # longer table cannot be the companion dimension.
            sample = read_csv(paths[name], dtype=str, keep_default_na=False, nrows=max_width)
        except (OSError, ValueError):
            continue
        if not 2 <= len(sample) < max_width:
            continue
        for column in sample:
            labels = frozenset(sample[column])
            if len(labels) == len(sample) and all(label.strip() for label in labels):
                dimensions.setdefault(labels, set()).add((name, column))

    confirmed = []
    for name, entry in candidates.items():
        headers = entry["columns"]
        choices = {
            (row_key, column)
            for row_key in headers
            for companion, column in dimensions.get(frozenset(headers) - {row_key}, ())
            if companion != name and column not in headers
        }
        if len(choices) != 1:
            continue
        row_key, column = next(iter(choices))
        value_columns = [header for header in headers if header != row_key]
        try:
            table = read_csv(paths[name], dtype=str, keep_default_na=False)
            keys = table[row_key]
            if table.empty or not keys.is_unique or not keys.str.strip().ne("").all():
                continue
            if not all(table[header].pipe(to_numeric, errors="coerce").map(isfinite).all()
                       for header in value_columns):
                continue
        except (KeyError, OSError, ValueError):
            continue
        value = name
        while value in {*headers, column}:
            value += "_value"
        confirmed.append(WideTableMapping(source=name, row_columns=[row_key], value_columns=value_columns,
                                          column_index=column, value_column=value))
    return confirmed


def _materialize(path, mapping, directory):
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as source:
            header = next(csv.reader(source), [])
        if len(header) != len(set(header)):
            raise ValueError(f"Wide table {mapping.source!r} has duplicate CSV headers.")
        table = read_csv(path, dtype=str, keep_default_na=False)
    else:
        table = read_json(path, dtype=False, convert_dates=False)

    table.columns = table.columns.map(str)
    if set(table.columns) != set(mapping.row_columns + mapping.value_columns):
        raise ValueError(f"Wide table {mapping.source!r} changed after its header was registered.")
    long = table.melt(
        id_vars=mapping.row_columns, value_vars=mapping.value_columns,
        var_name=mapping.column_index, value_name=mapping.value_column,
    )
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as output:
        temporary = Path(output.name)
    try:
        long.to_csv(temporary, index=False, encoding="utf-8")
        with temporary.open("rb") as contents:
            digest = hashlib.file_digest(contents, "sha256").hexdigest()
        destination = directory / f"wide-{digest}.csv"
        if not destination.exists():
            temporary.replace(destination)
        return destination
    finally:
        temporary.unlink(missing_ok=True)


def prepare_wide_tables(description, paths, catalog, context, *, request, directory, infer_from_tables=False):
    """Return prepared paths and a factual note for the existing formulation request."""
    eligible = {entry["name"]: entry for entry in catalog if len(entry["columns"]) >= 3}
    mappings = _confirmed_csv_mappings(paths, catalog, eligible) if infer_from_tables else []
    for mapping in mappings:
        del eligible[mapping.source]
    if eligible:
        mappings.extend(_plan_wide_tables(description, catalog, context, eligible, mappings, request))
    if not mappings:
        return paths, ""

    prepared = dict(paths)
    for mapping in mappings:
        prepared[mapping.source] = _materialize(Path(paths[mapping.source]), mapping, directory)
    notes = [
        {
            "source": mapping.source,
            "retained_columns": mapping.row_columns,
            "index_column": mapping.column_index,
            "value_column": mapping.value_column,
            "parameter_data_columns": [*mapping.row_columns, mapping.column_index, mapping.value_column],
            "index_members_from_original_headers": mapping.value_columns,
        }
        for mapping in mappings
    ]
    return prepared, json.dumps(notes, ensure_ascii=False)


def _plan_wide_tables(description, catalog, context, eligible, confirmed_mappings, request):
    confirmed_names = {mapping.source for mapping in confirmed_mappings}
    layouts = {}
    for name, table in eligible.items():
        layouts.setdefault(tuple(sorted(table["columns"])), []).append(name)
    original = {
        "problem": description,
        "reference_context": context,
        "data_catalog": [entry for entry in catalog if entry["name"] not in confirmed_names],
        "eligible_sources": sorted(eligible),
        "sources_with_matching_headers": [names for names in layouts.values() if len(names) > 1],
    }
    if confirmed_names:
        original["already_mapped_do_not_classify"] = sorted(confirmed_names)
    payload = original
    for _ in range(2):
        raw = request(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        try:
            plan = WideTablePlan.model_validate_json(raw or "")
            if confirmed_names:
                plan = plan.model_copy(update={
                    "unpivot": [mapping for mapping in plan.unpivot if mapping.source not in confirmed_names],
                    "unchanged": [name for name in plan.unchanged if name not in confirmed_names],
                })
            _check_plan(plan, eligible)
            return plan.unpivot
        except (ValidationError, ValueError) as error:
            payload = {**original, "mapping_error": str(error), "previous_mapping": (raw or "")[:2000]}
    # An unusable optional reshape must not block existing long-table workflows.
    return []
