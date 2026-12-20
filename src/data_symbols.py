"""Declare data-backed sets, parameters and relations without the language model.

The model references these names in its expressions. Python owns every file
binding, so a draft cannot pair a parameter with the wrong key or value columns.
"""

import keyword
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from pandas import read_csv, read_json, to_numeric


# 'package[o]' as an index: the member a parameter names (see the compiler).
_LOOKUP = re.compile(r"([A-Za-z_]\w*)\[([^\[\]]+)\]")

DATA_SYMBOLS_NOTE = (
    "These symbols are already declared from the data files. Reference them by their exact keys, e.g. "
    "cost[i,j] for a parameter whose index_sets are two sets; do not declare them again or bind data "
    "files yourself. Declare the decision variables (plain names such as x; indices go in index_sets), "
    "objective and constraints. Add only scalar parameters or short inline sets for values stated in "
    "the text. A relation "
    "lists the only valid index combinations: sum over it with a filter, e.g. "
    "sum(x[i,j] for j in J if (i,j) in R). A parameter is 0 for combinations missing from its table."
)


def _identifier(name):
    name = re.sub(r"\W", "_", str(name).strip()) or "symbol"
    if name[0].isdigit():
        name = f"n{name}"
    if keyword.iskeyword(name) or name in {"sum", "objective"}:
        name += "_"
    return name


def _id_like(column):
    return bool(re.search(r"(?i)(?:^|_)id$", column)) or column.endswith(("ID", "Id"))


def _dimension(column):
    base = re.sub(r"(?i)_id$", "", column)
    base = re.sub(r"(?:ID|Id)$", "", base)
    return _identifier(base or column)


def _numeric(series):
    values = to_numeric(series, errors="coerce")
    return len(values) > 0 and bool(values.notna().all()) and bool(values.map(math.isfinite).all())


def _read(path, file_format):
    try:
        if file_format == "csv":
            table = read_csv(path, dtype=str, keep_default_na=False)
        else:
            table = read_json(path, dtype=False, convert_dates=False)
    except (OSError, ValueError):
        return None
    table.columns = table.columns.map(str)
    return table


def _names_table(column, source):
    """option_id in a table named options (or Task_Modes for Mode_ID)."""
    if not source:
        return False
    dimension, table = _dimension(column).lower(), str(source).lower()
    return any(table == form or table.endswith("_" + form) for form in (dimension, dimension + "s", dimension + "es"))


def _name_forms(name):
    """Case-, underscore- and plural-insensitive spellings of a set name."""
    base = str(name).lower().replace("_", "")
    forms = {base}
    for suffix in ("es", "s"):
        if base.endswith(suffix) and len(base) > len(suffix) + 2:
            forms.add(base[:-len(suffix)])
    return forms


def _key(table, source=None):
    """Return the identifying columns, [] for a single row of scalars, or None."""
    columns = list(table.columns)
    named = [column for column in columns if _id_like(column)]
    if len(table) == 1 and not named:
        return []
    labels = [column for column in columns if column in named or not _numeric(table[column])]
    if named and not table.duplicated(named).any():
        # options(option_id, package_id, profit): the table's own identifier names each
        # row, so profit is per option and package_id refers to another table's rows.
        own = [column for column in named if _names_table(column, source)]
        if len(named) > 1 and len(own) == 1 and not table.duplicated(own).any():
            return own
        return named
    if labels and not table.duplicated(labels).any():
        # labor_rates(task_code, task_description, rate): the first label already names
        # each row; the description describes it rather than indexing the rate.
        if len(labels) > 1 and not table.duplicated(labels[:1]).any():
            return labels[:1]
        return labels
    for size in range(1, len(columns) + 1):
        if not table.duplicated(columns[:size]).any():
            return columns[:size]
    return None


@dataclass
class DataSymbols:
    sets: list
    parameters: list
    relations: list
    data_sources: list
    summary: dict
    set_aliases: dict
    parameter_aliases: dict
    relation_aliases: dict

    @property
    def kinds(self):
        """Symbol kinds for compact-expression expansion; a relation carries its index sets."""
        return {**{item["name"]: ("relation", list(item["index_sets"])) for item in self.relations},
                **{item["name"]: "parameter" for item in self.parameters}}

    @property
    def index_sets(self):
        """Index sets of data-backed parameters, for loops that leave the set implicit."""
        return {item["name"]: list(item["index_sets"]) for item in self.parameters}

    def apply(self, draft):
        """Merge generated declarations into a draft; leave malformed drafts to validation."""
        if not isinstance(draft, dict):
            return draft
        try:
            return self._apply(deepcopy(draft))
        except (AttributeError, KeyError, TypeError, ValueError):
            return draft

    def _alias(self, group, item):
        source = item.get("data_source")
        if not isinstance(source, str):
            return None
        if group == "sets":
            return self.set_aliases.get((source, item.get("data_column")))
        columns = item.get("data_columns") or []
        if group == "parameters":
            return self.parameter_aliases.get((source, columns[-1])) if columns else None
        return self.relation_aliases.get((source, frozenset(columns)))

    def _apply(self, draft):
        generated = {"sets": {item["name"]: item for item in self.sets},
                     "parameters": {item["name"]: item for item in self.parameters},
                     "relations": {item["name"]: item for item in self.relations}}
        renames = {"sets": {}, "parameters": {}, "relations": {}}
        orders = {"parameters": {}, "relations": {}}
        for group in ("sets", "parameters", "relations"):
            kept = []
            for item in draft.get(group) or []:
                name = item.get("name") if isinstance(item, dict) else None
                target = self._alias(group, item) if name is not None else None
                if target is not None:
                    if group != "sets":
                        declared = [renames["sets"].get(axis, axis) for axis in item.get("index_sets") or []]
                        expected = generated[group][target]["index_sets"]
                        if (declared != expected and sorted(declared) == sorted(expected)
                                and len(set(expected)) == len(expected)):
                            orders[group][name] = [declared.index(axis) for axis in expected]
                    renames[group][name] = target
                    continue
                if name in generated[group] and item.get("data_source") is None:
                    continue  # The data-backed declaration takes precedence.
                if group == "sets" and isinstance(name, str) and item.get("data_source") is None:
                    # An inline 'products' or 'Markets' restates the data-backed 'product' or 'market'.
                    matches = [other for other in generated["sets"] if _name_forms(other) & _name_forms(name)]
                    if len(matches) == 1:
                        renames["sets"][name] = matches[0]
                        continue
                kept.append(item)
            draft[group] = kept

        def rename_sets(names):
            return [renames["sets"].get(name, name) for name in names] if isinstance(names, list) else names

        def reorder(group, name, indices):
            order = orders[group].get(name)
            if order is None or not isinstance(indices, list) or len(indices) != len(order):
                return indices
            return [indices[position] for position in order]

        used = {"sets": set(), "parameters": set(), "relations": set()}

        def lookup(index):
            """y[package[o]]: the parameter inside a lookup index is used, renamed and reordered too."""
            match = _LOOKUP.fullmatch(index) if isinstance(index, str) else None
            if match is None:
                return index
            original = match.group(1)
            inner = reorder("parameters", original, [part.strip() for part in match.group(2).split(",")])
            name = renames["parameters"].get(original, original)
            used["parameters"].add(name)
            return f"{name}[{','.join(inner)}]"

        def visit(node):
            if not isinstance(node, dict):
                return
            kind = node.get("type")
            if kind == "parameter":
                original = node.get("name")
                if "indices" in node:
                    node["indices"] = reorder("parameters", original, node["indices"])
                node["name"] = renames["parameters"].get(original, original)
                used["parameters"].add(node["name"])
            if kind in ("parameter", "variable") and isinstance(node.get("indices"), list):
                node["indices"] = [lookup(index) for index in node["indices"]]
            if kind == "sum":
                node["index_set"] = renames["sets"].get(node.get("index_set"), node.get("index_set"))
                used["sets"].add(node["index_set"])
                relation = node.get("relation_filter")
                if isinstance(relation, dict):
                    original = relation.get("relation")
                    if "indices" in relation:
                        relation["indices"] = reorder("relations", original, relation["indices"])
                    relation["relation"] = renames["relations"].get(original, original)
                    used["relations"].add(relation["relation"])
            for child in ("left", "right", "expression"):
                visit(node.get(child))
            for condition in node.get("conditions") or []:
                visit(condition)

        for group in ("parameters", "variables", "relations", "constraints"):
            for item in draft.get(group) or []:
                if isinstance(item, dict) and "index_sets" in item:
                    item["index_sets"] = rename_sets(item["index_sets"])
        objective = draft.get("objective")
        if isinstance(objective, dict):
            visit(objective.get("expression"))
        for item in draft.get("constraints") or []:
            if isinstance(item, dict):
                visit(item.get("expression"))
                for condition in item.get("conditions") or []:
                    visit(condition)

        declared = {group: {item.get("name") for item in draft.get(group) or [] if isinstance(item, dict)}
                    for group in ("sets", "parameters", "relations")}
        for group in ("parameters", "relations"):
            additions = [generated[group][name] for name in sorted(used[group] - declared[group])
                         if name in generated[group]]
            draft[group] = [*draft.get(group, []), *deepcopy(additions)]
        for group in ("parameters", "variables", "relations", "constraints"):
            for item in draft.get(group) or []:
                if isinstance(item, dict) and isinstance(item.get("index_sets"), list):
                    used["sets"].update(item["index_sets"])
        additions = [generated["sets"][name] for name in sorted(used["sets"] - declared["sets"])
                     if name in generated["sets"]]
        draft["sets"] = [*draft.get("sets", []), *deepcopy(additions)]

        needed = {item.get("data_source") for group in ("sets", "parameters", "relations")
                  for item in draft[group] if isinstance(item, dict) and item.get("data_source")}
        sources = [item for item in draft.get("data_sources") or []
                   if isinstance(item, dict) and item.get("name") in needed]
        present = {item["name"] for item in sources}
        sources += [dict(item) for item in self.data_sources if item["name"] in needed - present]
        draft["data_sources"] = sources

        # Constraint labels are not referenced; keep them distinct from data symbols.
        taken = {item.get("name") for group in ("sets", "parameters", "variables", "relations")
                 for item in draft.get(group) or [] if isinstance(item, dict)}
        for item in draft.get("constraints") or []:
            if isinstance(item, dict) and item.get("name") in taken:
                base, suffix = item["name"], 2
                while f"{base}_{suffix}" in taken:
                    suffix += 1
                item["name"] = f"{base}_{suffix}"
            if isinstance(item, dict):
                taken.add(item.get("name"))
        return draft


def infer_data_symbols(paths, catalog, scalar_inputs=None):
    """Derive declarations from local tables; the catalog supplies catalog-facing names."""
    tables, entries = {}, {}
    for entry in catalog:
        table = _read(Path(paths[entry["name"]]), entry["format"])
        if table is not None and not table.empty:
            tables[entry["name"]] = table
            entries[entry["name"]] = entry
    keys = {name: _key(table, name) for name, table in tables.items()}
    if not tables and not scalar_inputs:
        return None
    # Identifier columns outside the key refer to other tables' rows; without any
    # identifier columns, text columns outside the key describe the keyed row.
    def references(table, key):
        if any(_id_like(column) for column in table.columns):
            return [column for column in table.columns if _id_like(column) and column not in key]
        return [column for column in table.columns if column not in key and not _numeric(table[column])]

    foreign = {name: references(tables[name], key) for name, key in keys.items() if key}

    # One set per key dimension, from the column with the most labels.
    candidates = {}
    for name, key in keys.items():
        for column in [*(key or []), *foreign.get(name, [])]:
            labels = tables[name][column]
            candidates.setdefault(_dimension(column), []).append(
                (labels.nunique(), key == [column], name, column))
    sets, set_aliases, sizes, summary_sets = [], {}, {}, {}
    for dimension, options in candidates.items():
        count, _, source, column = max(options, key=lambda option: (option[0], option[1]))
        sets.append({"name": dimension, "elements": [], "data_source": source, "data_column": column})
        sizes[dimension] = count
        summary_sets[dimension] = {"labels": count, "source": f"{source}.{column}"}
        for _, _, table, table_column in options:
            set_aliases[(table, table_column)] = dimension
    taken = set(sizes)

    def claim(name, fallback):
        name = _identifier(name)
        if name in taken:
            name = _identifier(fallback)
        base, suffix = name, 2
        while name in taken:
            name, suffix = f"{base}_{suffix}", suffix + 1
        taken.add(name)
        return name

    parameters, parameter_aliases, summary_parameters, relation_tables = [], {}, {}, []
    for source, key in keys.items():
        if key is None:
            continue
        table = tables[source]
        axes = [_dimension(column) for column in key]
        references = foreign.get(source, [])
        values = [column for column in table.columns
                  if column not in key and column not in references and _numeric(table[column])]
        for column in values:
            # A reshaped matrix names its value column after the table, e.g. product.product.
            name = claim(column, f"{column}_value" if column == source else f"{source}_{column}")
            parameters.append({"name": name, "index_sets": axes, "values": [], "data_source": source,
                               "data_columns": [*key, column]})
            parameter_aliases[(source, column)] = name
            # Provenance only: table values stay local, as with the data catalog.
            summary_parameters[name] = {"index_sets": axes, "source": f"{source}.{column}"}
        if references:
            # Each row links its key to the rows it references: (option, package) in options.
            linked = [column for column in table.columns if column in key or column in references]
            linked_axes = [_dimension(column) for column in linked]
            relation_tables.append((source, linked, linked_axes, len(table),
                                    math.prod(sizes[axis] for axis in linked_axes)))
        elif len(key) >= 2:
            complete = math.prod(sizes[axis] for axis in axes)
            if not values or len(table) < complete:
                relation_tables.append((source, key, axes, len(table), complete))

    relations, relation_aliases, summary_relations = [], {}, {}
    for source, key, axes, rows, complete in relation_tables:
        name = claim(source, f"{source}_keys")
        relations.append({"name": name, "index_sets": axes, "data_source": source, "data_columns": list(key)})
        relation_aliases[(source, frozenset(key))] = name
        summary_relations[name] = {"index_sets": axes, "listed_combinations": rows,
                                   "possible_combinations": complete, "source": source}

    for source, values in (scalar_inputs or {}).items():
        for key, value in values.items():
            name = claim(key, f"{source}_{key}")
            parameters.append({"name": name, "index_sets": [], "values": [{"indices": [], "value": value}],
                               "data_source": None, "data_columns": []})
            summary_parameters[name] = {"index_sets": [], "value": value}

    used_sources = {item["data_source"] for item in (*sets, *parameters, *relations) if item["data_source"]}
    data_sources = [{key: entries[name][key] for key in ("name", "path", "format")}
                    for name in entries if name in used_sources]
    summary = {"note": DATA_SYMBOLS_NOTE, "sets": summary_sets, "parameters": summary_parameters,
               "relations": summary_relations}
    undeclared = sorted(name for name, key in keys.items() if key is None)
    if undeclared:
        summary["tables_without_a_unique_key"] = undeclared
    return DataSymbols(sets=sets, parameters=parameters, relations=relations, data_sources=data_sources,
                       summary={key: value for key, value in summary.items() if value},
                       set_aliases=set_aliases, parameter_aliases=parameter_aliases,
                       relation_aliases=relation_aliases)
