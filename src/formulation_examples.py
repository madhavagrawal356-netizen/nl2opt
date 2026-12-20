"""Small, complete prompt examples; none are benchmark instances."""

FORMULATION_EXAMPLES = [
    {
        "problem": "A studio has 17 minutes. Each poster takes 3 minutes and earns 7. "
                   "Print a nonnegative whole number of posters and maximize earnings.",
        "data_catalog": [],
        "formulation": {
            "name": "Poster production",
            "problem_type": "MILP",
            "sets": [],
            "parameters": [],
            "variables": [{"name": "posters", "description": "number of posters to print", "index_sets": [], "domain": "nonnegative_integer"}],
            "objective": {
                "sense": "maximize",
                "expression": {
                    "type": "binary", "operator": "*",
                    "left": {"type": "constant", "value": 7},
                    "right": {"type": "variable", "name": "posters", "indices": []},
                },
            },
            "constraints": [{
                "name": "time_limit", "index_sets": [], "indices": [],
                "expression": {
                    "type": "comparison", "operator": "<=",
                    "left": {
                        "type": "binary", "operator": "*",
                        "left": {"type": "constant", "value": 3},
                        "right": {"type": "variable", "name": "posters", "indices": []},
                    },
                    "right": {"type": "constant", "value": 17},
                },
            }],
        },
    },
    {
        "problem": "Choose whether to display each craft item listed in stock. Maximize total "
                   "appeal. Each row in themes says an item counts toward that theme's limit. "
                   "Display at most 3 items per theme.",
        "data_catalog": [
            {"name": "stock", "path": "stock.csv", "format": "csv", "columns": ["item", "appeal"]},
            {"name": "themes", "path": "themes.csv", "format": "csv", "columns": ["item", "theme"]},
        ],
        "formulation": {
            "name": "Craft display",
            "problem_type": "MILP",
            "sets": [
                {"name": "items", "data_source": "stock", "data_column": "item"},
                {"name": "theme_ids", "data_source": "themes", "data_column": "theme"},
            ],
            "parameters": [{
                "name": "appeal", "index_sets": ["items"],
                "data_source": "stock", "data_columns": ["item", "appeal"],
            }],
            "variables": [{"name": "display", "description": "1 if the item is displayed", "index_sets": ["items"], "domain": "binary"}],
            "relations": [{
                "name": "has_theme", "index_sets": ["items", "theme_ids"],
                "data_source": "themes", "data_columns": ["item", "theme"],
            }],
            "data_sources": [
                {"name": "stock", "path": "stock.csv", "format": "csv"},
                {"name": "themes", "path": "themes.csv", "format": "csv"},
            ],
            "objective": {
                "sense": "maximize",
                "expression": {
                    "type": "sum", "index_set": "items", "index": "i",
                    "expression": {
                        "type": "binary", "operator": "*",
                        "left": {"type": "parameter", "name": "appeal", "indices": ["i"]},
                        "right": {"type": "variable", "name": "display", "indices": ["i"]},
                    },
                },
            },
            "constraints": [{
                "name": "theme_limit", "index_sets": ["theme_ids"], "indices": ["t"],
                "expression": {
                    "type": "comparison", "operator": "<=",
                    "left": {
                        "type": "sum", "index_set": "items", "index": "i",
                        "relation_filter": {"relation": "has_theme", "indices": ["i", "t"]},
                        "expression": {"type": "variable", "name": "display", "indices": ["i"]},
                    },
                    "right": {"type": "constant", "value": 3},
                },
            }],
        },
    },
]
