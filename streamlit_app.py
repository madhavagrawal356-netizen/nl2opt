"""NL2Opt web app: describe an LP or MILP in words, attach tables, get a formulation and its solution.

Run locally:  streamlit run streamlit_app.py
"""

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src import guardrails
from src.__main__ import portable_formulation
from src.app_ui import model_settings, session_limiter, show_error
from src.compact_expressions import algebra_summary
from src.evals import EVAL_CASES
from src.formulation_review import FormulationReviewError
from src.parser import ClarificationRequired, generate_with_model
from src.solver import solve_model

st.set_page_config(page_title="NL2Opt", page_icon=":material/function:", layout="wide")
settings = model_settings()

st.title("NL2Opt")
st.write("Describe a linear or mixed-integer optimization problem in plain language. A language model writes "
         "the formulation; Pyomo compiles it and HiGHS solves it on this server.")
with st.expander("How your data and key are used"):
    st.markdown(
        "- **Tables** are read on this server. The model sees each table's name and column names, "
        "not its rows.\n"
        "- **The problem text** is sent to the model you chose.\n"
        "- **Your API key** is kept only for this browser session and sent only to the host you chose. "
        "It is not stored or logged.\n"
        "- **Review**: a second pass checks the formulation against your text. Findings it cannot resolve are "
        "shown as warnings. A match with your expectations is not proof the model is right, so read the algebra."
    )

examples = {"(blank)": ""} | {case["id"]: case["description"] for case in EVAL_CASES if not case.get("tables")}
example = st.selectbox("Start from an example", list(examples))
description = st.text_area("Problem", value=examples[example], height=180,
                           max_chars=guardrails.MAX_DESCRIPTION_CHARS, key=f"problem_{example}")
uploads = st.file_uploader("Tables (optional)", type=["csv", "json"], accept_multiple_files=True,
                           help="Refer to each table by the name shown after upload.")
if uploads:
    names = []
    for upload in uploads:
        names.append(guardrails.table_name(upload.name, set(names)))
    st.caption("Refer to these tables as: " + ", ".join(f"`{name}`" for name in names))
with st.expander("Options"):
    review = st.checkbox("Review the formulation before solving", value=True,
                         help="Adds a few model calls; catches many mistakes.")
    time_limit = st.slider("Solver time limit (seconds)", 1, int(guardrails.MAX_TIME_LIMIT),
                           min(30, int(guardrails.MAX_TIME_LIMIT)))

if st.button("Formulate and solve", type="primary", disabled=settings is None):
    warnings = []
    try:
        text = guardrails.clean_text(description, limit=guardrails.MAX_DESCRIPTION_CHARS, what="problem")
        tables = guardrails.check_uploads([(upload.name, upload.getvalue()) for upload in uploads or []])
        session_limiter().check()
        with guardrails.run_slot(), st.status("Formulating...", expanded=False) as status, \
                tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            paths = {}
            for name, suffix, data in tables:
                paths[name] = folder / f"{name}{suffix}"
                paths[name].write_bytes(data)
            problem, model = generate_with_model(
                text, paths=paths, review_formulation=review, prepared_dir=folder / ".nl2opt-data",
                request_timeout=180, on_unresolved=warnings.append, **settings,
            )
            size = guardrails.check_model_size(model)
            status.update(label="Solving...")
            solution = solve_model(model, time_limit=time_limit)
            status.update(label="Done", state="complete")
            st.session_state["result"] = {
                "formulation": portable_formulation(problem, folder),
                "algebra": algebra_summary(problem.model_dump()),
                "solution": solution, "warnings": warnings, "size": size,
            }
    except ClarificationRequired as error:
        st.session_state.pop("result", None)
        st.info(f"The model needs more information: {error}")
    except FormulationReviewError as error:
        st.session_state.pop("result", None)
        st.error(f"A deterministic check stopped the run: {error}")
    except Exception as error:  # noqa: BLE001 - every failure is shown, with the key removed
        st.session_state.pop("result", None)
        show_error(error, settings)
elif settings is None:
    st.caption("Choose a model in the sidebar to start.")

result = st.session_state.get("result")
if result:
    solution = result["solution"]
    left, middle, right = st.columns(3)
    left.metric("Status", solution["status"])
    middle.metric("Objective", "—" if solution["objective"] is None else f"{solution['objective']:,.6g}")
    right.metric("Model size", f"{result['size']['variables']:,} vars · {result['size']['constraints']:,} rows")
    for warning in result["warnings"]:
        st.warning(f"Solved despite unresolved review findings; check the formulation. {warning}")
    algebra, values, document = st.tabs(["Algebra", "Solution", "Formulation JSON"])
    with algebra:
        summary = result["algebra"]
        st.code(summary["objective"], language=None)
        st.dataframe(pd.DataFrame(summary["constraints"]), hide_index=True, width="stretch")
        st.caption("Variables: " + ", ".join(f"{name} ({domain})" for name, domain in summary["variables"].items()))
    with values:
        rows = [{"variable": name, "indices": ", ".join(map(str, entry["indices"])), "value": entry["value"]}
                for name, entries in solution["variables"].items() for entry in entries
                if abs(entry["value"]) > 1e-9]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.write("No nonzero values." if solution["objective"] is not None else "No solution.")
    with document:
        st.json(result["formulation"], expanded=False)
        st.download_button("Download formulation", json.dumps(result["formulation"], indent=2),
                           file_name="formulation.json", mime="application/json")
