"""Recorded benchmark results and a live run of the built-in eval set with the chosen model."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src import guardrails
from src.app_ui import model_settings, session_limiter, show_error
from src.evals import EVAL_CASES, MATCH, run_case

st.set_page_config(page_title="NL2Opt evals", page_icon=":material/fact_check:", layout="wide")
settings = model_settings()

st.title("Evals")
st.subheader("Recorded benchmark results")
recorded = json.loads((Path(__file__).resolve().parent.parent / "benchmarks" / "recorded_results.json")
                      .read_text(encoding="utf-8"))
table = pd.DataFrame(recorded)
table["score"] = [f"{row['correct']} / {row['of']} ({row['correct'] / row['of']:.0%})" for row in recorded]
st.dataframe(table[["benchmark", "split", "model", "score", "date", "note"]], hide_index=True, width="stretch")
st.caption("One run per row, scored as an objective or status match with the published reference. Tune-on-dev "
           "rows overstate accuracy; the held-out test rows are the honest estimate. See the README for details.")

st.subheader("Run the built-in eval set")
st.write(f"{len(EVAL_CASES)} short problems with known answers: LPs, integer programs, data tables, a soft "
         "target and an infeasible request. A run makes roughly 3 to 6 model calls per problem with your key.")
st.dataframe(pd.DataFrame([{"case": case["id"], "expected": str(case["expected"]),
                            "tables": ", ".join(case.get("tables", {})) or "-"} for case in EVAL_CASES]),
             hide_index=True, width="stretch")
chosen = st.multiselect("Cases", [case["id"] for case in EVAL_CASES], default=[case["id"] for case in EVAL_CASES])

if st.button("Run evals", type="primary", disabled=settings is None or not chosen):
    try:
        session_limiter().check()
        records = []
        progress = st.progress(0.0, text="Starting...")
        with guardrails.run_slot():
            cases = [case for case in EVAL_CASES if case["id"] in chosen]
            for number, case in enumerate(cases, 1):
                progress.progress((number - 1) / len(cases), text=f"{case['id']} ({number} of {len(cases)})")
                records.append(run_case(case, time_limit=guardrails.clamp_time_limit(30), request_timeout=180,
                                        **settings))
        progress.progress(1.0, text="Done")
        key = getattr(settings.get("endpoint"), "api_key", "")
        for record in records:
            if "detail" in record:
                record["detail"] = guardrails.redact(record["detail"], key)
        st.session_state["eval_records"] = records
    except Exception as error:  # noqa: BLE001 - shown with the key removed
        show_error(error, settings)
elif settings is None:
    st.caption("Choose a model in the sidebar to run the evals.")

records = st.session_state.get("eval_records")
if records:
    passed = sum(record["result"] in MATCH for record in records)
    st.metric("Passed", f"{passed} / {len(records)}")
    st.dataframe(pd.DataFrame(records), hide_index=True, width="stretch")
    st.download_button("Download results", json.dumps(records, indent=2), file_name="nl2opt-evals.json",
                       mime="application/json")
