"""Shared Streamlit pieces: model settings in the sidebar and error display.

The API key lives only in this browser session's state on the server. It is
never written to disk, logged, or shown back, and it is sent only to the base
URL the user chose.
"""

import hashlib
import json
from urllib.request import urlopen

import streamlit as st

from .guardrails import GuardrailError, RateLimiter, redact
from .parser import DEFAULT_MODEL
from .providers import ENDPOINT_PRESETS, HostedEndpoint, HostedRequestError, list_models

HOSTED, LOCAL = "Hosted API (your key)", "Local Ollama"
CUSTOM = "Custom URL"
OTHER = "Other (type an id)"
# Open-weight Qwen models first: the 35B-A3B is the one benchmarked on MIPLIB-NL.
PREFERRED_MODELS = ("qwen/qwen3.5-35b-a3b", "Qwen/Qwen3.5-35B-A3B", "qwen3.5-35b-a3b", "qwen/qwen3-32b",
                    "Qwen/Qwen3-32B", "qwen/qwen3-30b-a3b")
_PERSISTED = ("provider", "preset", "base_url", "hosted_model", "hosted_pick", "qwen_only", "draft_model",
              "api_key", "local_model", "local_draft")


@st.cache_data(ttl=60, show_spinner=False)
def local_models():
    """Installed Ollama models when an Ollama server runs on this machine, else None."""
    try:
        with urlopen("http://127.0.0.1:11434/api/tags", timeout=0.5) as response:  # noqa: S310 - fixed URL
            names = [model["name"] for model in json.loads(response.read())["models"]]
    except (OSError, ValueError, KeyError):
        return None
    # Embedding models cannot write formulations.
    return sorted(name for name in names if "embed" not in name.casefold()) or None


def _keep(name):
    """Widget state survives switching pages: copy it to a key Streamlit does not clear."""
    st.session_state[f"_{name}"] = st.session_state[name]


def _restore():
    for name in _PERSISTED:
        if f"_{name}" in st.session_state and name not in st.session_state:
            st.session_state[name] = st.session_state[f"_{name}"]


def _selectbox(container, label, options, default, key, **kwargs):
    """A persisted selectbox: a restored value wins over the default and must still be an option."""
    if st.session_state.get(key) not in options:
        st.session_state.pop(key, None)
    if key not in st.session_state:
        kwargs["index"] = default
    return container.selectbox(label, options, key=key, on_change=_keep, args=(key,), **kwargs)


def _host_models(endpoint):
    """The host's model ids, fetched once per session, base URL and key ([] if it lists none)."""
    cache = st.session_state.setdefault("_model_lists", {})
    token = (endpoint.base_url, hashlib.sha256(endpoint.api_key.encode()).hexdigest())
    if token not in cache:
        try:
            cache[token] = list_models(endpoint)
        except HostedRequestError:
            cache[token] = []
    return cache[token]


def _hosted_model(sidebar, endpoint):
    ids = _host_models(endpoint) if endpoint is not None else []
    if ids:
        qwen_only = sidebar.checkbox("Qwen models only", value=True, key="qwen_only", on_change=_keep,
                                     args=("qwen_only",))
        shown = [name for name in ids if "qwen" in name.casefold()] if qwen_only else ids
        options = [*(shown or ids), OTHER]
        default = next((options.index(name) for name in PREFERRED_MODELS if name in options), 0)
        pick = _selectbox(sidebar, "Model", options, default, "hosted_pick",
                          help=f"{len(ids)} models listed by the host.")
        if pick != OTHER:
            return pick
    elif endpoint is not None:
        sidebar.caption("The host did not list its models; type the id.")
    return sidebar.text_input("Model id", key="hosted_model", on_change=_keep, args=("hosted_model",),
                              help="Copy the id from your provider's model list.")


def model_settings():
    """Render the sidebar; return generate_with_model keyword arguments, or None if incomplete."""
    _restore()
    installed = local_models()
    sidebar = st.sidebar
    sidebar.header("Model")
    providers = [HOSTED] + ([LOCAL] if installed else [])
    provider = sidebar.radio("Provider", providers, key="provider", on_change=_keep, args=("provider",))
    if provider == LOCAL:
        default = installed.index(DEFAULT_MODEL) if DEFAULT_MODEL in installed else 0
        model = _selectbox(sidebar, "Model", installed, default, "local_model")
        draft = _selectbox(sidebar, "Drafting model", ["(same)"] + installed, 0, "local_draft",
                           help="Optional: draft with another model, such as a fine-tuned one installed "
                                "with `ollama create`; planning and review keep the model above.")
        return {"model_name": model, "endpoint": None,
                "generator_model_name": None if draft == "(same)" else draft}

    preset = sidebar.selectbox("Host", [*ENDPOINT_PRESETS, CUSTOM], key="preset", on_change=_keep,
                               args=("preset",), help="Any OpenAI-compatible chat completions API.")
    if preset == CUSTOM:
        base_url = sidebar.text_input("Base URL", key="base_url", on_change=_keep, args=("base_url",),
                                      placeholder="https://host/v1")
    else:
        base_url = ENDPOINT_PRESETS[preset]
        sidebar.caption(f"`{base_url}`")
    key = sidebar.text_input("API key", type="password", key="api_key", on_change=_keep, args=("api_key",),
                             help="Used only for this session's requests to the host above. "
                                  "It is not stored, logged or shared.")
    endpoint = None
    if base_url and key.strip():
        try:
            endpoint = HostedEndpoint(base_url, key)
        except ValueError as error:
            sidebar.error(str(error))
    model = _hosted_model(sidebar, endpoint)
    draft = sidebar.text_input("Drafting model id (optional)", key="draft_model", on_change=_keep,
                               args=("draft_model",),
                               help="For example your own fine-tuned model served by the same host.")
    if not installed:
        sidebar.caption("Local Ollama models appear here when the app runs on a machine with Ollama.")
    if endpoint is None or not model.strip():
        return None
    return {"model_name": model.strip(), "endpoint": endpoint, "generator_model_name": draft.strip() or None}


def session_limiter():
    if "rate_limiter" not in st.session_state:
        st.session_state["rate_limiter"] = RateLimiter()
    return st.session_state["rate_limiter"]


def show_error(error, settings):
    """Show an error with any API key removed."""
    key = getattr((settings or {}).get("endpoint"), "api_key", "")
    message = redact(str(error), key)
    if isinstance(error, GuardrailError):
        st.warning(message)
    else:
        st.error(message)
