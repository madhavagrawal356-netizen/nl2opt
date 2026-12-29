# Run your own web app

[streamlit_app.py](../streamlit_app.py) is the web front end. You can run it on your own machine, or deploy your own copy for others.

## Run it locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

When an Ollama server runs on the same machine, the sidebar offers **Local Ollama** with your installed models, as well as **Hosted API**.

## Deploy on Streamlit Community Cloud

1. Fork this repository.
2. At [share.streamlit.io](https://share.streamlit.io), choose **Create app**, then your fork, branch `main`, and main file `streamlit_app.py`. Under advanced settings, choose Python 3.12.
3. Leave the secrets empty. Each visitor enters their own API key, so the app costs you nothing per run. If you add a shared key, you pay for every visitor's runs.

Streamlit Cloud installs [requirements.txt](../requirements.txt). [.streamlit/config.toml](../.streamlit/config.toml) caps uploads at 5 MB, hides tracebacks from visitors, and turns off usage statistics. Any host that runs Streamlit works the same way.

## Model hosts

The **Hosted API** provider works with any OpenAI-compatible chat completions API. OpenRouter, Together AI, and Groq are presets, and **Custom URL** accepts any other base URL. Requests ask for the same JSON schemas as with Ollama and fall back to plain JSON mode on hosts that reject schemas. Once a key is entered, the app reads the host's model list and offers a dropdown, open-weight Qwen models first, preselecting `qwen/qwen3.5-35b-a3b` when the host lists it. Some Qwen models on these hosts, such as the `plus`, `flash`, and `max` variants, are proprietary rather than open-weight.

The key stays in the visitor's browser session on the server and goes only to the chosen host. It is not written to disk or logged, and it is removed from any error message before display.

## Limits

[src/guardrails.py](../src/guardrails.py) and [src/providers.py](../src/providers.py) apply these limits. Set the environment variable to change one.

| Limit | Default | Variable |
| --- | --- | --- |
| Problem text length | 12,000 characters | `NL2OPT_MAX_DESCRIPTION_CHARS` |
| Uploads | 8 files, CSV or JSON only, 5 MB and 1,000,000 cells each, parsed before use | `NL2OPT_MAX_FILES`, `NL2OPT_MAX_FILE_MB`, `NL2OPT_MAX_TABLE_CELLS` |
| Model size passed to the solver | 200,000 variables and 200,000 constraints | `NL2OPT_MAX_VARIABLES`, `NL2OPT_MAX_CONSTRAINTS` |
| Solver time limit | 30 seconds | `NL2OPT_MAX_TIME_LIMIT` |
| Pace per browser session | 10 seconds between runs, 30 runs per hour | `NL2OPT_MIN_SECONDS_BETWEEN_RUNS`, `NL2OPT_MAX_RUNS_PER_HOUR` |
| Concurrent runs per server | 2 | `NL2OPT_CONCURRENT_RUNS` |
| Tokens per model reply | 8,192 (drafts and reviews have smaller caps) | - |
| Endpoints | HTTPS only; hosts that resolve to private, loopback, or link-local addresses are refused, so the server cannot be used to reach its own network | `NL2OPT_ALLOW_LOCAL_ENDPOINTS=1` allows a model on localhost or a LAN |

The model's algebra is parsed with `ast` and never executed, and building one model stops after 10 million steps.

## Use a fine-tuned model

Choose it as the **drafting model**; planning and review keep the main model.

- **Locally**: install it in Ollama with `ollama create`, then pick it under **Drafting model** (or pass `--generator-model TAG` on the command line). [Fine-tuning](./fine-tuning.md) builds one.
- **In the cloud**: serve the merged weights behind an OpenAI-compatible endpoint, such as a host that runs custom models or a vLLM server. Enter that base URL under **Custom URL**, and the model's id as **Drafting model id**.
