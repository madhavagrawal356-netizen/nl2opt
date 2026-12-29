"""Bring-your-own-key access to OpenAI-compatible chat APIs (OpenRouter, Together, Groq, vLLM, ...).

The caller supplies the endpoint and key for one request at a time; nothing here
stores, logs or echoes the key. A public server must not become a proxy into its
own network, so hosted endpoints must use HTTPS and resolve to public addresses.
Set NL2OPT_ALLOW_LOCAL_ENDPOINTS=1 to reach a model served on localhost or a LAN.
"""

import ipaddress
import json
import os
import socket
from dataclasses import dataclass, field
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

# Presets are only base URLs; model ids change often, so the user types the id
# from the host's model list.
ENDPOINT_PRESETS = {
    "OpenRouter": "https://openrouter.ai/api/v1",
    "Together AI": "https://api.together.xyz/v1",
    "Groq": "https://api.groq.com/openai/v1",
}
# Applied to every reply so one request cannot run up a large bill.
HOSTED_MAX_TOKENS = 8192


def _local_endpoints_allowed():
    return os.getenv("NL2OPT_ALLOW_LOCAL_ENDPOINTS", "").strip() == "1"


@dataclass(frozen=True)
class HostedEndpoint:
    """An OpenAI-compatible base URL (ending before /chat/completions) and its API key."""

    base_url: str
    api_key: str = field(repr=False)

    def __post_init__(self):
        url = self.base_url.strip().rstrip("/")
        object.__setattr__(self, "base_url", url)
        parts = urlsplit(url)
        if parts.scheme not in {"https", "http"} or not parts.hostname:
            raise ValueError("The API base URL must look like https://host/v1.")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("Put the API key in its own field, not in the URL.")
        if not self.api_key.strip():
            raise ValueError("Enter an API key for the hosted model.")
        if any(character in self.api_key for character in "\r\n"):
            raise ValueError("The API key contains a line break.")
        if not _local_endpoints_allowed():
            if parts.scheme != "https":
                raise ValueError("Hosted endpoints must use HTTPS.")
            _require_public_host(parts.hostname)


def _require_public_host(hostname):
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(hostname, 443, proto=socket.IPPROTO_TCP)}
    except socket.gaierror as error:
        raise ValueError(f"Could not resolve the API host {hostname!r}.") from error
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
        if not ip.is_global:
            raise ValueError(f"The API host {hostname!r} resolves to a private or local address, "
                             "which this server does not contact.")


class HostedRequestError(RuntimeError):
    """A hosted API refused or failed a request (the message never contains the key)."""


class HostedServerError(HostedRequestError):
    """A 5xx reply, worth one retry."""


def _formats(response_format):
    """Structured-output encodings to try, strictest first: hosts differ in what they accept."""
    options = []
    if isinstance(response_format, dict):
        options.append({"type": "json_schema", "json_schema": {"name": "reply", "schema": response_format}})
    options += [{"type": "json_object"}, None]
    return options


# (base_url, model) -> index into _formats() that the host accepted.
_ACCEPTED_FORMAT = {}


def chat_completion(endpoint, *, model, system_prompt, prompt, timeout, temperature=0, seed=None,
                    max_tokens=None, response_format=None):
    """Return the reply text of one chat completion, falling back to looser JSON modes
    when the host rejects a structured-output setting."""
    if not model.strip():
        raise ValueError("Enter the hosted model id (from your provider's model list).")
    payload = {
        "model": model.strip(),
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": min(max_tokens or HOSTED_MAX_TOKENS, HOSTED_MAX_TOKENS),
    }
    if seed is not None:
        payload["seed"] = seed
    formats = _formats(response_format)
    key = (endpoint.base_url, payload["model"])
    start = min(_ACCEPTED_FORMAT.get(key, 0), len(formats) - 1)
    error = None
    for position in range(start, len(formats)):
        attempt = dict(payload)
        if formats[position] is not None:
            attempt["response_format"] = formats[position]
        try:
            try:
                content = _post(endpoint, attempt, timeout)
            except HostedServerError:
                content = _post(endpoint, attempt, timeout)
        except _FormatRejected as rejected:
            error = rejected
            continue
        _ACCEPTED_FORMAT[key] = position
        return content
    raise HostedRequestError(f"The host rejected the request: {error}")


class _FormatRejected(HostedRequestError):
    pass


def _post(endpoint, payload, timeout):
    request = Request(
        f"{endpoint.base_url}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {endpoint.api_key.strip()}", "Content-Type": "application/json",
                 "User-Agent": "nl2opt"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - scheme and host checked above
            body = json.loads(response.read())
    except HTTPError as error:
        # Some hosts quote the key they rejected; never pass it on.
        detail = _error_detail(error).replace(endpoint.api_key.strip(), "***")
        if error.code in {400, 422} and "response_format" in json.dumps(payload) and _mentions_format(detail):
            raise _FormatRejected(detail) from None
        if error.code == 401:
            raise HostedRequestError("The API key was rejected (HTTP 401).") from None
        if error.code in {402, 403}:
            raise HostedRequestError(f"The host refused the request (HTTP {error.code}): {detail}") from None
        if error.code == 404:
            raise HostedRequestError(f"Model or endpoint not found (HTTP 404): {detail}") from None
        if error.code == 429:
            raise HostedRequestError("The host's rate limit or quota was reached (HTTP 429).") from None
        if error.code >= 500:
            raise HostedServerError(f"The host failed (HTTP {error.code}).") from None
        raise HostedRequestError(f"The host rejected the request (HTTP {error.code}): {detail}") from None
    except TimeoutError:
        raise HostedRequestError(f"The hosted model did not answer within {timeout:g} seconds.") from None
    except URLError as error:
        raise HostedRequestError(f"Could not reach {endpoint.base_url}: {error.reason}") from None
    except ValueError:
        raise HostedRequestError("The host returned a reply that is not JSON.") from None
    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise HostedRequestError("The host returned an unexpected reply shape.") from None
    if not isinstance(content, str):
        raise HostedRequestError("The host returned no text.")
    return content


def list_models(endpoint, timeout=10):
    """Model ids the host lists at GET /models (OpenAI-compatible), sorted."""
    request = Request(f"{endpoint.base_url}/models", method="GET",
                      headers={"Authorization": f"Bearer {endpoint.api_key.strip()}", "User-Agent": "nl2opt"})
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - scheme and host checked
            body = json.loads(response.read())
    except HTTPError as error:
        raise HostedRequestError(f"The host did not list its models (HTTP {error.code}).") from None
    except (URLError, TimeoutError, ValueError):
        raise HostedRequestError("The host did not list its models.") from None
    entries = body.get("data", body) if isinstance(body, dict) else body
    if not isinstance(entries, list):
        raise HostedRequestError("The host's model list has an unexpected shape.")
    return sorted({entry["id"] for entry in entries if isinstance(entry, dict) and isinstance(entry.get("id"), str)})


def _error_detail(error):
    try:
        body = json.loads(error.read() or b"{}")
        message = body.get("error", body)
        message = message.get("message", message) if isinstance(message, dict) else message
        return str(message)[:300]
    except (ValueError, AttributeError):
        return error.reason if isinstance(error.reason, str) else "no detail"


def _mentions_format(detail):
    text = detail.casefold()
    return any(word in text for word in ("response_format", "json_schema", "json schema", "structured",
                                         "json_object", "format"))
