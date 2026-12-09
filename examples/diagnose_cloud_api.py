"""Diagnose the configured OpenAI-compatible ARGUS conversation endpoint.

Run from the repository root after setting ARGUS_LLM_API_KEY,
ARGUS_LLM_API_BASE_URL, and ARGUS_LLM_API_MODEL in the environment:

    python examples/diagnose_cloud_api.py

The script sends one small test request using the same endpoint and request
parameters as OpenAICompatibleConversationProvider. It never prints the API key
or request headers. The response body is shown (with the key redacted) so
gateway-specific response formats and empty model content can be inspected.
"""

from __future__ import annotations

import json
import os
import sys
from urllib import error, request


def _redact(value: str, secret: str) -> str:
    """Prevent an accidentally echoed credential from appearing in output."""
    return value.replace(secret, "[REDACTED]") if secret else value


def main() -> int:
    api_key = os.getenv("ARGUS_LLM_API_KEY", "")
    base_url = os.getenv("ARGUS_LLM_API_BASE_URL", "").strip().rstrip("/")
    model = os.getenv("ARGUS_LLM_API_MODEL", "").strip()

    missing = [
        name
        for name, value in (
            ("ARGUS_LLM_API_KEY", api_key),
            ("ARGUS_LLM_API_BASE_URL", base_url),
            ("ARGUS_LLM_API_MODEL", model),
        )
        if not value
    ]
    if missing:
        print("Missing environment variables: " + ", ".join(missing))
        print("Set them in this PowerShell session before running the script.")
        return 2

    endpoint = f"{base_url}/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You generate concise responses. Return a JSON object."},
            {
                "role": "user",
                "content": 'Return exactly this JSON object: {"topic":"test","summary":"Two residents discuss work."}',
            },
        ],
        "max_completion_tokens": 128,
        "response_format": {"type": "json_object"},
    }
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    req = request.Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    print(f"Endpoint: {endpoint}")
    print(f"Model: {model}")
    print("Sending one diagnostic completion request (API key hidden)...")

    try:
        with request.urlopen(req, timeout=90) as response:
            status = response.status
            raw_text = response.read().decode("utf-8", errors="replace")
    except error.HTTPError as exc:
        status = exc.code
        raw_text = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP STATUS: {status}")
        print("RESPONSE BODY:")
        print(_redact(raw_text[:8000], api_key))
        print("\nThe endpoint returned an HTTP error.")
        return 1
    except Exception as exc:
        print(f"REQUEST ERROR: {type(exc).__name__}: {_redact(str(exc), api_key)}")
        return 1

    print(f"HTTP STATUS: {status}")
    print("RAW RESPONSE BODY:")
    print(_redact(raw_text[:8000], api_key))

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        print(f"\nTOP-LEVEL JSON PARSE ERROR: {exc}")
        return 1

    choices = data.get("choices") or []
    if not choices:
        print("\nNo 'choices' were present in the response.")
        if data.get("error"):
            print("API ERROR OBJECT:", json.dumps(data["error"], indent=2))
        return 1

    for index, choice in enumerate(choices):
        message = choice.get("message") or {}
        content = message.get("content")
        print(f"\nCHOICE {index}")
        print("FINISH REASON:", choice.get("finish_reason"))
        print("MESSAGE ROLE:", message.get("role"))
        print("CONTENT TYPE:", type(content).__name__)
        print("CONTENT REPR:", repr(content))
        print("REFUSAL:", message.get("refusal"))
        if isinstance(content, str) and content.strip():
            try:
                parsed = json.loads(content)
                print("CONTENT JSON: valid")
                print("PARSED CONTENT:", json.dumps(parsed, indent=2))
            except json.JSONDecodeError as exc:
                print("CONTENT JSON: invalid")
                print("CONTENT PARSE ERROR:", exc)
        else:
            print("CONTENT JSON: empty or non-text content")

    print("\nUSAGE:", json.dumps(data.get("usage"), indent=2))
    print("\nShare this output after checking it contains no confidential information.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
