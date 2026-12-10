"""What counts as a *transient* failure that LangGraph should retry.

LangGraph's ``RetryPolicy`` re-runs a node when ``retry_on(exc)`` is True.
We only retry failures that can succeed on a second try (rate limits,
timeouts, 5xx). Bad requests, missing keys and parsing bugs fail fast.
"""

from __future__ import annotations

import socket
from urllib.error import HTTPError, URLError

RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}
TRANSIENT_MARKERS = (
    "429",
    "rate limit",
    "resource_exhausted",
    "quota",
    "timed out",
    "timeout",
    "502",
    "503",
    "504",
    "temporarily unavailable",
    "connection reset",
    "connection aborted",
    "nodename nor servname",  # DNS lookup failed (macOS)
    "name resolution",  # DNS lookup failed (Linux)
)


def is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, HTTPError):
        return exc.code in RETRYABLE_HTTP_CODES
    if isinstance(exc, (TimeoutError, socket.timeout, ConnectionError, URLError)):
        return True
    # Client libraries define their own network errors (e.g. PineconeConnectionError, httpx.ConnectError)
    # that do not inherit from the built-in ConnectionError.
    if any(word in type(exc).__name__ for word in ("Connection", "Connect", "Timeout")):
        return True
    message = str(exc).lower()
    return any(marker in message for marker in TRANSIENT_MARKERS)
