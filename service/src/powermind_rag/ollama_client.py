"""Thin client for the local Ollama server: embeddings, chat, and image OCR."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from urllib import request
from urllib.error import HTTPError, URLError


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, base_url: str, timeout_seconds: int = 300):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def embed(self, model: str, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            data = self._post("/api/embed", {"model": model, "input": texts[start : start + batch_size]})
            vectors.extend(data["embeddings"])
        return vectors

    def chat(
        self,
        model: str,
        user: str,
        system: str | None = None,
        images: list[Path] | None = None,
        json_mode: bool = False,
        max_tokens: int = 1024,
        context_tokens: int | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> str:
        message: dict = {"role": "user", "content": user}
        if images:
            message["images"] = [base64.b64encode(Path(p).read_bytes()).decode("ascii") for p in images]
        messages = ([{"role": "system", "content": system}] if system else []) + [message]
        payload: dict = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if context_tokens:  # images cost thousands of tokens; Ollama's default window truncates output
            payload["options"]["num_ctx"] = context_tokens
        if seed is not None:
            payload["options"]["seed"] = seed
        if json_mode:
            payload["format"] = "json"
        data = self._post("/api/chat", payload)
        return (data.get("message", {}).get("content") or "").strip()

    def _post(self, path: str, payload: dict) -> dict:
        req = request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise OllamaError(f"Ollama {path} HTTP {exc.code}: {body}") from exc
        except URLError as exc:
            raise OllamaError(
                f"Ollama not reachable at {self.base_url} ({exc.reason}). Start it with `ollama serve`."
            ) from exc
