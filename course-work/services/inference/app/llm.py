"""Thin wrapper around the official Ollama Python client."""

from __future__ import annotations

from typing import Any

import ollama


class LLMClientError(RuntimeError):
    """Raised when the Ollama server cannot serve a chat request."""


class OllamaClient:
    """Synchronous chat client for an Ollama server."""

    def __init__(self, base_url: str, timeout_s: int = 300) -> None:
        self._client = ollama.Client(host=base_url, timeout=timeout_s)

    def chat(
        self,
        *,
        model: str,
        messages: list[Any],
        tools: list[dict[str, Any]] | None,
        think: bool,
        options: dict[str, Any],
    ) -> Any:
        """Call ``/api/chat`` and return the raw ``ChatResponse``."""
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": think,
            "options": options,
            "keep_alive": -1,
        }
        if tools is not None:
            kwargs["tools"] = tools
        try:
            return self._client.chat(**kwargs)
        except Exception as exc:  # ollama raises several transport-specific types
            raise LLMClientError(f"{type(exc).__name__}: {exc}") from exc

    def available_models(self) -> list[str]:
        """Return model names known to the Ollama server."""
        try:
            response = self._client.list()
        except Exception as exc:
            raise LLMClientError(f"{type(exc).__name__}: {exc}") from exc
        models = getattr(response, "models", None) or []
        names: list[str] = []
        for model in models:
            name = getattr(model, "model", None) or getattr(model, "name", None)
            if name:
                names.append(str(name))
        return names
