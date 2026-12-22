"""Bounded optional Groq generation with typed JSON and deterministic fallback."""

import time
from threading import Lock

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentweather.core.http import ErrorCategory, JsonTransport, ProviderError
from agentweather.core.settings import Settings

# Explicitly reviewed free-plan models. A new model requires a fresh plan check.
FREE_MODELS = frozenset({"openai/gpt-oss-20b", "openai/gpt-oss-120b"})


class TextResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=320)


class Usage(BaseModel):
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class Generation(BaseModel):
    text: str
    status: str
    latency_ms: float
    usage: Usage | None = None
    model: str | None = None


class GroqGenerator:
    """Implements TextGenerator. Call budget is shared by this instance."""

    def __init__(self, settings: Settings, http: JsonTransport, *, max_requests: int = 1):
        if max_requests < 1:
            raise ValueError("request budget must be positive")
        self.settings = settings
        self.http = http
        self.remaining = max_requests
        self.lock = Lock()

    def generate(self, *, instructions: str, input_text: str) -> str:
        return self.generate_with_metadata(instructions=instructions, input_text=input_text).text

    def generate_with_metadata(
        self,
        *,
        instructions: str,
        input_text: str,
        fallback: str = "Wording unavailable.",
    ) -> Generation:
        start = time.monotonic()
        status = self._reserve(instructions, input_text)
        if status is not None:
            return Generation(text=fallback, status=status, latency_ms=_elapsed(start))
        try:
            payload = self.http.request(
                "POST",
                "https://api.groq.com/openai/v1/chat/completions",
                endpoint="groq.generate",
                headers={
                    "Authorization": f"Bearer {self.settings.groq_api_key.get_secret_value()}"
                },
                body={
                    "model": self.settings.groq_model,
                    "temperature": 0,
                    "max_completion_tokens": 256,
                    "reasoning_effort": "low",
                    "messages": [
                        {"role": "system", "content": instructions},
                        {"role": "user", "content": input_text},
                    ],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "agentweather_text",
                            "strict": True,
                            "schema": {
                                "type": "object",
                                "properties": {"text": {"type": "string"}},
                                "required": ["text"],
                                "additionalProperties": False,
                            },
                        },
                    },
                },
                retry=False,
            )
            choice = payload["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise ValueError
            text = TextResponse.model_validate_json(choice["message"]["content"]).text
            usage = Usage.model_validate(payload["usage"]) if payload.get("usage") else None
            return Generation(
                text=text, status="ok", latency_ms=_elapsed(start), usage=usage,
                model=self.settings.groq_model,
            )
        except (KeyError, IndexError, ValueError, TypeError, AttributeError, ValidationError):
            status = ErrorCategory.INVALID_RESPONSE
        except ProviderError as exc:
            status = exc.category
        return Generation(text=fallback, status=status, latency_ms=_elapsed(start))

    def _reserve(self, instructions: str, input_text: str) -> str | None:
        if not self.settings.llm_enabled:
            return "disabled"
        if self.settings.llm_provider != "groq" or self.settings.groq_model not in FREE_MODELS:
            return "unsupported_configuration"
        if not self.settings.groq_api_key.get_secret_value().strip():
            return "missing_credentials"
        if len(instructions.encode()) + len(input_text.encode()) > 2048:
            return ErrorCategory.BUDGET
        with self.lock:
            if not self.remaining:
                return ErrorCategory.BUDGET
            self.remaining -= 1
        return None


def _elapsed(start: float) -> float:
    return (time.monotonic() - start) * 1000
