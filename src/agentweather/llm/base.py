"""Text generation boundary. Forecasts and hazard decisions remain deterministic."""

from typing import Protocol


class TextGenerator(Protocol):
    def generate(self, *, instructions: str, input_text: str) -> str:
        """Return candidate wording for application validation."""
        ...
