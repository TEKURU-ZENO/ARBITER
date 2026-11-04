"""Model interfaces and backend adapters for ARBITER."""

from arbiter.models.interface import (
    BaseModelInterface,
    ModelCompletionRequest,
    ModelCompletionResponse,
)
from arbiter.models.mock import MockModelInterface
from arbiter.models.providers import OpenAICompatibleInterface, get_model_provider

__all__ = [
    "BaseModelInterface",
    "ModelCompletionRequest",
    "ModelCompletionResponse",
    "MockModelInterface",
    "OpenAICompatibleInterface",
    "get_model_provider",
]
