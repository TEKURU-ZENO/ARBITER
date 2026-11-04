"""Model interface abstraction for ARBITER evaluators."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class ModelCompletionRequest(BaseModel):
    """Payload sent to an underlying LLM provider."""
    prompt: str
    system_prompt: Optional[str] = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1)
    extra_params: Dict[str, Any] = Field(default_factory=dict)


class ModelCompletionResponse(BaseModel):
    """Response returned by an underlying LLM provider."""
    content: str
    model_name: str
    tokens_used: int = 0
    latency_ms: float = 0.0
    finish_reason: str = "stop"


class BaseModelInterface(ABC):
    """Abstract base class for all LLM providers."""

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        self.name = name
        self.config = config or {}

    @abstractmethod
    def generate(self, request: ModelCompletionRequest) -> ModelCompletionResponse:
        """Synchronous text generation."""
        pass

    @abstractmethod
    async def agenerate(self, request: ModelCompletionRequest) -> ModelCompletionResponse:
        """Asynchronous text generation."""
        pass

    def generate_text(self, prompt: str, **kwargs: Any) -> str:
        """Helper to generate text completion directly from prompt string."""
        req = ModelCompletionRequest(prompt=prompt, **kwargs)
        resp = self.generate(req)
        return resp.content

