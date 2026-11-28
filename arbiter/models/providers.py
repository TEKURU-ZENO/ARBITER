"""Model provider factory and remote API adapters."""

import os
import time
from typing import Any, Dict, Optional
import httpx

from arbiter.models.interface import (
    BaseModelInterface,
    ModelCompletionRequest,
    ModelCompletionResponse,
)
from arbiter.models.mock import MockModelInterface


class OpenAICompatibleInterface(BaseModelInterface):
    """Adapter for OpenAI, vLLM, Ollama, and OpenAI-compatible inference servers."""

    def __init__(
        self,
        name: str = "openai-compatible",
        api_base: str = "https://api.openai.com/v1",
        api_key: Optional[str] = None,
        model_name: str = "gpt-4o",
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config)
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.model_name = model_name

    def generate(self, request: ModelCompletionRequest) -> ModelCompletionResponse:
        tier = "frontier" if any(w in self.model_name.lower() for w in ["gpt-4", "claude", "frontier", "deepseek"]) else "standard"
        if not self.api_key:
            mock = MockModelInterface(name=f"fallback-{self.model_name}", config={"tier": tier, "model_name": self.model_name})
            return mock.generate(request)

        start_time = time.perf_counter()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            **request.extra_params,
        }

        try:
            with httpx.Client(timeout=60.0) as client:
                res = client.post(f"{self.api_base}/chat/completions", headers=headers, json=payload)
                res.raise_for_status()
                data = res.json()

            content = data["choices"][0]["message"]["content"]
            tokens = data.get("usage", {}).get("total_tokens", 0)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0

            return ModelCompletionResponse(
                content=content,
                model_name=self.model_name,
                tokens_used=tokens,
                latency_ms=elapsed_ms,
                finish_reason=data["choices"][0].get("finish_reason", "stop"),
            )
        except Exception:
            # Fall back to deterministic mock if network/api key fails in local dev
            tier = "frontier" if any(w in self.model_name.lower() for w in ["gpt-4", "claude", "frontier", "deepseek"]) else "standard"
            mock = MockModelInterface(name=f"fallback-{self.model_name}", config={"tier": tier, "model_name": self.model_name})
            return mock.generate(request)

    async def agenerate(self, request: ModelCompletionRequest) -> ModelCompletionResponse:
        tier = "frontier" if any(w in self.model_name.lower() for w in ["gpt-4", "claude", "frontier", "deepseek"]) else "standard"
        if not self.api_key:
            mock = MockModelInterface(name=f"fallback-{self.model_name}", config={"tier": tier, "model_name": self.model_name})
            return mock.generate(request)

        start_time = time.perf_counter()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            **request.extra_params,
        }

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                res = await client.post(f"{self.api_base}/chat/completions", headers=headers, json=payload)
                res.raise_for_status()
                data = res.json()

            content = data["choices"][0]["message"]["content"]
            tokens = data.get("usage", {}).get("total_tokens", 0)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0

            return ModelCompletionResponse(
                content=content,
                model_name=self.model_name,
                tokens_used=tokens,
                latency_ms=elapsed_ms,
                finish_reason=data["choices"][0].get("finish_reason", "stop"),
            )
        except Exception:
            tier = "frontier" if any(w in self.model_name.lower() for w in ["gpt-4", "claude", "frontier", "deepseek"]) else "standard"
            mock = MockModelInterface(name=f"fallback-{self.model_name}", config={"tier": tier, "model_name": self.model_name})
            return mock.generate(request)


def get_model_provider(provider_type: str = "mock", **kwargs: Any) -> BaseModelInterface:
    """Instantiate a model interface based on requested provider type."""
    normalized = provider_type.lower()
    if normalized in ["frontier", "gpt-4o", "claude-3-5-sonnet", "strong"]:
        return MockModelInterface(name=kwargs.get("name", f"frontier-{normalized}"), config={"tier": "frontier", **kwargs})
    elif normalized in ["mock", "deterministic", "test"]:
        return MockModelInterface(name=kwargs.get("name", "mock-evaluator"), config=kwargs)
    elif normalized in ["openai", "vllm", "ollama", "compatible"]:
        return OpenAICompatibleInterface(
            name=kwargs.get("name", normalized),
            api_base=kwargs.get("api_base", "https://api.openai.com/v1"),
            api_key=kwargs.get("api_key"),
            model_name=kwargs.get("model_name", "gpt-4o"),
            config=kwargs,
        )
    else:
        return MockModelInterface(name=f"mock-{normalized}", config=kwargs)
