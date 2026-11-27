"""Unified multi-provider LLM and Vision-Language Model (VLM) client layer.

Primary provider: Google Gemini via the current ``google-genai`` SDK.
Optional providers: OpenAI-compatible APIs (Groq, OpenAI, OpenRouter, Ollama)
and local HuggingFace Transformers pipelines for GPU/DGX deployments.
"""

from __future__ import annotations

import base64
import mimetypes
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from src.config import Settings, config, get_logger

logger = get_logger(__name__)

_client_cache: dict[tuple[str, str, str], BaseLLMClient] = {}


class LLMProviderError(RuntimeError):
    """Raised when an LLM/VLM provider cannot be initialized or invoked."""


class BaseLLMClient(ABC):
    """Abstract interface implemented by every LLM/VLM provider."""

    provider_name: str
    model_name: str

    @abstractmethod
    def generate(
        self,
        system_msg: str,
        user_msg: str,
        *,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        """Generate text from a system instruction and user prompt."""

    def analyze_image(self, image_path: str | Path, prompt: str) -> str:
        """Analyze an image with vision capabilities; returns empty string if unsupported."""
        return ""

    # Compatibility callables for legacy callers
    def invoke(self, prompt: str) -> str:
        return self.generate("", prompt)

    def __call__(self, prompt: str) -> str:
        return self.generate("", prompt)


class GeminiLLMClient(BaseLLMClient):
    """First-class Google Gemini client using the official ``google-genai`` SDK."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-2.5-flash",
        vision_model: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise LLMProviderError(
                "Missing Gemini API key. Set GEMINI_API_KEY or GOOGLE_API_KEY in .env "
                "or provide it in the UI sidebar."
            )
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise LLMProviderError(
                "google-genai SDK is not installed. Run: pip install google-genai"
            ) from exc

        self._genai = genai
        self._types = types
        self._client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.vision_model = vision_model or model_name
        self.default_temperature = temperature
        self.default_max_output_tokens = max_output_tokens
        self.max_retries = max_retries
        logger.info("Initialized GeminiLLMClient with model=%s", self.model_name)

    def _call_with_retry(self, fn: Any) -> str:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = fn()
                text = getattr(response, "text", None)
                if text:
                    return text.strip()
                return ""
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                err_str = str(exc).lower()
                is_transient = any(
                    tok in err_str
                    for tok in ("429", "resource_exhausted", "rate", "timeout", "503", "500", "unavailable")
                )
                if not is_transient or attempt == self.max_retries - 1:
                    raise LLMProviderError(f"Gemini API request failed: {exc}") from exc
                backoff = min(2**attempt * 1.5, 12.0)
                logger.warning(
                    "Transient Gemini error (attempt %d/%d): %s — retrying in %.1fs",
                    attempt + 1,
                    self.max_retries,
                    exc,
                    backoff,
                )
                time.sleep(backoff)
        raise LLMProviderError(f"Gemini API request failed: {last_err}")

    def generate(
        self,
        system_msg: str,
        user_msg: str,
        *,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        cfg_kwargs: dict[str, Any] = {
            "temperature": self.default_temperature if temperature is None else temperature,
            "max_output_tokens": (
                self.default_max_output_tokens
                if max_output_tokens is None
                else max_output_tokens
            ),
        }
        if system_msg:
            cfg_kwargs["system_instruction"] = system_msg

        gen_config = self._types.GenerateContentConfig(**cfg_kwargs)
        return self._call_with_retry(
            lambda: self._client.models.generate_content(
                model=self.model_name,
                contents=user_msg,
                config=gen_config,
            )
        )

    def analyze_image(self, image_path: str | Path, prompt: str) -> str:
        path = Path(image_path)
        if not path.exists():
            logger.warning("Image path does not exist: %s", path)
            return ""
        mime_type, _ = mimetypes.guess_type(str(path))
        mime_type = mime_type or "image/png"
        image_bytes = path.read_bytes()

        image_part = self._types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
        gen_config = self._types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=600,
        )
        try:
            return self._call_with_retry(
                lambda: self._client.models.generate_content(
                    model=self.vision_model,
                    contents=[prompt, image_part],
                    config=gen_config,
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Gemini Vision analysis failed for %s: %s", path.name, exc)
            return ""


class OpenAICompatibleClient(BaseLLMClient):
    """Works with OpenAI, Groq, OpenRouter, vLLM, or local Ollama endpoints."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model_name: str,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
        max_retries: int = 3,
    ) -> None:
        try:
            import httpx
        except ImportError as exc:
            raise LLMProviderError("httpx is required for openai_compatible provider.") from exc

        self._httpx = httpx
        self.api_key = api_key or "ollama"
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.default_temperature = temperature
        self.default_max_output_tokens = max_output_tokens
        self.max_retries = max_retries
        logger.info(
            "Initialized OpenAICompatibleClient model=%s base_url=%s",
            self.model_name,
            self.base_url,
        )

    def _post(self, payload: dict[str, Any]) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with self._httpx.Client(timeout=60.0) as client:
                    resp = client.post(url, json=payload, headers=headers)
                    resp.raise_for_status()
                    data = resp.json()
                    return data["choices"][0]["message"]["content"].strip()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt == self.max_retries - 1:
                    raise LLMProviderError(f"OpenAI-compatible request failed: {exc}") from exc
                time.sleep(min(2**attempt, 8))
        raise LLMProviderError(f"OpenAI-compatible request failed: {last_err}")

    def generate(
        self,
        system_msg: str,
        user_msg: str,
        *,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        messages = []
        if system_msg:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": user_msg})
        return self._post(
            {
                "model": self.model_name,
                "messages": messages,
                "temperature": self.default_temperature if temperature is None else temperature,
                "max_tokens": (
                    self.default_max_output_tokens
                    if max_output_tokens is None
                    else max_output_tokens
                ),
            }
        )

    def analyze_image(self, image_path: str | Path, prompt: str) -> str:
        path = Path(image_path)
        if not path.exists():
            return ""
        mime_type, _ = mimetypes.guess_type(str(path))
        mime_type = mime_type or "image/png"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        try:
            return self._post(
                {
                    "model": self.model_name,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                                },
                            ],
                        }
                    ],
                    "max_tokens": 500,
                }
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Vision request failed on OpenAI-compatible provider: %s", exc)
            return ""


class LocalHuggingFaceClient(BaseLLMClient):
    """Optional local HuggingFace Transformers backend for GPU/DGX environments."""

    provider_name = "local_hf"
    FALLBACK_MODELS = [
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen2.5-3B-Instruct",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    ]

    def __init__(self, model_name: str | None = None, max_output_tokens: int = 512) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        except ImportError as exc:
            raise LLMProviderError(
                "torch and transformers are required for local_hf provider."
            ) from exc

        candidates = [model_name] if model_name and "/" in model_name else list(self.FALLBACK_MODELS)
        device = 0 if torch.cuda.is_available() else -1
        dtype = torch.float16 if device == 0 else torch.float32

        self._pipe = None
        self.model_name = ""
        for candidate in candidates:
            try:
                logger.info("Loading local HuggingFace model: %s", candidate)
                tokenizer = AutoTokenizer.from_pretrained(candidate)
                model = AutoModelForCausalLM.from_pretrained(
                    candidate,
                    torch_dtype=dtype,
                    low_cpu_mem_usage=True,
                )
                self._pipe = pipeline(
                    "text-generation",
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    max_new_tokens=max_output_tokens,
                    do_sample=False,
                    repetition_penalty=1.2,
                    return_full_text=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
                self.model_name = candidate
                break
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load local model %s: %s", candidate, exc)

        if self._pipe is None:
            raise LLMProviderError("Could not load any local HuggingFace LLM.")

    def generate(
        self,
        system_msg: str,
        user_msg: str,
        *,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        prompt = format_chat_prompt(system_msg, user_msg, model_name=self.model_name)
        kwargs: dict[str, Any] = {}
        if max_output_tokens is not None:
            kwargs["max_new_tokens"] = max_output_tokens
        output = self._pipe(prompt, **kwargs)
        return output[0]["generated_text"].strip()


def format_chat_prompt(system_msg: str, user_msg: str, model_name: str = "") -> str:
    """Format a system + user prompt for local chat models."""
    if "Qwen" in model_name:
        return (
            f"<|im_start|>system\n{system_msg}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    if "TinyLlama" in model_name:
        return (
            f"<|system|>\n{system_msg}</s>\n"
            f"<|user|>\n{user_msg}</s>\n"
            f"<|assistant|>\n"
        )
    return f"{system_msg}\n\n{user_msg}\n\nResponse:\n"


def get_llm(
    *,
    provider: str | None = None,
    model_name: str | None = None,
    api_key: str | None = None,
    settings: Settings | None = None,
) -> BaseLLMClient:
    """Return a cached, configured LLM client for the requested provider."""
    cfg = settings or config
    resolved_provider = (provider or cfg.llm_provider).strip().lower()
    resolved_model = model_name or cfg.llm_model

    if resolved_provider == "gemini":
        resolved_key = api_key or cfg.google_api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
    elif resolved_provider == "openai_compatible":
        resolved_key = api_key or cfg.openai_api_key or os.getenv("OPENAI_API_KEY", "")
    else:
        resolved_key = ""

    cache_key = (resolved_provider, resolved_model, resolved_key[-8:] if resolved_key else "")
    if cache_key in _client_cache:
        return _client_cache[cache_key]

    if resolved_provider == "gemini":
        client: BaseLLMClient = GeminiLLMClient(
            api_key=resolved_key,
            model_name=resolved_model,
            vision_model=cfg.vision_model,
            temperature=cfg.llm_temperature,
            max_output_tokens=cfg.llm_max_output_tokens,
            max_retries=cfg.llm_max_retries,
        )
    elif resolved_provider == "openai_compatible":
        client = OpenAICompatibleClient(
            api_key=resolved_key,
            base_url=cfg.openai_base_url,
            model_name=resolved_model,
            temperature=cfg.llm_temperature,
            max_output_tokens=cfg.llm_max_output_tokens,
            max_retries=cfg.llm_max_retries,
        )
    elif resolved_provider == "local_hf":
        client = LocalHuggingFaceClient(
            model_name=resolved_model,
            max_output_tokens=cfg.llm_max_output_tokens,
        )
    else:
        raise LLMProviderError(f"Unsupported LLM provider: {resolved_provider}")

    _client_cache[cache_key] = client
    return client


def clear_llm_cache() -> None:
    """Clear cached LLM clients (useful for testing or runtime key rotation)."""
    _client_cache.clear()


def analyze_image_with_vlm(
    image_path: str | Path,
    prompt: str = (
        "Describe this academic/technical image in detail. If it is a chart, table, "
        "or architecture diagram, summarize the key quantitative trends, axes, and components."
    ),
    llm: BaseLLMClient | None = None,
) -> str:
    """Analyze an image using the configured multimodal provider (Gemini Vision by default)."""
    try:
        client = llm or get_llm()
        return client.analyze_image(image_path, prompt)
    except Exception as exc:  # noqa: BLE001
        logger.warning("VLM image analysis unavailable: %s", exc)
        return ""
