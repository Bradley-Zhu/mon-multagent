"""Thin LLM client wrappers with one swap hook.

Supported providers:
  - ``openai``       OpenAI (api.openai.com)
  - ``anthropic``    Anthropic (api.anthropic.com)
  - ``together``     Together AI (OpenAI-compatible, hosted)
  - ``google``       Google Gemini (alias: ``gemini``)
  - ``vllm``         self-hosted vLLM / SGLang / TGI OpenAI-compatible server
  - ``ollama``       self-hosted Ollama (OpenAI-compatible mode)
  - ``openai_compat`` generic OpenAI-compatible endpoint (you set ``base_url``)

For any OpenAI-compatible endpoint (vLLM / Ollama / SGLang / TGI / LM Studio)
you can also just use ``provider: openai`` with an explicit ``base_url``.
The dedicated provider names exist for convenience and saner defaults.

A single ``LLMClient`` object exposes ``.chat(system, user) -> str``.
"""

import os
from dataclasses import asdict
from typing import Optional

from tenacity import retry, stop_after_attempt, wait_exponential

from .config import ModelSpec


class LLMError(RuntimeError):
    pass


_OPENAI_COMPAT = {"openai", "together", "vllm", "ollama", "openai_compat"}
_GOOGLE = {"google", "gemini"}


def _default_base_url(provider: str) -> Optional[str]:
    return {
        "openai":         None,
        "openai_compat":  None,                                    # user must set
        "together":       "https://api.together.xyz/v1",
        "vllm":           "http://localhost:8000/v1",              # vLLM default
        "ollama":         "http://localhost:11434/v1",             # Ollama default
    }.get(provider)


def _default_api_key_env(provider: str) -> str:
    return {
        "openai":         "OPENAI_API_KEY",
        "openai_compat":  "OPENAI_API_KEY",
        "together":       "TOGETHER_API_KEY",
        "anthropic":      "ANTHROPIC_API_KEY",
        "google":         "GOOGLE_API_KEY",
        "gemini":         "GOOGLE_API_KEY",
        "vllm":           "VLLM_API_KEY",      # often "EMPTY" or unset
        "ollama":         "OLLAMA_API_KEY",    # usually unset
    }.get(provider, "OPENAI_API_KEY")


class LLMClient:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self._client = self._build_client(spec)

    @staticmethod
    def _build_client(spec: ModelSpec):
        provider = spec.provider.lower()

        # OpenAI-compatible providers all use the openai SDK with a base_url.
        if provider in _OPENAI_COMPAT:
            import openai
            api_key = os.getenv(spec.api_key_env or _default_api_key_env(provider))
            # Self-hosted servers usually accept any non-empty key.
            if provider in ("vllm", "ollama") and not api_key:
                api_key = "EMPTY"
            base_url = spec.base_url or _default_base_url(provider)
            if provider == "openai_compat" and not base_url:
                raise LLMError(
                    "provider 'openai_compat' requires an explicit base_url"
                )
            return openai.OpenAI(api_key=api_key, base_url=base_url)

        if provider == "anthropic":
            import anthropic
            api_key = os.getenv(spec.api_key_env or _default_api_key_env(provider))
            return anthropic.Anthropic(api_key=api_key)

        if provider in _GOOGLE:
            # Prefer the new google-genai SDK; fall back to google-generativeai.
            api_key = os.getenv(spec.api_key_env or _default_api_key_env(provider))
            try:
                from google import genai
                return ("genai", genai.Client(api_key=api_key))
            except Exception:
                import google.generativeai as legacy
                legacy.configure(api_key=api_key)
                return ("legacy_genai", legacy)

        raise LLMError(f"unknown provider: {spec.provider}")

    @retry(stop=stop_after_attempt(3),
           wait=wait_exponential(multiplier=1, min=1, max=8),
           reraise=True)
    def chat(self, system: str, user: str) -> str:
        provider = self.spec.provider.lower()

        if provider in _OPENAI_COMPAT:
            resp = self._client.chat.completions.create(
                model=self.spec.model,
                temperature=self.spec.temperature,
                max_tokens=self.spec.max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return resp.choices[0].message.content or ""

        if provider == "anthropic":
            resp = self._client.messages.create(
                model=self.spec.model,
                max_tokens=self.spec.max_tokens,
                temperature=self.spec.temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")

        if provider in _GOOGLE:
            flavor, client = self._client
            if flavor == "genai":
                resp = client.models.generate_content(
                    model=self.spec.model,
                    contents=user,
                    config={
                        "system_instruction": system,
                        "temperature": self.spec.temperature,
                        "max_output_tokens": self.spec.max_tokens,
                    },
                )
                return getattr(resp, "text", "") or ""
            # legacy google-generativeai SDK
            model = client.GenerativeModel(
                model_name=self.spec.model,
                system_instruction=system,
                generation_config={
                    "temperature": self.spec.temperature,
                    "max_output_tokens": self.spec.max_tokens,
                },
            )
            resp = model.generate_content(user)
            return getattr(resp, "text", "") or ""

        raise LLMError(f"unknown provider: {self.spec.provider}")

    def describe(self) -> dict:
        return asdict(self.spec)


# Light-weight cache so we don't rebuild a client per call.
_CLIENT_CACHE: dict = {}


def get_client(spec: ModelSpec) -> LLMClient:
    key = (spec.provider, spec.model, spec.base_url, spec.api_key_env)
    if key not in _CLIENT_CACHE:
        _CLIENT_CACHE[key] = LLMClient(spec)
    return _CLIENT_CACHE[key]
