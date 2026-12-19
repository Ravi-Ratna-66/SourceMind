"""
LLM provider selection.

settings.LLM_PROVIDER picks the PRIMARY provider. make_llm(provider=...) always
builds that exact provider with no fallback -- used when a specific provider is
requested on purpose (e.g. the eval harness pinning one provider for a whole run).

make_llm_with_fallback(), used by the app's normal answer path (core/rag_engine.py),
chains the primary provider with LangChain's `.with_fallbacks()` across the other
FREE_PROVIDERS that have a key configured (groq -> cloudflare -> gemini, in that
fixed order, primary tried first). If a call fails for ANY reason -- rate limit,
invalid key, quota, timeout -- it silently retries on the next free provider in the
chain. DeepSeek is paid and is deliberately never auto-selected; switch to it by
hand in LLM_PROVIDER if the free providers are all exhausted.

  groq        ChatGroq, openai/gpt-oss-120b (main) + gpt-oss-20b (fast)
  deepseek    ChatOpenAI against api.deepseek.com, deepseek-flash, thinking off
  cloudflare  ChatOpenAI against Workers AI's OpenAI-compatible endpoint
  gemini      ChatGoogleGenerativeAI, gemini-flash-latest (main) + gemini-3.1-flash-lite (fast)
"""
from __future__ import annotations

from typing import Literal

from config import settings

PROVIDERS = ("groq", "deepseek", "cloudflare", "gemini")

# Auto-fallback only ever chains these (never the paid DeepSeek), primary tried first.
FREE_PROVIDERS = ("groq", "cloudflare", "gemini")


class ProviderConfigError(RuntimeError):
    pass


def active_provider() -> str:
    p = (settings.LLM_PROVIDER or "groq").strip().lower()
    if p not in PROVIDERS:
        raise ProviderConfigError(f"LLM_PROVIDER must be one of {PROVIDERS}, got {p!r}")
    return p


def model_name(role: Literal["main", "fast"], provider: str | None = None) -> str:
    p = provider or active_provider()
    return getattr(settings, f"{p.upper()}_MODEL_{role.upper()}")


def describe() -> dict[str, str]:
    """What the app is running on (shown by /health and recorded by the eval harness)."""
    p = active_provider()
    return {"provider": p, "main": model_name("main", p), "fast": model_name("fast", p)}


def make_llm(role: Literal["main", "fast"], temperature: float, streaming: bool = False,
             provider: str | None = None):
    p = provider or active_provider()
    model = model_name(role, p)

    if p == "groq":
        from langchain_groq import ChatGroq
        if not settings.GROQ_API_KEY:
            raise ProviderConfigError("LLM_PROVIDER=groq but GROQ_API_KEY is not set")
        return ChatGroq(model=model, api_key=settings.GROQ_API_KEY,
                        temperature=temperature, streaming=streaming)

    if p == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        if not settings.GEMINI_API_KEY:
            raise ProviderConfigError("LLM_PROVIDER=gemini but GEMINI_API_KEY is not set")
        return ChatGoogleGenerativeAI(model=model, google_api_key=settings.GEMINI_API_KEY,
                                      temperature=temperature, max_retries=2, timeout=120)

    from langchain_openai import ChatOpenAI

    if p == "deepseek":
        if not settings.DEEPSEEK_API_KEY:
            raise ProviderConfigError("LLM_PROVIDER=deepseek but DEEPSEEK_API_KEY is not set")
        return ChatOpenAI(model=model, api_key=settings.DEEPSEEK_API_KEY,
                          base_url=settings.DEEPSEEK_BASE_URL, temperature=temperature,
                          streaming=streaming, stream_usage=True, max_retries=2, timeout=120,
                          extra_body={"thinking": {"type": "disabled"}})

    # cloudflare
    if not (settings.CLOUDFLARE_ACCOUNT_ID and settings.CLOUDFLARE_API_TOKEN):
        raise ProviderConfigError(
            "LLM_PROVIDER=cloudflare but CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN are not set")
    base = f"https://api.cloudflare.com/client/v4/accounts/{settings.CLOUDFLARE_ACCOUNT_ID}/ai/v1"
    return ChatOpenAI(model=model, api_key=settings.CLOUDFLARE_API_TOKEN, base_url=base,
                      temperature=temperature, streaming=streaming, stream_usage=True,
                      max_retries=2, timeout=120)


def _has_key(provider: str) -> bool:
    if provider == "groq":
        return bool(settings.GROQ_API_KEY)
    if provider == "deepseek":
        return bool(settings.DEEPSEEK_API_KEY)
    if provider == "cloudflare":
        return bool(settings.CLOUDFLARE_ACCOUNT_ID and settings.CLOUDFLARE_API_TOKEN)
    if provider == "gemini":
        return bool(settings.GEMINI_API_KEY)
    return False


def _groq_keys() -> list[str]:
    """GROQ_API_KEY followed by every key in GROQ_API_KEYS_EXTRA (comma-separated),
    deduplicated, each with its own separate 200K-tokens/day quota."""
    keys = [settings.GROQ_API_KEY] if settings.GROQ_API_KEY else []
    for k in settings.GROQ_API_KEYS_EXTRA.split(","):
        k = k.strip()
        if k and k not in keys:
            keys.append(k)
    return keys


def _groq_llms(role: Literal["main", "fast"], temperature: float, streaming: bool):
    """One ChatGroq per configured key, in order -- all tried before moving on to
    the next provider in the fallback chain."""
    from langchain_groq import ChatGroq
    model = model_name(role, "groq")
    return [
        ChatGroq(model=model, api_key=key, temperature=temperature, streaming=streaming)
        for key in _groq_keys()
    ]


def make_llm_with_fallback(role: Literal["main", "fast"], temperature: float, streaming: bool = False):
    """
    Primary provider (settings.LLM_PROVIDER), then every other configured provider
    in FREE_PROVIDERS, chained with LangChain's `.with_fallbacks()`. Groq expands to
    one entry per key in `_groq_keys()` -- all tried, in order, before moving to the
    next provider. A call that fails on an entry (rate limit, bad key, quota,
    timeout...) is silently retried on the next one in the chain. Raises
    ProviderConfigError if nothing in the chain has a key configured at all.
    """
    primary_name = active_provider()
    chain = [primary_name] + [p for p in FREE_PROVIDERS if p != primary_name]

    llms = []
    for name in chain:
        if name == "groq":
            llms.extend(_groq_llms(role, temperature, streaming))
            continue
        if not _has_key(name):
            continue
        try:
            llms.append(make_llm(role, temperature, streaming, provider=name))
        except ProviderConfigError:
            continue

    if not llms:
        raise ProviderConfigError(
            f"No provider in {chain} has an API key configured. Set at least one of "
            "GROQ_API_KEY / CLOUDFLARE_ACCOUNT_ID+CLOUDFLARE_API_TOKEN / GEMINI_API_KEY."
        )

    primary, fallbacks = llms[0], llms[1:]
    return primary.with_fallbacks(fallbacks) if fallbacks else primary
