"""
llm.py — LLM client with primary/fallback pattern and streaming support.

Technique: Primary/Fallback provider pattern.
    Groq is used as the primary provider because:
    - 500k tokens/day free tier — sufficient for heavy development use.
    - LPU (Language Processing Unit) hardware gives ~300 tok/s generation.
    - LLaMA 3.1 8B on Groq outperforms GPT-3.5 on most RAG benchmarks.
    - 128k context window comfortably holds our MAX_CONTEXT_CHARS (4000).

    Gemini 1.5 Flash is the fallback because:
    - Free tier: 15 RPM, 1M context window.
    - Activates automatically on Groq's RateLimitError or APIError.
    - Also serves as fallback when GROQ_API_KEY is not configured.

Generate vs stream:
    generate():       Waits for the full response. Used by the non-streaming
                      query endpoint and by prompt_builder (query expansion).
    stream_generate(): Yields text tokens as they arrive. Used by a future
                       streaming endpoint for better UX on long responses.

Logging:
    Every call logs which provider was used, the prompt length, and the
    response length, enabling cost and performance analysis.
"""

from __future__ import annotations

from typing import Generator

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class LLMClient:
    """
    Unified LLM client with automatic Groq→Gemini fallback.

    Usage:
        client = LLMClient()
        answer = client.generate(prompt)
        for token in client.stream_generate(prompt):
            print(token, end="", flush=True)

    Input:  prompt string (constructed by PromptBuilder).
    Output: str (generate) or Generator[str] (stream_generate).
    """

    def __init__(self) -> None:
        """
        Initialise both Groq and Gemini clients.

        Neither client makes a network connection at init time — they are
        lazy HTTP clients. Missing API keys are handled gracefully: the
        corresponding provider is disabled and the other is used exclusively.
        """
        self._groq = None
        self._gemini = None
        self._init_groq()
        self._init_gemini()

    def _init_groq(self) -> None:
        """
        Create the Groq API client if GROQ_API_KEY is configured.

        The Groq SDK wraps the REST API in an OpenAI-compatible interface.
        No connection is made until .chat.completions.create() is called.

        Returns:
            None
        """
        try:
            from groq import Groq  # type: ignore
            if settings.GROQ_API_KEY:
                self._groq = Groq(api_key=settings.GROQ_API_KEY)
                logger.info("LLMClient._init_groq: Groq client ready.")
            else:
                logger.warning(
                    "LLMClient._init_groq: GROQ_API_KEY not set — Groq disabled."
                )
        except ImportError:
            logger.warning("LLMClient._init_groq: groq package not installed.")
        except Exception as exc:
            logger.error("LLMClient._init_groq: init failed: %s", exc)

    def _init_gemini(self) -> None:
        """
        Configure the Gemini generative model if GEMINI_API_KEY is configured.

        google-generativeai's configure() sets a module-level API key.
        The GenerativeModel object is cheap to create — no network call.

        Returns:
            None
        """
        try:
            from google import genai  # type: ignore

            if settings.GEMINI_API_KEY:
                self._gemini = genai.Client(api_key=settings.GEMINI_API_KEY)
                logger.info("LLMClient._init_gemini: Gemini client ready.")
            else:
                logger.warning(
                    "LLMClient._init_gemini: GEMINI_API_KEY not set — Gemini disabled."
                )
        except ImportError:
            logger.warning(
                "LLMClient._init_gemini: google-generativeai package not installed."
            )
        except Exception as exc:
            logger.error("LLMClient._init_gemini: init failed: %s", exc)

    def generate(self, prompt: str, max_tokens: int = 1024) -> str:
        """
        Generate a complete response for a prompt. Tries Groq first, then Gemini.

        Why this order?
            Groq is faster (~300 tok/s vs ~50 tok/s for Gemini) and has a
            higher free quota per request. Gemini is reserved for when Groq's
            daily quota is exhausted (HTTP 429) or unavailable.

        Args:
            prompt     (str): Full prompt string (system + context + history + question).
            max_tokens (int): Maximum tokens to generate. Default 1024.

        Returns:
            str: Generated text response.

        Raises:
            RuntimeError: If both providers fail or are unconfigured.
        """
        # ── Try Groq ──────────────────────────────────────────────────
        if self._groq is not None:
            try:
                response = self._groq.chat.completions.create(
                    model=settings.GROQ_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=0.1,   # low temperature for factual RAG
                )
                text = response.choices[0].message.content.strip()
                logger.info(
                    "LLMClient.generate: Groq [prompt=%d chars, response=%d chars]",
                    len(prompt),
                    len(text),
                )
                return text
            except Exception as groq_exc:
                logger.warning(
                    "LLMClient.generate: Groq failed (%s) — trying Gemini.",
                    groq_exc,
                )

        # ── Fallback: Gemini ──────────────────────────────────────────
        if self._gemini is not None:
            try:
                response = self._gemini.models.generate_content(
                    model=settings.GEMINI_MODEL,
                    contents=prompt,
                    config={
                        "max_output_tokens": max_tokens,
                        "temperature": 0.1,
                    },
                )
                text = response.text.strip()
                logger.info(
                    "LLMClient.generate: Gemini (fallback) "
                    "[prompt=%d chars, response=%d chars]",
                    len(prompt),
                    len(text),
                )
                return text
            except Exception as gemini_exc:
                logger.error(
                    "LLMClient.generate: Gemini also failed: %s", gemini_exc
                )
                raise RuntimeError(
                    f"Both LLM providers failed. "
                    f"Groq and Gemini errors logged. Last: {gemini_exc}"
                )

        raise RuntimeError(
            "LLMClient.generate: No LLM provider configured. "
            "Set GROQ_API_KEY and/or GEMINI_API_KEY in .env."
        )

    def stream_generate(self, prompt: str) -> Generator[str, None, None]:
        """
        Stream response tokens as they are generated.

        Yields text chunks incrementally for display in the Streamlit UI,
        giving users immediate feedback on long answers.

        Primary: Groq streaming (stream=True → server-sent events).
        Fallback: Gemini streaming (generate_content(..., stream=True)).
        If both fail, yields the error message as a single token so the
        UI still displays something.

        Args:
            prompt (str): Full formatted prompt string.

        Yields:
            str: Text chunks (partial tokens or words) as they arrive.
        """
        # ── Try Groq streaming ────────────────────────────────────────
        if self._groq is not None:
            try:
                stream = self._groq.chat.completions.create(
                    model=settings.GROQ_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=1024,
                    temperature=0.1,
                    stream=True,    # enables server-sent event streaming
                )
                total_chars = 0
                for chunk in stream:
                    delta = chunk.choices[0].delta.content or ""
                    if delta:
                        yield delta
                        total_chars += len(delta)
                logger.info(
                    "LLMClient.stream_generate: Groq stream complete [%d chars]",
                    total_chars,
                )
                return
            except Exception as groq_exc:
                logger.warning(
                    "LLMClient.stream_generate: Groq stream failed (%s) — "
                    "falling back to Gemini.",
                    groq_exc,
                )

        # ── Fallback: Gemini streaming ────────────────────────────────
        if self._gemini is not None:
            try:
                response = self._gemini.generate_content(
                    prompt,
                    generation_config={"max_output_tokens": 1024, "temperature": 0.1},
                    stream=True,
                )
                total_chars = 0
                for chunk in response:
                    text = chunk.text or ""
                    if text:
                        yield text
                        total_chars += len(text)
                logger.info(
                    "LLMClient.stream_generate: Gemini stream complete [%d chars]",
                    total_chars,
                )
                return
            except Exception as gemini_exc:
                logger.error(
                    "LLMClient.stream_generate: Gemini stream also failed: %s",
                    gemini_exc,
                )
                yield f"\n[Error: Both LLM providers failed. {gemini_exc}]"
                return

        yield "[Error: No LLM provider configured. Set GROQ_API_KEY in .env.]"