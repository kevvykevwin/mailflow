"""LLM abstraction layer for mailflow.

Provides pluggable backends (Ollama via OpenAI client, MLX as fallback)
and email-specific helpers: summarize_email, extract_action_items, score_priority.

All optional dependencies (openai, mlx_lm, psutil) are imported inside
try/except blocks so this module loads cleanly even when they are absent.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import threading
import time
from typing import Protocol, runtime_checkable

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Custom exception
# ─────────────────────────────────────────────


class LLMError(Exception):
    """Raised when LLM inference fails."""


# ─────────────────────────────────────────────
# Protocol
# ─────────────────────────────────────────────


@runtime_checkable
class LLMBackend(Protocol):
    """Protocol for LLM inference backends."""

    def is_available(self) -> bool: ...
    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.3) -> str: ...
    def get_model_name(self) -> str: ...


# ─────────────────────────────────────────────
# Model selection
# ─────────────────────────────────────────────


def select_model() -> str:
    """Return a recommended Ollama model name based on available RAM.

    Checks free RAM via psutil first; falls back to os.sysconf on platforms
    that expose SC_AVPHYS_PAGES / SC_PAGE_SIZE (macOS, Linux).
    """
    free_gb: float = 0.0

    try:
        import psutil  # type: ignore[import-untyped]

        free_gb = psutil.virtual_memory().available / (1024 ** 3)
    except Exception:
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            avail_pages = os.sysconf("SC_AVPHYS_PAGES")
            free_gb = (page_size * avail_pages) / (1024 ** 3)
        except (AttributeError, ValueError, OSError):
            log.debug("Unable to determine available RAM; defaulting to qwen3:8b")

    if free_gb >= 22:
        model = "qwen3.5:35b-a3b"
    elif free_gb >= 10:
        model = "qwen3:14b"
    elif free_gb >= 6:
        model = "qwen3:8b"
    else:
        model = "qwen3:8b"

    log.debug("select_model: %.1f GB free → %s", free_gb, model)
    return model


# ─────────────────────────────────────────────
# OllamaBackend
# ─────────────────────────────────────────────

_AVAILABILITY_TTL = 60  # seconds


class OllamaBackend:
    """LLM backend that calls Ollama via the OpenAI-compatible REST API."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str | None = None,
    ) -> None:
        self._base_url = base_url
        self._model = model or select_model()

        self._client: object | None = None
        try:
            import openai
            self._openai_available = True
            self._client = openai.OpenAI(api_key="ollama", base_url=self._base_url)
        except ImportError:
            self._openai_available = False
            log.debug("OllamaBackend: openai package not installed")

        # Cache for is_available()
        self._avail_cache: bool | None = None
        self._avail_ts: float = 0.0
        self._avail_lock = threading.Lock()

    # ── public API ──────────────────────────

    def is_available(self) -> bool:
        """Return True if openai is importable and Ollama server is reachable.

        Result is cached for ``_AVAILABILITY_TTL`` seconds.
        """
        with self._avail_lock:
            now = time.monotonic()
            if self._avail_cache is not None and (now - self._avail_ts) < _AVAILABILITY_TTL:
                return self._avail_cache

            result = self._check_availability()
            self._avail_cache = result
            self._avail_ts = now
            return result

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> str:
        """Generate a completion via Ollama.

        Raises:
            LLMError: if the request fails for any reason.
        """
        if not self.is_available():
            raise LLMError("OllamaBackend is not available")

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            content = response.choices[0].message.content or ""
            return content
        except Exception as exc:
            raise LLMError(f"Ollama generation failed: {exc}") from exc

    def get_model_name(self) -> str:
        return self._model

    # ── private ─────────────────────────────

    def _check_availability(self) -> bool:
        if not self._openai_available:
            return False

        try:
            import urllib.request

            # Ollama exposes GET /api/tags at root — lightweight health check
            url = self._base_url.rstrip("/v1").rstrip("/") + "/api/tags"
            with urllib.request.urlopen(url, timeout=2) as resp:
                return resp.status == 200
        except Exception as exc:
            log.debug("OllamaBackend availability check failed: %s", exc)
            return False


# ─────────────────────────────────────────────
# MLXBackend
# ─────────────────────────────────────────────


class MLXBackend:
    """LLM backend using mlx_lm for on-device Apple Silicon inference."""

    def __init__(
        self,
        model_name: str = "mlx-community/Qwen3-8B-Instruct-4bit",
    ) -> None:
        self._model_name = model_name

        try:
            import mlx_lm as _mlx_lm  # noqa: F401
            self._mlx_available = True
        except ImportError:
            self._mlx_available = False
            log.debug("MLXBackend: mlx_lm package not installed")

        # Lazy-loaded model and tokenizer
        self._model: object | None = None
        self._tokenizer: object | None = None
        self._load_lock = threading.Lock()

    # ── public API ──────────────────────────

    def is_available(self) -> bool:
        """Return True if mlx_lm is installed and running on Apple Silicon."""
        if not self._mlx_available:
            return False
        machine = platform.machine().lower()
        return machine in {"arm64", "aarch64"}

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> str:
        """Generate a completion with mlx_lm.

        Model is loaded on the first call (lazy).

        Raises:
            LLMError: if mlx_lm is unavailable or generation fails.
        """
        if not self.is_available():
            raise LLMError("MLXBackend is not available")

        self._ensure_loaded()

        try:
            import mlx_lm  # type: ignore[import-untyped]

            text: str = mlx_lm.generate(
                self._model,
                self._tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                temp=temperature,
                verbose=False,
            )
            return text
        except Exception as exc:
            raise LLMError(f"MLX generation failed: {exc}") from exc

    def get_model_name(self) -> str:
        return self._model_name

    # ── private ─────────────────────────────

    def _ensure_loaded(self) -> None:
        with self._load_lock:
            if self._model is not None:
                return
            try:
                import mlx_lm  # type: ignore[import-untyped]

                log.info("MLXBackend: loading model %s …", self._model_name)
                self._model, self._tokenizer = mlx_lm.load(self._model_name)
                log.info("MLXBackend: model loaded")
            except Exception as exc:
                raise LLMError(f"Failed to load MLX model '{self._model_name}': {exc}") from exc


# ─────────────────────────────────────────────
# Auto-detection
# ─────────────────────────────────────────────


def detect_backend() -> LLMBackend | None:
    """Detect and return the best available LLM backend.

    Preference order: Ollama (easier model management) → MLX → None.
    """
    ollama = OllamaBackend()
    if ollama.is_available():
        log.info("LLM backend selected: Ollama (model=%s)", ollama.get_model_name())
        return ollama

    mlx = MLXBackend()
    if mlx.is_available():
        log.info("LLM backend selected: MLX (model=%s)", mlx.get_model_name())
        return mlx

    log.warning("No LLM backend available — email AI features will be disabled")
    return None


# ─────────────────────────────────────────────
# Module-level singleton
# ─────────────────────────────────────────────

_backend: LLMBackend | None = None
_backend_checked: bool = False
_singleton_lock = threading.Lock()


def get_backend() -> LLMBackend | None:
    """Return the auto-detected backend singleton. Thread-safe."""
    global _backend, _backend_checked
    with _singleton_lock:
        if not _backend_checked:
            _backend = detect_backend()
            _backend_checked = True
    return _backend


# ─────────────────────────────────────────────
# Email-specific helpers
# ─────────────────────────────────────────────

_SUMMARIZE_PROMPT = """\
You are a concise email assistant. Summarize the following email in 2-3 sentences.
Focus on the main point and any expected action from the recipient.
Do not include greetings or sign-offs in your summary.

From: {sender}
Subject: {subject}

{body}

Summary:"""

_ACTION_ITEMS_PROMPT = """\
You are an assistant that extracts actionable tasks from emails.
Return ONLY a JSON array of strings, each string being one clear action item.
If there are no action items, return an empty array: []
Do not include any text outside the JSON array.

Subject: {subject}

{body}

Action items JSON:"""

_PRIORITY_PROMPT = """\
You are an email priority scoring assistant.
Score the priority of the following email as a float between 0.0 (very low) and 1.0 (urgent).
Consider factors such as: urgency keywords, sender importance, deadlines, financial or legal implications.
Return ONLY the numeric score as a decimal (e.g. 0.75). No other text.

From: {sender}
Subject: {subject}
{context_section}
{body}

Priority score:"""


def summarize_email(
    backend: LLMBackend | None,
    subject: str,
    body: str,
    sender: str,
) -> str:
    """Return a 2-3 sentence summary of the email.

    Returns an empty string if *backend* is None.
    """
    if backend is None:
        log.warning("summarize_email called with no backend; returning empty string")
        return ""

    prompt = _SUMMARIZE_PROMPT.format(
        sender=sender,
        subject=subject,
        body=body.strip(),
    )

    try:
        return backend.generate(prompt, max_tokens=256, temperature=0.3).strip()
    except LLMError as exc:
        log.error("summarize_email failed: %s", exc)
        return ""


def extract_action_items(
    backend: LLMBackend | None,
    subject: str,
    body: str,
) -> list[str]:
    """Return a list of actionable items extracted from the email.

    Returns an empty list if *backend* is None or parsing fails.
    """
    if backend is None:
        log.warning("extract_action_items called with no backend; returning []")
        return []

    prompt = _ACTION_ITEMS_PROMPT.format(
        subject=subject,
        body=body.strip(),
    )

    try:
        raw = backend.generate(prompt, max_tokens=512, temperature=0.2).strip()
        # Robustly extract the JSON array even if the model adds surrounding text
        start = raw.find("[")
        end = raw.rfind("]")
        if start == -1 or end == -1:
            log.warning("extract_action_items: no JSON array found in response")
            return []
        items: list[str] = json.loads(raw[start : end + 1])
        if not isinstance(items, list):
            return []
        return [str(item) for item in items if item]
    except (LLMError, json.JSONDecodeError, ValueError) as exc:
        log.error("extract_action_items failed: %s", exc)
        return []


def score_priority(
    backend: LLMBackend | None,
    subject: str,
    body: str,
    sender: str,
    context: str = "",
) -> float:
    """Score email priority in [0.0, 1.0]. Returns 0.5 (neutral) on failure.

    Args:
        backend: LLM backend to use, or None.
        subject: Email subject line.
        body: Email body text.
        sender: Sender address or display name.
        context: Optional extra context (e.g. "sender reply rate: 0.8").

    Returns:
        Float in [0.0, 1.0]. 0.5 on any failure.
    """
    if backend is None:
        log.warning("score_priority called with no backend; returning 0.5")
        return 0.5

    context_section = f"Context: {context}\n" if context else ""
    prompt = _PRIORITY_PROMPT.format(
        sender=sender,
        subject=subject,
        context_section=context_section,
        body=body.strip(),
    )

    try:
        raw = backend.generate(prompt, max_tokens=16, temperature=0.1).strip()
        # Extract the first float-like token from the response
        for token in raw.split():
            try:
                score = float(token.rstrip(".,;"))
                return max(0.0, min(1.0, score))
            except ValueError:
                continue
        log.warning("score_priority: could not parse float from response %r", raw)
        return 0.5
    except LLMError as exc:
        log.error("score_priority failed: %s", exc)
        return 0.5
