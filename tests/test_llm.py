"""Tests for src/mailflow/features/llm.py.

All backend tests use a MockBackend — no Ollama server or MLX installation
is required.  Tests that exercise OllamaBackend / MLXBackend directly mock
out the optional dependencies via monkeypatch.
"""

from __future__ import annotations

import platform
from unittest.mock import MagicMock, patch

import pytest

from mailflow.features.llm import (
    LLMError,
    MLXBackend,
    OllamaBackend,
    detect_backend,
    extract_action_items,
    score_priority,
    select_model,
    summarize_email,
)


# ---------------------------------------------------------------------------
# MockBackend
# ---------------------------------------------------------------------------


class MockBackend:
    """Minimal in-process backend for testing email helpers."""

    def __init__(self, response: str = "mock response") -> None:
        self._response = response
        self.last_prompt = ""

    def is_available(self) -> bool:
        return True

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.3) -> str:
        self.last_prompt = prompt
        return self._response

    def get_model_name(self) -> str:
        return "mock-model"


# ---------------------------------------------------------------------------
# LLMError (1 test)
# ---------------------------------------------------------------------------


def test_llm_error_is_exception():
    """LLMError must be a subclass of Exception."""
    err = LLMError("something went wrong")
    assert isinstance(err, Exception)
    assert str(err) == "something went wrong"


# ---------------------------------------------------------------------------
# select_model (3 tests)
# ---------------------------------------------------------------------------


def test_select_model_returns_string():
    """select_model always returns a non-empty string."""
    result = select_model()
    assert isinstance(result, str)
    assert len(result) > 0


def test_select_model_high_ram(monkeypatch):
    """30 GB free → qwen3.5:35b-a3b."""
    import mailflow.features.llm as llm_mod

    mock_vm = MagicMock()
    mock_vm.available = 30 * 1024 ** 3  # 30 GB

    mock_psutil = MagicMock()
    mock_psutil.virtual_memory.return_value = mock_vm

    # select_model() does `import psutil` inside the function body.
    # Patching sys.modules ensures that local import resolves to our mock.
    with patch.dict("sys.modules", {"psutil": mock_psutil}):
        model = llm_mod.select_model()

    assert model == "qwen3.5:35b-a3b"


def test_select_model_low_ram(monkeypatch):
    """4 GB free → qwen3:8b."""
    mock_vm = MagicMock()
    mock_vm.available = 4 * 1024 ** 3  # 4 GB

    mock_psutil = MagicMock()
    mock_psutil.virtual_memory.return_value = mock_vm

    import mailflow.features.llm as llm_mod

    with patch.dict("sys.modules", {"psutil": mock_psutil}):
        model = llm_mod.select_model()

    assert model == "qwen3:8b"


# ---------------------------------------------------------------------------
# OllamaBackend (4 tests)
# ---------------------------------------------------------------------------


def test_ollama_not_available_no_openai(monkeypatch):
    """OllamaBackend.is_available() returns False when openai is not installed."""
    backend = OllamaBackend()
    # Simulate openai not being importable
    backend._openai_available = False
    # Reset cache to force re-check
    backend._avail_cache = None
    assert backend.is_available() is False


def test_ollama_not_available_server_down(monkeypatch):
    """OllamaBackend.is_available() returns False when the server is unreachable."""
    backend = OllamaBackend()
    backend._openai_available = True
    backend._avail_cache = None

    def _failing_urlopen(*args, **kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", _failing_urlopen)
    assert backend.is_available() is False


def test_ollama_availability_cached(monkeypatch):
    """A second is_available() call within the TTL returns the cached value."""
    backend = OllamaBackend()
    backend._openai_available = False
    backend._avail_cache = None

    # First call — computes False (no openai)
    result1 = backend.is_available()
    assert result1 is False

    # Patch _check_availability to detect if it's called again
    called = {"count": 0}
    original_check = backend._check_availability

    def counting_check():
        called["count"] += 1
        return original_check()

    backend._check_availability = counting_check  # type: ignore[method-assign]

    # Second call within TTL — should NOT call _check_availability again
    result2 = backend.is_available()
    assert result2 is False
    assert called["count"] == 0, "_check_availability was called again within TTL"


def test_ollama_get_model_name():
    """get_model_name returns the model string passed at construction."""
    backend = OllamaBackend(model="my-custom-model")
    assert backend.get_model_name() == "my-custom-model"


# ---------------------------------------------------------------------------
# MLXBackend (3 tests)
# ---------------------------------------------------------------------------


def test_mlx_not_available_no_mlx_lm():
    """MLXBackend.is_available() returns False when mlx_lm is not installed."""
    backend = MLXBackend()
    backend._mlx_available = False
    assert backend.is_available() is False


def test_mlx_not_available_non_arm(monkeypatch):
    """MLXBackend.is_available() returns False on x86_64 even if mlx_lm is present."""
    backend = MLXBackend()
    backend._mlx_available = True
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    assert backend.is_available() is False


def test_mlx_get_model_name():
    """get_model_name returns the model name passed at construction."""
    backend = MLXBackend(model_name="mlx-community/SomeModel")
    assert backend.get_model_name() == "mlx-community/SomeModel"


# ---------------------------------------------------------------------------
# detect_backend (2 tests)
# ---------------------------------------------------------------------------


def test_detect_backend_returns_none_when_nothing_available(monkeypatch):
    """detect_backend returns None when both Ollama and MLX are unavailable."""
    with patch("mailflow.features.llm.OllamaBackend") as MockOllama, \
         patch("mailflow.features.llm.MLXBackend") as MockMLX:
        mock_ollama_inst = MagicMock()
        mock_ollama_inst.is_available.return_value = False
        MockOllama.return_value = mock_ollama_inst

        mock_mlx_inst = MagicMock()
        mock_mlx_inst.is_available.return_value = False
        MockMLX.return_value = mock_mlx_inst

        result = detect_backend()

    assert result is None


def test_detect_backend_prefers_ollama(monkeypatch):
    """detect_backend prefers OllamaBackend when both are available."""
    with patch("mailflow.features.llm.OllamaBackend") as MockOllama, \
         patch("mailflow.features.llm.MLXBackend") as MockMLX:
        mock_ollama_inst = MagicMock(spec=OllamaBackend)
        mock_ollama_inst.is_available.return_value = True
        mock_ollama_inst.get_model_name.return_value = "qwen3:8b"
        MockOllama.return_value = mock_ollama_inst

        mock_mlx_inst = MagicMock(spec=MLXBackend)
        mock_mlx_inst.is_available.return_value = True
        MockMLX.return_value = mock_mlx_inst

        result = detect_backend()

    # Should be the Ollama instance, not MLX
    assert result is mock_ollama_inst
    mock_mlx_inst.is_available.assert_not_called()


# ---------------------------------------------------------------------------
# summarize_email (3 tests)
# ---------------------------------------------------------------------------


def test_summarize_with_mock_backend():
    """summarize_email returns the backend's generated text."""
    backend = MockBackend("The email asks for a budget review.")
    result = summarize_email(backend, "Budget review", "Please review Q3.", "alice@example.com")
    assert result == "The email asks for a budget review."


def test_summarize_none_backend():
    """summarize_email returns empty string when backend is None."""
    result = summarize_email(None, "Subject", "Body", "sender@example.com")
    assert result == ""


def test_summarize_includes_subject_in_prompt():
    """The subject text must appear somewhere in the prompt sent to the backend."""
    backend = MockBackend("summary")
    summarize_email(backend, "Unique subject XYZ123", "body text", "a@b.com")
    assert "Unique subject XYZ123" in backend.last_prompt


# ---------------------------------------------------------------------------
# extract_action_items (3 tests)
# ---------------------------------------------------------------------------


def test_extract_with_json_response():
    """A clean JSON array response is parsed into a Python list."""
    backend = MockBackend('["Reply by Friday", "Send the report"]')
    result = extract_action_items(backend, "Tasks", "See attached.")
    assert result == ["Reply by Friday", "Send the report"]


def test_extract_with_preamble():
    """JSON array embedded in surrounding text is still parsed correctly."""
    backend = MockBackend('Here are the items: ["Book meeting", "Review PR"]  some trailing text')
    result = extract_action_items(backend, "FYI", "body")
    assert "Book meeting" in result
    assert "Review PR" in result


def test_extract_none_backend():
    """extract_action_items returns empty list when backend is None."""
    result = extract_action_items(None, "Subject", "Body")
    assert result == []


# ---------------------------------------------------------------------------
# score_priority (4 tests)
# ---------------------------------------------------------------------------


def test_score_with_numeric_response():
    """A bare float response is parsed and returned directly."""
    backend = MockBackend("0.8")
    result = score_priority(backend, "Urgent meeting", "Please attend.", "boss@corp.com")
    assert result == pytest.approx(0.8)


def test_score_with_text_response():
    """A float embedded in prose is extracted and returned."""
    backend = MockBackend("The score is 0.75.")
    result = score_priority(backend, "Meeting", "Body.", "a@b.com")
    assert result == pytest.approx(0.75)


def test_score_none_backend():
    """score_priority returns 0.5 (neutral) when backend is None."""
    result = score_priority(None, "Subject", "Body", "sender@example.com")
    assert result == pytest.approx(0.5)


def test_score_clamped():
    """A score > 1.0 is clamped to 1.0."""
    backend = MockBackend("1.5")
    result = score_priority(backend, "Very urgent", "ASAP!", "ceo@corp.com")
    assert result == pytest.approx(1.0)
