"""
Gemini thinking 설정 모델별 분기 검증 (core/news/analyzer.py)

- gemini-3.5-flash-lite 는 thinking_budget=0 을 400 INVALID_ARGUMENT 로 거부하므로
  thinking_level=MINIMAL 을 보내야 한다.
- 3.5 미만 모델(예: gemini-3.1-flash-lite)은 기존대로 thinking_budget=0 을 보낸다.

실행: python -m pytest tests/test_gemini_thinking_config.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.news.analyzer import GeminiAnalyzer  # noqa: E402


def test_model_version_detection() -> None:
    assert GeminiAnalyzer._uses_thinking_level("gemini-3.5-flash-lite") is True
    assert GeminiAnalyzer._uses_thinking_level("gemini-3.5-flash") is True
    assert GeminiAnalyzer._uses_thinking_level("gemini-3.8-flash") is True
    assert GeminiAnalyzer._uses_thinking_level("gemini-4.0-flash") is True
    assert GeminiAnalyzer._uses_thinking_level("gemini-3.1-flash-lite") is False
    assert GeminiAnalyzer._uses_thinking_level("gemini-2.5-flash") is False
    assert GeminiAnalyzer._uses_thinking_level("") is False


def test_flash_lite_uses_thinking_level_minimal() -> None:
    cfg = GeminiAnalyzer._make_config(json_mode=True, model="gemini-3.5-flash-lite")
    dumped = cfg.thinking_config.model_dump(exclude_none=True, by_alias=True)
    assert dumped.get("thinkingLevel") == "MINIMAL"
    assert "thinkingBudget" not in dumped


def test_older_lite_keeps_thinking_budget_zero() -> None:
    cfg = GeminiAnalyzer._make_config(json_mode=True, model="gemini-3.1-flash-lite")
    dumped = cfg.thinking_config.model_dump(exclude_none=True, by_alias=True)
    assert dumped.get("thinkingBudget") == 0
    assert "thinkingLevel" not in dumped


def test_include_thinking_false_omits_thinking_config() -> None:
    cfg = GeminiAnalyzer._make_config(
        json_mode=True, model="gemini-3.5-flash-lite", include_thinking=False
    )
    assert cfg.thinking_config is None
    assert cfg.response_mime_type == "application/json"
