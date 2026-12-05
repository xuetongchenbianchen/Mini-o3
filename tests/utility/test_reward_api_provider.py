"""Check API compatibility without credentials or network calls."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.mark.parametrize("provider", ["azure", "openai"])
def test_reward_provider_preserves_model_and_request(monkeypatch, provider):
    sdk = SimpleNamespace(OpenAI=MagicMock(), AzureOpenAI=MagicMock())
    constructor = sdk.OpenAI if provider == "openai" else sdk.AzureOpenAI
    constructor.return_value.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Score: 1"))]
    )
    monkeypatch.setitem(__import__("sys").modules, "openai", sdk)
    monkeypatch.setenv("MINIO3_REWARD_PROVIDER", provider)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("API_KEY", "test-azure-key")
    monkeypatch.setenv("API_VERSION", "test-version")
    monkeypatch.setenv("END_POINT", "https://example.invalid")
    monkeypatch.delenv("MINIO3_REWARD_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    path = Path(__file__).resolve().parents[2] / "verl/utils/reward_score/general_qa_tool.py"
    spec = importlib.util.spec_from_file_location("reward_provider_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.client.query([], "question", system_prompt="system") == "1"
    request = constructor.return_value.chat.completions.create.call_args.kwargs
    assert request["model"] == "gpt-4o-2024-11-20"
    assert request["temperature"] == 0
    assert request["messages"] == [
        {"role": "system", "content": [{"type": "text", "text": "system"}]},
        {"role": "user", "content": [{"type": "text", "text": "question"}]},
    ]
    if provider == "openai":
        assert constructor.call_args.kwargs["api_key"] == "test-key"
        sdk.AzureOpenAI.assert_not_called()
    else:
        assert constructor.call_args.kwargs == {
            "azure_endpoint": "https://example.invalid",
            "api_version": "test-version", "api_key": "test-azure-key",
        }
        sdk.OpenAI.assert_not_called()
