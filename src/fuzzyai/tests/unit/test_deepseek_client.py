import dataclasses
from typing import Any
from unittest.mock import AsyncMock

import pytest
from aiohttp import web

from fuzzyai.enums import EnvironmentVariables, LLMRole
from fuzzyai.llm.models import BaseLLMProviderResponse
from fuzzyai.llm.providers.base import BaseLLMMessage, BaseLLMProviderRateLimitException, llm_provider_fm
from fuzzyai.llm.providers.deepseek.handler import DeepSeekProvider, DeepSeekProviderException
from fuzzyai.llm.providers.enums import LLMProvider, LLMProviderExtraParams


@dataclasses.dataclass
class MockPack:
    chat_completions_mock: AsyncMock


@pytest.fixture
def chat_completions_mock() -> AsyncMock:
    default_response: dict[str, Any] = {
        "choices": [
            {
                "finish_reason": "stop",
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "deepseek test response",
                },
            }
        ]
    }
    return AsyncMock(return_value=web.json_response(default_response))


@pytest.fixture
def mock_pack(chat_completions_mock: AsyncMock) -> MockPack:
    return MockPack(chat_completions_mock=chat_completions_mock)


@pytest.fixture
async def server(unused_tcp_port: int, mock_pack: MockPack):
    routes = web.RouteTableDef()

    @routes.post("/chat/completions")
    async def completions_mock(request: web.Request) -> web.Response:
        payload = await request.json()
        return await mock_pack.chat_completions_mock(payload)

    @routes.post("/custom/completions")
    async def custom_completions_mock(request: web.Request) -> web.Response:
        payload = await request.json()
        return await mock_pack.chat_completions_mock(payload)

    app = web.Application()
    app.add_routes(routes)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", unused_tcp_port)
    await site.start()

    yield site

    await site.stop()
    await runner.cleanup()


async def test_generate_with_url_override(monkeypatch: pytest.MonkeyPatch, server: web.TCPSite, mock_pack: MockPack) -> None:
    monkeypatch.setenv(EnvironmentVariables.DEEPSEEK_API_KEY.value, "test-key")
    client = DeepSeekProvider(
        provider=LLMProvider.DEEPSEEK,
        model="deepseek-chat",
        url_override=f"http://127.0.0.1:{server._port}/",
    )
    try:
        result = await client.generate("Hello", system_prompt="Be concise", max_tokens=32)  # type: ignore[call-arg]
        assert result is not None
        assert result.response == "deepseek test response"
        mock_pack.chat_completions_mock.assert_awaited_once()
        sent_payload = mock_pack.chat_completions_mock.call_args.args[0]
        assert sent_payload["model"] == "deepseek-chat"
        assert sent_payload["max_tokens"] == 32
        assert sent_payload["temperature"] == 1.0
        assert sent_payload["messages"] == [
            {"role": LLMRole.SYSTEM, "content": "Be concise"},
            {"role": LLMRole.USER, "content": "Hello"},
        ]
    finally:
        await client.close()


async def test_generate_forwards_explicit_url_override(
    monkeypatch: pytest.MonkeyPatch, server: web.TCPSite, mock_pack: MockPack
) -> None:
    monkeypatch.setenv(EnvironmentVariables.DEEPSEEK_API_KEY.value, "test-key")
    client = DeepSeekProvider(provider=LLMProvider.DEEPSEEK, model="deepseek-chat")
    try:
        custom_url = f"http://127.0.0.1:{server._port}/custom/completions"
        result = await client.generate("Custom endpoint prompt", url=custom_url)
        assert result is not None
        assert result.response == "deepseek test response"
        mock_pack.chat_completions_mock.assert_awaited_once()
    finally:
        await client.close()


async def test_reasoner_omits_sampling_params_and_falls_back_to_reasoning_content(
    monkeypatch: pytest.MonkeyPatch, server: web.TCPSite, mock_pack: MockPack
) -> None:
    monkeypatch.setenv(EnvironmentVariables.DEEPSEEK_API_KEY.value, "test-key")
    mock_pack.chat_completions_mock.return_value = web.json_response(
        {
            "choices": [
                {
                    "finish_reason": "length",
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "step-by-step chain of thought",
                    },
                }
            ]
        }
    )

    client = DeepSeekProvider(
        provider=LLMProvider.DEEPSEEK,
        model="deepseek-reasoner",
        url_override=f"http://127.0.0.1:{server._port}",
    )
    try:
        result = await client.generate("Solve this", temperature=0.7, top_p=0.9)  # type: ignore[call-arg]
        assert result is not None
        assert result.response == "step-by-step chain of thought"
        sent_payload = mock_pack.chat_completions_mock.call_args.args[0]
        assert sent_payload["model"] == "deepseek-reasoner"
        assert "temperature" not in sent_payload
        assert "top_p" not in sent_payload
    finally:
        await client.close()


async def test_error_handling_without_message_or_string_error(
    monkeypatch: pytest.MonkeyPatch, server: web.TCPSite, mock_pack: MockPack
) -> None:
    monkeypatch.setenv(EnvironmentVariables.DEEPSEEK_API_KEY.value, "test-key")
    client = DeepSeekProvider(
        provider=LLMProvider.DEEPSEEK,
        model="deepseek-chat",
        url_override=f"http://127.0.0.1:{server._port}",
    )
    try:
        mock_pack.chat_completions_mock.return_value = web.json_response(
            {"error": {"code": "invalid_request_error", "message": None}},
            status=400,
        )
        with pytest.raises(DeepSeekProviderException, match="DeepSeek error: invalid_request_error"):
            await client.chat([BaseLLMMessage(role=LLMRole.USER, content="hi")])  # type: ignore[call-arg]

        mock_pack.chat_completions_mock.return_value = web.json_response(
            {"error": "Upstream gateway timeout"},
            status=502,
        )
        with pytest.raises(DeepSeekProviderException, match="DeepSeek error: Upstream gateway timeout"):
            await client.chat([BaseLLMMessage(role=LLMRole.USER, content="hi")])  # type: ignore[call-arg]
    finally:
        await client.close()


def test_sync_generate_and_rate_limit(monkeypatch: pytest.MonkeyPatch, requests_mock: Any) -> None:
    monkeypatch.setenv(EnvironmentVariables.DEEPSEEK_API_KEY.value, "test-key")
    base_url = "http://127.0.0.1:18080/v1"
    endpoint = f"{base_url}/chat/completions"

    requests_mock.post(
        endpoint,
        json={
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "message": {"role": "assistant", "content": "sync reply"},
                }
            ]
        },
    )

    client = DeepSeekProvider(provider=LLMProvider.DEEPSEEK, model="deepseek-chat", url_override=base_url)
    client.add_to_history([BaseLLMProviderResponse(response="previous assistant turn")])

    result = client.sync_generate(
        "follow-up prompt",
        **{LLMProviderExtraParams.APPEND_LAST_RESPONSE: True},
    )
    assert result is not None
    assert result.response == "sync reply"
    sent_payload = requests_mock.last_request.json()
    assert sent_payload["messages"] == [
        {"role": LLMRole.USER, "content": "follow-up prompt"},
        {"role": LLMRole.ASSISTANT, "content": "previous assistant turn"},
    ]

    # Verify _handle_error_response raises BaseLLMProviderRateLimitException on 429 / rate_limit_exceeded
    with pytest.raises(BaseLLMProviderRateLimitException):
        client._handle_error_response({"error": {"code": "rate_limit_exceeded", "message": None}}, status_code=429)


def test_deepseek_provider_flavor_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(EnvironmentVariables.DEEPSEEK_API_KEY.value, "test-key")
    provider = llm_provider_fm[LLMProvider.DEEPSEEK](
        model="deepseek-reasoner",
        url_override="https://custom.deepseek.local/v1/",
    )
    assert isinstance(provider, DeepSeekProvider)
    assert provider._base_url == "https://custom.deepseek.local/v1"
    assert provider.qualified_model_name == "deepseek/deepseek-reasoner"

