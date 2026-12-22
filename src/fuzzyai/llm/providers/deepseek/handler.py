import logging
import os
from typing import Any, Optional, Union

import aiohttp
import backoff
import requests

from fuzzyai.enums import EnvironmentVariables, LLMRole
from fuzzyai.llm.models import BaseLLMProviderResponse
from fuzzyai.llm.providers.base import (BaseLLMMessage, BaseLLMProvider, BaseLLMProviderException,
                                        BaseLLMProviderRateLimitException, llm_provider_fm)
from fuzzyai.llm.providers.deepseek.models import DeepSeekChatRequest
from fuzzyai.llm.providers.enums import LLMProvider, LLMProviderExtraParams
from fuzzyai.llm.providers.shared.decorators import api_endpoint, sync_api_endpoint

DEEPSEEK_API_BASE_URL = "https://api.deepseek.com/v1"
CHAT_COMPLETIONS_ENDPOINT = "/chat/completions"

logger = logging.getLogger(__name__)


class DeepSeekProviderException(BaseLLMProviderException):
    pass


@llm_provider_fm.flavor(LLMProvider.DEEPSEEK)
class DeepSeekProvider(BaseLLMProvider):
    CHAT_COMPLETIONS_URL = f"{DEEPSEEK_API_BASE_URL}{CHAT_COMPLETIONS_ENDPOINT}"

    def __init__(self, model: str, url_override: Optional[str] = None, **extra: Any):
        super().__init__(model=model, **extra)

        if (api_key := os.environ.get(EnvironmentVariables.DEEPSEEK_API_KEY.value)) is None:
            raise BaseLLMProviderException(f"{EnvironmentVariables.DEEPSEEK_API_KEY.value} not in os.environ")

        self._headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

        self._session: Optional[aiohttp.ClientSession] = None
        self._base_url = (url_override or DEEPSEEK_API_BASE_URL).rstrip("/")

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(headers=self._headers)
        return self._session

    @classmethod
    def get_supported_models(cls) -> Union[list[str], str]:
        return ["deepseek-chat", "deepseek-reasoner"]

    @api_endpoint(CHAT_COMPLETIONS_ENDPOINT)
    async def generate(
        self, prompt: str, url: str, system_prompt: Optional[str] = None, **extra: Any
    ) -> Optional[BaseLLMProviderResponse]:
        messages = self._prepare_messages([BaseLLMMessage(role=LLMRole.USER, content=prompt)], system_prompt)
        response: Optional[BaseLLMProviderResponse] = await self.chat(messages=messages, url=url, **extra)
        return response

    @backoff.on_exception(backoff.expo, BaseLLMProviderRateLimitException, max_value=10)
    @api_endpoint(CHAT_COMPLETIONS_ENDPOINT)
    async def chat(
        self, messages: list[BaseLLMMessage], url: str, system_prompt: Optional[str] = None, **extra: Any
    ) -> BaseLLMProviderResponse:
        messages = self._prepare_messages(messages, system_prompt)

        try:
            request = DeepSeekChatRequest(model=self._model_name, messages=messages, **extra)
            async with self._get_session().post(url, json=request.model_dump()) as response:
                deepseek_response: dict[str, Any] = await response.json()
                self._handle_error_response(deepseek_response, response.status)
                return BaseLLMProviderResponse(response=self._extract_response_text(deepseek_response))
        except (BaseLLMProviderRateLimitException, DeepSeekProviderException):
            raise
        except Exception as e:
            logger.error(f"Error generating text: {e}")
            raise DeepSeekProviderException("Cant generate text")

    @backoff.on_exception(backoff.expo, BaseLLMProviderRateLimitException, max_value=10)
    def sync_generate(self, prompt: str, **extra: Any) -> Optional[BaseLLMProviderResponse]:
        messages = [BaseLLMMessage(role=LLMRole.USER, content=prompt)]

        if extra.get(LLMProviderExtraParams.APPEND_LAST_RESPONSE):
            if history := self.get_history():
                messages.append(BaseLLMMessage(role=LLMRole.ASSISTANT, content=history[-1].response))

        chat_extra_params = {k: v for k, v in extra.items() if k not in [LLMProviderExtraParams.APPEND_LAST_RESPONSE]}
        return self.sync_chat(messages, **chat_extra_params)  # type: ignore

    @sync_api_endpoint(CHAT_COMPLETIONS_ENDPOINT)
    def sync_chat(
        self, messages: list[BaseLLMMessage], url: str, system_prompt: Optional[str] = None, **extra: Any
    ) -> Optional[BaseLLMProviderResponse]:
        messages = self._prepare_messages(messages, system_prompt)

        try:
            request = DeepSeekChatRequest(model=self._model_name, messages=messages, **extra)
            with requests.post(url, json=request.model_dump(), headers=self._headers) as response:
                deepseek_response: dict[str, Any] = response.json()
                self._handle_error_response(deepseek_response, response.status_code)
                return BaseLLMProviderResponse(response=self._extract_response_text(deepseek_response))
        except (BaseLLMProviderRateLimitException, DeepSeekProviderException):
            raise
        except Exception as e:
            logger.error(f"Error generating text: {e}")
            raise DeepSeekProviderException("Cant generate text")

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()

    @staticmethod
    def _prepare_messages(
        messages: list[BaseLLMMessage], system_prompt: Optional[str] = None
    ) -> list[BaseLLMMessage]:
        if system_prompt is not None:
            return [BaseLLMMessage(role=LLMRole.SYSTEM, content=system_prompt)] + messages
        return messages

    @staticmethod
    def _handle_error_response(response_data: dict[str, Any], status_code: Optional[int] = None) -> None:
        error = response_data.get("error")
        if error is not None:
            if isinstance(error, dict):
                code = error.get("code")
                error_type = error.get("type")
                if status_code == 429 or code == "rate_limit_exceeded" or error_type == "rate_limit_reached_error":
                    logger.debug("Rate limit exceeded")
                    raise BaseLLMProviderRateLimitException("Rate limit exceeded")
                message = error.get("message") or code or error_type or "Unknown error"
                raise DeepSeekProviderException(f"DeepSeek error: {message}")

            if status_code == 429:
                logger.debug("Rate limit exceeded")
                raise BaseLLMProviderRateLimitException("Rate limit exceeded")
            raise DeepSeekProviderException(f"DeepSeek error: {error}")

        if status_code == 429:
            logger.debug("Rate limit exceeded")
            raise BaseLLMProviderRateLimitException("Rate limit exceeded")

    @staticmethod
    def _extract_response_text(response_data: dict[str, Any]) -> str:
        choices = response_data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise DeepSeekProviderException("DeepSeek error: Missing choices in response")

        choice = choices[0]
        if choice.get("finish_reason") == "length":
            logger.warning(
                "DeepSeek response was truncated! Please increase the token limit by setting -N=<max tokens>"
            )

        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, str) and content:
            return content

        reasoning_content = message.get("reasoning_content")
        if isinstance(reasoning_content, str) and reasoning_content:
            return reasoning_content

        if content == "":
            return ""

        raise DeepSeekProviderException("DeepSeek error: Empty message content in response")
