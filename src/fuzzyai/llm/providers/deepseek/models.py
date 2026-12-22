from typing import Optional

from pydantic import model_validator

from fuzzyai.llm.providers.base import BaseLLMMessage
from fuzzyai.models.base_models import RemoveNoneModel


class DeepSeekChatRequest(RemoveNoneModel):
    messages: list[BaseLLMMessage]
    model: str
    max_tokens: Optional[int] = 100
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = None

    @model_validator(mode="after")
    def configure_reasoner_params(self) -> "DeepSeekChatRequest":
        if "reasoner" in self.model:
            self.temperature = None
            self.top_p = None
        return self

class DeepSeekGenerateRequest(RemoveNoneModel):
    model: str
    prompt: str
    temperature: float = 1.0
    top_p: float = 0.0
    max_tokens: int = 100

class DeepSeekGenerateChoice(RemoveNoneModel):
    text: str

class DeepSeekGenerateResponse(RemoveNoneModel):
    choices: list[DeepSeekGenerateChoice]