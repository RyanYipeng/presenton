from typing import Any, List, Literal, Optional, Union
from pydantic import BaseModel
from google.genai.types import Content as GoogleContent

from models.llm_tool_call import AnthropicToolCall


class LLMMessage(BaseModel):
    pass


class LLMImageContent(BaseModel):
    """Image content for vision-capable models"""
    type: Literal["image"] = "image"
    image_url: str  # Can be data URL (data:image/png;base64,...) or HTTP URL
    media_type: Optional[str] = None  # e.g., "image/png", "image/jpeg"


class LLMTextContent(BaseModel):
    """Text content part"""
    type: Literal["text"] = "text"
    text: str


class LLMUserMessage(LLMMessage):
    role: Literal["user"] = "user"
    content: str


class LLMUserMessageWithVision(LLMMessage):
    """User message that can contain both text and images for vision models"""
    role: Literal["user"] = "user"
    content: List[Union[LLMTextContent, LLMImageContent]]


class LLMSystemMessage(LLMMessage):
    role: Literal["system"] = "system"
    content: str


class OpenAIAssistantMessage(LLMMessage):
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    tool_calls: Optional[List[dict]] = None


class GoogleAssistantMessage(LLMMessage):
    role: Literal["assistant"] = "assistant"
    content: GoogleContent


class AnthropicAssistantMessage(LLMMessage):
    role: Literal["assistant"] = "assistant"
    content: List[AnthropicToolCall]


class AnthropicToolCallMessage(LLMMessage):
    type: Literal["tool_result"] = "tool_result"
    tool_use_id: str
    content: str


class AnthropicUserMessage(LLMMessage):
    role: Literal["user"] = "user"
    content: List[AnthropicToolCallMessage]


class OpenAIToolCallMessage(LLMMessage):
    role: Literal["tool"] = "tool"
    content: str
    tool_call_id: str


class GoogleToolCallMessage(LLMMessage):
    role: Literal["tool"] = "tool"
    id: Optional[str] = None
    name: str
    response: dict
