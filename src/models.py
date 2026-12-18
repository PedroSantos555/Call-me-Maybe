from typing import Dict, Literal, Optional, Union
from pydantic import BaseModel, Field

Value = Union[bool, int, float, str]


class TypeSpec(BaseModel):

    type: Literal["number", "integer", "string", "boolean"]


class FunctionDefinition(BaseModel):

    name: str = Field(min_length=1)
    description: str = ""
    parameters: Dict[str, TypeSpec] = {}
    returns: Optional[TypeSpec] = None


class PromptItem(BaseModel):

    prompt: str


class FunctionCall(BaseModel):

    prompt: str
    name: str
    parameters: Dict[str, Value]
