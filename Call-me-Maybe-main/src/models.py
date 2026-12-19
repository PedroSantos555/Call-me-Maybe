from typing import Dict, Literal, Optional, Union
from pydantic import BaseModel, Field

Value = Union[bool, int, float, str]


class TypeSpec(BaseModel):
    """Valid data types for parameters and values"""

    type: Literal["number", "integer", "string", "boolean"]


class FunctionDefinition(BaseModel):
    """Definition of one of the possible functions"""
    name: str = Field(min_length=1)
    description: str = ""
    parameters: Dict[str, TypeSpec] = {}
    returns: Optional[TypeSpec] = None


class PromptItem(BaseModel):
    """Simple class used to help validate the input prompt"""
    prompt: str


class FunctionCall(BaseModel):
    """Structured info of the function the program ends up calling
    Helps build the output"""

    prompt: str
    name: str
    parameters: Dict[str, Value]
