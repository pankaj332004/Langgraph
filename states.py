#so now we are creating a  graph
# ans the first thing you create is a state

import os

#1) typed DICt

from typing import TypedDict
class State(TypedDict):
    topic : str
    summary : str=""
    score : int

#2) using pydantic approach
# It is good at data Validation and type checking at runtime
from pydantic import BaseModel , field_validator

class State(BaseModel):
    topic : str
    summary : str=""
    score : int

    @field_validator
    def score_positive(cls,v):
        if v<0:
            raise ValueError("score must be positive")

#3)python data class
# standard python data class but it used very rarely
from dataclasses import dataclass, field

@dataclass
class State:
    topic : str
    summary : str = ""
    messages : list = field (default_factory=list)

from langgraph.graph import MessagesState

class State(MessagesState):
    # messages field is already include with add messages reducer
    # just add your extra fields
    user_name : str
    language : str

