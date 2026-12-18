from collections.abc import Callable
from typing import Literal, TypedDict

AssistantTrace = Callable[[str, object], None]


class ActionEvent(TypedDict):
    type: Literal["action"]
    action_id: str
    label: str
    status: Literal["running", "done"]


class ActionContentEvent(TypedDict):
    type: Literal["action_content"]
    action_id: str
    content: object


class ActionDeltaEvent(TypedDict):
    type: Literal["action_delta"]
    action_id: str
    text: str


class AnswerEvent(TypedDict):
    type: Literal["answer"]
    text: str


AssistantEvent = ActionEvent | ActionContentEvent | ActionDeltaEvent | AnswerEvent
