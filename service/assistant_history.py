from typing import TypedDict

MAX_HISTORY_CHARS = 100_000


class HistoryTurn(TypedDict):
    user: str
    assistant: str


def parse_history(value: object) -> list[HistoryTurn]:
    if not isinstance(value, list):
        raise ValueError("history должен быть списком реплик")

    history: list[HistoryTurn] = []
    total_chars = 0
    for turn in value:
        if not isinstance(turn, dict):
            raise ValueError("Каждая реплика истории должна содержать user и assistant")
        user = turn.get("user")
        assistant = turn.get("assistant")
        if (
            not isinstance(user, str)
            or not user.strip()
            or not isinstance(assistant, str)
        ):
            raise ValueError("В истории user и assistant должны быть текстом")
        total_chars += len(user) + len(assistant)
        if total_chars > MAX_HISTORY_CHARS:
            raise ValueError("История чата слишком длинная")
        history.append({"user": user, "assistant": assistant})
    return history
