from flask import Response, current_app, request
from flask_httpauth import HTTPTokenAuth
from httpx import HTTPError
from ollama import ResponseError

from ..assistant_history import parse_history
from ..config import OllamaSettings
from ..rag import MAX_QUESTION_LENGTH, ChatResult, answer_question, stream_answer
from .assistant_stream import assistant_stream_response, wants_assistant_stream
from .routing import ApiResponse, Route, build_blueprint

STREAM_ERRORS = (HTTPError, OSError, ResponseError, RuntimeError, ValueError)
CHAT_UNAVAILABLE = "Поиск объявлений сейчас недоступен"


class ChatAPI:
    def __init__(self, auth: HTTPTokenAuth, ollama: OllamaSettings | None) -> None:
        self.ollama = ollama
        routes = [Route("POST", "/api/chat", self.chat, "private")]
        self.blueprint = build_blueprint("chat", routes, auth)

    def chat(self) -> Response | ChatResult | tuple[ApiResponse, int]:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            data = {}
        question = data.get("question")
        if not isinstance(question, str) or not question.strip():
            return {"status": "error", "data": "Введите вопрос об объявлениях"}, 400
        if len(question.strip()) > MAX_QUESTION_LENGTH:
            message = f"Вопрос должен быть не длиннее {MAX_QUESTION_LENGTH} символов"
            return {"status": "error", "data": message}, 400
        think = data.get("think", False)
        if not isinstance(think, bool):
            return {"status": "error", "data": "think должен быть true или false"}, 400
        try:
            history = parse_history(data.get("history", []))
        except ValueError as error:
            return {"status": "error", "data": str(error)}, 400

        try:
            if self.ollama is None:
                raise RuntimeError("Ollama settings are missing")
            if wants_assistant_stream():
                return assistant_stream_response(
                    stream_answer(question, self.ollama, think=think, history=history),
                    errors=STREAM_ERRORS,
                    error_message=CHAT_UNAVAILABLE,
                )
            return answer_question(question, self.ollama, think=think, history=history)
        except STREAM_ERRORS as error:
            current_app.logger.warning(
                "Listing search unavailable: %s", type(error).__name__
            )
            return {
                "status": "error",
                "data": CHAT_UNAVAILABLE,
            }, 503
