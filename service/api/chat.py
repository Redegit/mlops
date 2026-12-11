from flask import current_app, request
from flask_httpauth import HTTPTokenAuth
from httpx import HTTPError
from ollama import ResponseError

from .routing import ApiResponse, Route, build_blueprint

try:
    from ..config import OllamaSettings
    from ..rag import MAX_QUESTION_LENGTH, ChatResult, answer_question
except ImportError:
    from config import OllamaSettings
    from rag import MAX_QUESTION_LENGTH, ChatResult, answer_question


class ChatAPI:
    def __init__(self, auth: HTTPTokenAuth, ollama: OllamaSettings | None) -> None:
        self.ollama = ollama
        routes = [Route("POST", "/api/chat", self.chat, "private")]
        self.blueprint = build_blueprint("chat", routes, auth)

    def chat(self) -> ChatResult | tuple[ApiResponse, int]:
        data = request.get_json(silent=True)
        question = data.get("question") if isinstance(data, dict) else None
        if not isinstance(question, str) or not question.strip():
            return {"status": "error", "data": "Введите вопрос об объявлениях"}, 400
        if len(question.strip()) > MAX_QUESTION_LENGTH:
            message = f"Вопрос должен быть не длиннее {MAX_QUESTION_LENGTH} символов"
            return {"status": "error", "data": message}, 400

        try:
            if self.ollama is None:
                raise RuntimeError("Ollama settings are missing")
            return answer_question(question, self.ollama)
        except (HTTPError, OSError, ResponseError, RuntimeError, ValueError) as error:
            current_app.logger.warning(
                "Listing search unavailable: %s", type(error).__name__
            )
            return {
                "status": "error",
                "data": "Поиск объявлений сейчас недоступен",
            }, 503
