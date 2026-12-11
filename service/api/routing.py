from collections.abc import Callable
from dataclasses import dataclass
from hmac import compare_digest
from typing import Literal, TypedDict

from flask import Blueprint
from flask.typing import ResponseReturnValue
from flask_httpauth import HTTPTokenAuth


class ApiResponse(TypedDict):
    status: str
    data: str | int


@dataclass(frozen=True)
class Route:
    method: str
    path: str
    endpoint: Callable[[], ResponseReturnValue]
    access: Literal["public", "private"]


def build_blueprint(name: str, routes: list[Route], auth: HTTPTokenAuth) -> Blueprint:
    blueprint = Blueprint(name, __name__)
    for route in routes:
        view = route.endpoint
        if route.access == "private":
            view = auth.login_required(view)
        blueprint.add_url_rule(route.path, view_func=view, methods=[route.method])
    return blueprint


def create_token_auth(expected_token: str | None) -> HTTPTokenAuth:
    auth = HTTPTokenAuth(scheme="Bearer")

    @auth.verify_token
    def verify_token(token: str) -> str | None:
        if expected_token and compare_digest(token.encode(), expected_token.encode()):
            return "user1"
        return None

    @auth.error_handler
    def authorization_error(status: int) -> tuple[ApiResponse, int]:
        return {"status": "error", "data": "Требуется действующий токен"}, status

    return auth
