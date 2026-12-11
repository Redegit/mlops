from flask import render_template
from flask_httpauth import HTTPTokenAuth

from .routing import Route, build_blueprint


class PagesAPI:
    def __init__(self, auth: HTTPTokenAuth) -> None:
        routes = [
            Route("GET", "/", self.index, "public"),
            Route("GET", "/login", self.login, "public"),
            Route("GET", "/api/session", self.check_session, "private"),
        ]
        self.blueprint = build_blueprint("pages", routes, auth)

    def index(self) -> str:
        return render_template("index.html")

    def login(self) -> str:
        return render_template("login.html")

    def check_session(self) -> tuple[str, int]:
        return "", 204
