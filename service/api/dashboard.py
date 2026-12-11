from typing import TypedDict

from flask import render_template, request
from flask_httpauth import HTTPTokenAuth

from .routing import ApiResponse, Route, build_blueprint

try:
    from ..monitoring import PredictionRecord, get_recent_predictions
except ImportError:
    from monitoring import PredictionRecord, get_recent_predictions


class HistoryResponse(TypedDict):
    predictions: list[PredictionRecord]


class MonitoringAPI:
    def __init__(self, auth: HTTPTokenAuth) -> None:
        routes = [
            Route("GET", "/monitoring", self.dashboard, "public"),
            Route("GET", "/api/predictions", self.prediction_history, "private"),
        ]
        self.blueprint = build_blueprint("monitoring", routes, auth)

    def dashboard(self) -> str:
        return render_template("monitoring.html")

    def prediction_history(self) -> HistoryResponse | tuple[ApiResponse, int]:
        try:
            limit = int(request.args.get("limit", "50"))
        except ValueError:
            return {"status": "error", "data": "N должно быть целым числом"}, 400
        if not 1 <= limit <= 200:
            return {"status": "error", "data": "N должно быть от 1 до 200"}, 400
        return {"predictions": get_recent_predictions(limit)}
