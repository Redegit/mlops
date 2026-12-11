from typing import cast

from flask import current_app, request
from flask_httpauth import HTTPTokenAuth

from .routing import ApiResponse, Route, build_blueprint

try:
    from ..features import ListingInput
    from ..monitoring import predict_price
    from ..predict import LoadedPredictor
except ImportError:
    from features import ListingInput
    from monitoring import predict_price
    from predict import LoadedPredictor


class PredictionsAPI:
    def __init__(self, auth: HTTPTokenAuth) -> None:
        routes = [Route("POST", "/api/numbers", self.process_numbers, "private")]
        self.blueprint = build_blueprint("predictions", routes, auth)

    def process_numbers(self) -> ApiResponse | tuple[ApiResponse, int]:
        data = request.get_json()

        try:
            listing: ListingInput = {
                "area": float(data["area"]),
                "rooms": int(data["rooms"]),
                "total_floors": int(data["total_floors"]),
                "floor": int(data["floor"]),
            }
        except ValueError:
            return {"status": "error", "data": "Ошибка парсинга данных"}

        predictor = cast(LoadedPredictor, current_app.config["predict"])
        try:
            price = predict_price(listing, predictor)
        except NotImplementedError as exc:
            current_app.logger.error(f"Model error: {exc}")
            return {"status": "error", "data": str(exc)}, 501

        return {"status": "success", "data": price}
