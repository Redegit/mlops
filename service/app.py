import argparse
from logging.config import dictConfig

from flask import Flask
from flask_cors import CORS

try:
    from .api.chat import ChatAPI
    from .api.dashboard import MonitoringAPI
    from .api.pages import PagesAPI
    from .api.predictions import PredictionsAPI
    from .api.routing import create_token_auth
    from .config import load_app_settings
    from .monitoring import setup_monitoring
    from .predict import load_predictor
except ImportError:
    from api.chat import ChatAPI
    from api.dashboard import MonitoringAPI
    from api.pages import PagesAPI
    from api.predictions import PredictionsAPI
    from api.routing import create_token_auth
    from config import load_app_settings
    from monitoring import setup_monitoring
    from predict import load_predictor


dictConfig(
    {
        "version": 1,
        "formatters": {
            "default": {
                "format": "[%(asctime)s] %(levelname)s in %(module)s: %(message)s",
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "formatter": "default",
                "stream": "ext://sys.stdout",
            },
            "file": {
                "class": "logging.FileHandler",
                "filename": "service/flask.log",
                "formatter": "default",
            },
        },
        "root": {"level": "DEBUG", "handlers": ["console", "file"]},
    }
)

app = Flask(__name__)
settings = load_app_settings()
CORS(app, resources={r"/api/*": {"origins": settings.origin}})

auth = create_token_auth(settings.token)
app.register_blueprint(PagesAPI(auth).blueprint)
app.register_blueprint(ChatAPI(auth, settings.ollama).blueprint)
app.register_blueprint(PredictionsAPI(auth).blueprint)
app.register_blueprint(MonitoringAPI(auth).blueprint)

setup_monitoring()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        help="baseline, lin_reg, champion, путь к .pkl или MLflow URI models:/...",
        default=settings.model_name,
    )
    parser.add_argument(
        "-p",
        "--port",
        help="Порт для запуска сервера",
        default=5000,
    )
    args = parser.parse_args()

    predictor = load_predictor(args.model)
    app.config["predict"] = predictor
    app.logger.info("Use model: %s; URI: %s", args.model, predictor.model_uri)
    app.run(debug=True, port=int(args.port), host="0.0.0.0")


if __name__ == "__main__":
    main()
else:
    app.config["predict"] = load_predictor(settings.model_name)
