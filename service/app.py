from logging.config import dictConfig

from flask import Flask
from flask_cors import CORS

from .api.chat import ChatAPI
from .api.dashboard import MonitoringAPI
from .api.pages import PagesAPI
from .api.predictions import PredictionsAPI
from .api.routing import create_token_auth
from .config import AppSettings, load_app_settings
from .monitoring import setup_monitoring
from .predict import load_predictor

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


def create_app(settings: AppSettings | None = None) -> Flask:
    settings = settings or load_app_settings()
    app = Flask(__name__)
    CORS(app, resources={r"/api/*": {"origins": settings.origin}})

    auth = create_token_auth(settings.token)
    app.register_blueprint(PagesAPI(auth).blueprint)
    app.register_blueprint(ChatAPI(auth, settings.ollama).blueprint)
    app.register_blueprint(PredictionsAPI(auth).blueprint)
    app.register_blueprint(MonitoringAPI(auth).blueprint)

    setup_monitoring()
    predictor = load_predictor(settings.model_name)
    app.config["predict"] = predictor
    app.logger.info("Use model: %s; URI: %s", settings.model_name, predictor.model_uri)
    return app
