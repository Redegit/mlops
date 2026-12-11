import argparse
from dataclasses import replace

from service.app import create_app
from service.config import load_app_settings


def main() -> None:
    settings = load_app_settings()
    parser = argparse.ArgumentParser(description="Запустить сервис оценки квартиры")
    parser.add_argument(
        "-m",
        "--model",
        help="baseline, lin_reg, champion, путь к .pkl или MLflow URI models:/...",
        default=settings.model_name,
    )
    parser.add_argument("-p", "--port", type=int, default=5000, help="Порт сервера")
    args = parser.parse_args()

    app = create_app(replace(settings, model_name=args.model))
    app.run(debug=True, port=args.port, host="0.0.0.0")


if __name__ == "__main__":
    main()
