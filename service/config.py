from dataclasses import dataclass
from os import environ
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAG_DIR = PROJECT_ROOT / "data/rag"
INDEX_DIR = RAG_DIR / "index"
COLLECTION = "listings"


@dataclass(frozen=True)
class OllamaSettings:
    url: str
    embed_model: str
    llm_model: str | None = None


@dataclass(frozen=True)
class AppSettings:
    token: str | None
    origin: str
    model_name: str
    ollama: OllamaSettings | None


def read_ollama_settings() -> OllamaSettings | None:
    url = environ.get("OLLAMA_URL")
    embed_model = environ.get("OLLAMA_EMBED_MODEL")
    if not url or not embed_model:
        return None
    return OllamaSettings(
        url=url, embed_model=embed_model, llm_model=environ.get("OLLAMA_LLM_MODEL")
    )


def load_ollama_settings() -> OllamaSettings:
    load_dotenv(PROJECT_ROOT / ".env")
    settings = read_ollama_settings()
    if settings is None:
        raise ValueError("Укажите OLLAMA_URL и OLLAMA_EMBED_MODEL в .env")
    return settings


def load_app_settings() -> AppSettings:
    load_dotenv(PROJECT_ROOT / ".env")
    return AppSettings(
        token=environ.get("APP_TOKEN"),
        origin=environ.get("ORIGIN", "http://localhost:5000"),
        model_name=environ.get("MODEL_NAME") or "baseline_const",
        ollama=read_ollama_settings(),
    )
