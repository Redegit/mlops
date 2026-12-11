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


def load_ollama_settings() -> OllamaSettings:
    load_dotenv(PROJECT_ROOT / ".env")
    url = environ.get("OLLAMA_URL")
    embed_model = environ.get("OLLAMA_EMBED_MODEL")
    if not url or not embed_model:
        raise ValueError("Укажите OLLAMA_URL и OLLAMA_EMBED_MODEL в .env")
    return OllamaSettings(
        url=url, embed_model=embed_model, llm_model=environ.get("OLLAMA_LLM_MODEL")
    )
