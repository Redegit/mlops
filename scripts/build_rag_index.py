import argparse
import csv
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from haystack import Document
from haystack_integrations.components.embedders.ollama import OllamaDocumentEmbedder
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore

from scripts.prepare_data import normalize
from service.config import (
    COLLECTION,
    INDEX_DIR,
    RAG_DIR,
    OllamaSettings,
    load_ollama_settings,
)

RAW_DIR = Path("data/raw")
LISTINGS = Path("data/processed/listings.csv")
CORPUS = RAG_DIR / "corpus.jsonl"
PHOTO_COLUMN = "picture-image-7d4-7-1-3 src"
CONTACT = re.compile(
    r"https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.[a-zа-я]{2,}"
    r"|(?<!\w)(?:\+7|8)[\s()-]*\d{3}(?:[\s()-]*\d){7}(?!\d)",
    re.IGNORECASE,
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def listing_document(listing: dict[str, str], raw: dict[str, str]) -> Document | None:
    description = normalize(raw.get("s7NDB"))
    description = " ".join(CONTACT.sub(" ", description).split())
    if not description:
        return None

    url = listing["source_url"]
    parsed_url = urlsplit(url)
    photo_url = normalize(raw.get(PHOTO_COLUMN))
    parsed_photo = urlsplit(photo_url)
    station = normalize(raw.get("sgzUn"))
    minutes = re.fullmatch(r"~?\s*(\d+)\s*мин\.?", normalize(raw.get("si5bH")))
    area = float(listing["area"])
    price = int(listing["price"])
    metadata = {
        "listing_id": listing["id"],
        "address": listing["address"],
        "rooms": int(listing["rooms"]),
        "area": area,
        "floor": int(listing["floor"]),
        "total_floors": int(listing["total_floors"]),
        "price": price,
        "price_per_m2": round(price / area, 2),
        "metro": station or None,
        "metro_minutes": int(minutes[1]) if station and minutes else None,
        "photo_url": photo_url
        if parsed_photo.scheme == "https" and parsed_photo.netloc == "img.dmclk.ru"
        else None,
        "source_url": url
        if parsed_url.scheme == "https" and parsed_url.netloc == "domclick.ru"
        else None,
    }
    return Document(id=listing["id"], content=description, meta=metadata)


def build_corpus() -> None:
    listings = read_csv(LISTINGS)
    raw_by_file = {
        name: {
            normalize(row.get("sNO6x href")): row for row in read_csv(RAW_DIR / name)
        }
        for name in sorted({listing["source_file"] for listing in listings})
    }
    documents = []
    for listing in listings:
        raw = raw_by_file[listing["source_file"]].get(listing["source_url"])
        if raw is None:
            msg = f"Нет исходной строки для объявления {listing['id']}"
            raise ValueError(msg)
        document = listing_document(listing, raw)
        if document is not None:
            documents.append(document)

    RAG_DIR.mkdir(parents=True, exist_ok=True)
    with CORPUS.open("w", encoding="utf-8") as output:
        for document in documents:
            output.write(
                json.dumps(document.to_dict(flatten=False), ensure_ascii=False) + "\n"
            )
    print(f"{CORPUS}: {len(documents)} из {len(listings)} объявлений")


def build_index(settings: OllamaSettings) -> None:
    if INDEX_DIR.exists():
        msg = f"Индекс уже существует. Перенесите {INDEX_DIR} перед пересборкой."
        raise FileExistsError(msg)
    with CORPUS.open(encoding="utf-8") as source:
        documents = [Document.from_dict(json.loads(line)) for line in source]
    if not documents:
        raise ValueError("Корпус объявлений пуст")

    embedder = OllamaDocumentEmbedder(
        model=settings.embed_model, url=settings.url, timeout=90, batch_size=16
    )
    try:
        embedded = embedder.run(documents)["documents"]
    finally:
        embedder.close()
    if not isinstance(embedded, list) or not embedded:
        raise ValueError("Ollama не вернул векторы для корпуса")
    embedding = embedded[0].embedding
    if not embedding:
        raise ValueError("Ollama вернул пустой вектор")

    with TemporaryDirectory(dir=RAG_DIR) as temporary_dir:
        index_dir = Path(temporary_dir) / "index"
        index_dir.mkdir()
        db_path = str(index_dir / "qdrant")
        store = QdrantDocumentStore(
            path=db_path, index=COLLECTION, embedding_dim=len(embedding)
        )
        try:
            store.write_documents(embedded)
        finally:
            store.close()

        reopened = QdrantDocumentStore(
            path=db_path, index=COLLECTION, embedding_dim=len(embedding)
        )
        try:
            count = reopened.count_documents()
        finally:
            reopened.close()
        if count != len(documents):
            raise ValueError(
                f"Ожидалось документов: {len(documents)}, записано: {count}"
            )
        manifest = {
            "embedding_model": settings.embed_model,
            "embedding_dim": len(embedding),
            "documents": count,
        }
        (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        index_dir.rename(INDEX_DIR)
    print(
        f"{INDEX_DIR}: {count} документов, размерность {len(embedding)}, "
        f"модель {settings.embed_model}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Подготовить корпус и векторный индекс объявлений"
    )
    parser.add_argument("stage", choices=["corpus", "index"])
    args = parser.parse_args()
    if args.stage == "corpus":
        build_corpus()
    else:
        build_index(load_ollama_settings())


if __name__ == "__main__":
    main()
