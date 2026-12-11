import argparse

from httpx import HTTPError
from ollama import ResponseError

from service.rag import answer_question
from service.rag_config import load_ollama_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Поиск квартир по описанию")
    parser.add_argument("question", help="Что вы ищете в квартире")
    args = parser.parse_args()
    try:
        result = answer_question(args.question, load_ollama_settings())
    except (HTTPError, OSError, ResponseError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Ошибка: {error}\n")

    print(result["answer"])
    if result["listings"]:
        print("\nИсточники")
    for number, listing in enumerate(result["listings"], start=1):
        source = listing["source_url"] or f"ID {listing['listing_id']}"
        print(f"{number}. {listing['address']} – {source}")


if __name__ == "__main__":
    main()
