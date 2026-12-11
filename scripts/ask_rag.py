import argparse
import json

from httpx import HTTPError
from ollama import ResponseError

from service.config import load_ollama_settings
from service.rag import (
    build_chat_messages,
    generate_replies,
    retrieve_listings,
    retrieved_documents,
    validate_question,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Отладочный вывод поиска и генерации RAG"
    )
    parser.add_argument("question", help="Что вы ищете в квартире")
    parser.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Запросить reasoning у модели Ollama (по умолчанию выключено)",
    )
    args = parser.parse_args()
    try:
        question = validate_question(args.question)
        settings = load_ollama_settings()
        documents = retrieve_listings(question, settings)
        print("RAG: найденные документы", flush=True)
        print(
            json.dumps(retrieved_documents(documents), ensure_ascii=False, indent=2),
            flush=True,
        )
        if not documents:
            return
        if not settings.llm_model:
            raise ValueError("Укажите OLLAMA_LLM_MODEL в .env")

        messages = build_chat_messages(question, documents, think=args.think)
        print(f"\nLLM: вход ({settings.llm_model}, think={args.think})", flush=True)
        for message in messages:
            print(f"[{message.role.value}]\n{message.text}\n", flush=True)

        replies = generate_replies(
            messages, settings.url, settings.llm_model, think=args.think
        )
        for reply in replies:
            if reply.reasoning:
                print("LLM: reasoning")
                print(reply.reasoning.reasoning_text)
                print()
        print("LLM: ответ генератора")
        print(
            json.dumps(
                [reply.to_dict() for reply in replies], ensure_ascii=False, indent=2
            )
        )
    except (HTTPError, OSError, ResponseError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
