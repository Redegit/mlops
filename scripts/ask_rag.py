import argparse
import json
import sys

from httpx import HTTPError
from ollama import ResponseError

from service.assistant_history import HistoryTurn, parse_history
from service.config import OllamaSettings, load_ollama_settings
from service.rag import (
    build_chat_messages,
    generate_replies,
    retrieve_listings,
    retrieved_documents,
    stream_answer,
    validate_question,
)

CHAT_ERRORS = (HTTPError, OSError, ResponseError, RuntimeError, ValueError)


def print_trace(label: str, data: object) -> None:
    print(f"\n{label}", flush=True)
    print(json.dumps(data, ensure_ascii=False, indent=2), flush=True)


def run_chat_turn(
    question: str, settings: OllamaSettings, history: list[HistoryTurn], *, think: bool
) -> None:
    answer: list[str] = []
    reasoning: list[str] = []
    for event in stream_answer(
        question,
        settings,
        think=think,
        history=parse_history(history),
        trace=print_trace,
    ):
        if event["type"] == "action_content":
            print_trace("RAG: найденные документы", event["content"])
        elif event["type"] == "action_delta":
            reasoning.append(event["text"])
        elif event["type"] == "answer":
            answer.append(event["text"])
        elif event["type"] == "done":
            if reasoning:
                print("\nРазмышление\n" + "".join(reasoning))
            final_answer = "".join(answer)
            print("\nОтвет\n" + final_answer)
            if event["truncated"]:
                print("\nГенерация остановилась на лимите токенов.")
            history.append({"user": event["user_context"], "assistant": final_answer})


def run_chat(settings: OllamaSettings, *, think: bool) -> None:
    history: list[HistoryTurn] = []
    print("Задавайте вопросы. Ctrl+D – выход.")
    try:
        while True:
            question = input("\nВы > ").strip()
            if question:
                try:
                    run_chat_turn(question, settings, history, think=think)
                except CHAT_ERRORS as error:
                    print(f"Ошибка: {error}", file=sys.stderr)
    except (EOFError, KeyboardInterrupt):
        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Отладочный вывод поиска и генерации RAG"
    )
    parser.add_argument("question", nargs="?", help="Что вы ищете в квартире")
    parser.add_argument(
        "--chat", action="store_true", help="Диалог с трассировкой маршрута"
    )
    parser.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Запросить reasoning у модели Ollama (по умолчанию выключено)",
    )
    args = parser.parse_args()
    if args.chat and args.question is not None:
        parser.error("В режиме --chat вводите вопросы после запуска")
    if not args.chat and args.question is None:
        parser.error("Укажите вопрос или --chat")
    try:
        settings = load_ollama_settings()
        if args.chat:
            run_chat(settings, think=args.think)
            return

        question = validate_question(args.question)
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
    except CHAT_ERRORS as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
