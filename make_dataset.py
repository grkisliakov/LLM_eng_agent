"""Создание датасета для проверки RAG в Langfuse."""
import os
import sys

from dotenv import load_dotenv

load_dotenv()

DATASET_NAME = "local-agent-rag-testset"
DATASET_DESCRIPTION = "Вопросы и ожидаемые ответы для проверки RAG-поиска локального агента"

ITEMS = [
    {
        "input": {"question": "Что такое RAG?"},
        "expected_output": "RAG — генерация с дополненной выборкой: модель получает релевантные фрагменты из внешней базы знаний",
    },
    {
        "input": {"question": "Зачем нужно разбиение документов на чанки (chunking)?"},
        "expected_output": "Короткие смысловые фрагменты 200–1000 символов с перекрытием (RecursiveCharacterTextSplitter), чтобы поиск был точнее",
    },
    {
        "input": {"question": "Как работают эмбеддинги и векторный поиск?"},
        "expected_output": "Эмбеддинг (nomic-embed-text) — числовой вектор смысла; similarity search находит в Chroma чанки с близкими векторами",
    },
    {
        "input": {"question": "Какую роль играют инструменты у агента LangChain?"},
        "expected_output": "@tool-функции с описанием и типизированными аргументами; модель сама выбирает инструмент по смыслу задачи",
    },
    {
        "input": {"question": "Зачем агенту системный промпт?"},
        "expected_output": "Системный промпт (system_prompt) задаёт роль, язык ответа и правило выбора инструмента",
    },
]


def print_items_locally() -> None:
    print("Локальный список вопросов датасета:")
    for i, item in enumerate(ITEMS, 1):
        print(f"{i}. {item['input']['question']} -> {item['expected_output']}")


def main() -> None:
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        print("Ключи Langfuse не заданы — датасет не создаётся.")
        print_items_locally()
        return

    try:
        from langfuse import get_client

        client = get_client()
        try:
            client.create_dataset(
                name=DATASET_NAME,
                description=DATASET_DESCRIPTION,
                metadata={"source": "docs/rag_intro.txt, docs/langchain_agents.txt"},
            )
        except Exception as exc:
            print(f"Датасет уже существует или не создан: {exc}")

        added = 0
        for item in ITEMS:
            client.create_dataset_item(
                dataset_name=DATASET_NAME,
                input=item["input"],
                expected_output=item["expected_output"],
            )
            added += 1

        client.flush()
        print(f"Добавлено items в датасет '{DATASET_NAME}': {added}")
    except Exception as exc:
        print(f"Не удалось создать датасет в Langfuse: {exc}")
        print_items_locally()
        return

    print(f"Посмотреть датасет: {os.getenv('LANGFUSE_BASE_URL', 'https://cloud.langfuse.com')}")


if __name__ == "__main__":
    main()
    sys.exit(0)
