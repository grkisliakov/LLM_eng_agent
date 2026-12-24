"""Локальный LLM-агент: Ollama + инструменты + память в PostgreSQL + Langfuse."""
import logging
import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_ollama import ChatOllama

from tools import calculator, get_current_datetime, rag_search

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("agent.log", encoding="utf-8"),
    ],
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("agent")

SYSTEM_PROMPT = (
    "Ты локальный ассистент, который отвечает по-русски и кратко. "
    "Выбирай инструмент под задачу: "
    "вопросы по документам и определениям — rag_search; "
    "арифметические вычисления — calculator; "
    "текущие дата, время и день недели — get_current_datetime. "
    "Опирайся на результат инструмента и не придумывай факты. "
    "Учитывай предыдущие сообщения диалога."
)

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql:///agent_memory")
THREAD_ID = os.getenv("THREAD_ID", "session-1")

DEMO_QUESTIONS = [
    "Сколько будет 123*17+45?",
    "Что такое RAG и зачем нужен векторный поиск?",
    "Какой сегодня день недели и время?",
    "Иными словами, зачем тогда нужен векторный поиск?",
]


def extract_text(message) -> str:
    """Достать текст ответа из content (строка или список блоков)."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("text"):
                parts.append(block["text"])
        return "\n".join(parts)
    return str(content)


def make_callbacks():
    """CallbackHandler Langfuse, если заданы ключи; иначе трейсинг отключён."""
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    if not (public_key and secret_key):
        logger.info("Трейсинг Langfuse отключён")
        return []
    try:
        from langfuse.langchain import CallbackHandler

        return [CallbackHandler()]
    except Exception as exc:
        logger.warning("Трейсинг Langfuse отключён: %s", exc)
        return []


def flush_langfuse() -> None:
    try:
        from langfuse import get_client

        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
            get_client().flush()
    except Exception as exc:
        logger.warning("Не удалось выполнить flush Langfuse: %s", exc)


def main() -> None:
    from langgraph.checkpoint.postgres import PostgresSaver

    model = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "qwen3.5:4b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0,
    )
    callbacks = make_callbacks()
    config = {"configurable": {"thread_id": THREAD_ID}, "callbacks": callbacks}

    with PostgresSaver.from_conn_string(DATABASE_URL) as saver:
        saver.setup()
        agent = create_agent(
            model,
            tools=[calculator, get_current_datetime, rag_search],
            system_prompt=SYSTEM_PROMPT,
            checkpointer=saver,
        )

        def ask(question: str) -> str:
            logger.info("USER_QUERY thread=%s question=%s", THREAD_ID, question)
            result = agent.invoke(
                {"messages": [{"role": "user", "content": question}]},
                config=config,
            )
            answer = extract_text(result["messages"][-1])
            logger.info("AGENT_ANSWER thread=%s answer=%s", THREAD_ID, answer[:300])
            return answer

        if "--demo" in sys.argv:
            for question in DEMO_QUESTIONS:
                answer = ask(question)
                print(f"\nВопрос: {question}\nОтвет: {answer}")
        else:
            print("Локальный агент запущен. Введите 'quit' или 'exit' для выхода.")
            while True:
                try:
                    question = input("\nВы: ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not question:
                    continue
                if question.lower() in ("quit", "exit"):
                    break
                print(f"Агент: {ask(question)}")

    flush_langfuse()


if __name__ == "__main__":
    main()
