# local-agent

Краткий учебный проект локального LLM-агента: модель Ollama с тремя инструментами, RAG по локальным документам, память диалога в PostgreSQL, логирование вызовов инструментов, трейсинг Langfuse и датасет для проверки RAG.

## Архитектура

- **Модель:** `ChatOllama` с локальной моделью `qwen3.5:4b` (`temperature=0`), модель и адрес задаются через env.
- **Инструменты (3):** `calculator`, `get_current_datetime`, `rag_search`.
- **RAG:** тексты из `docs/` → `RecursiveCharacterTextSplitter` (chunk 300, overlap 50) → `OllamaEmbeddings(model="nomic-embed-text")` → `Chroma` (`chroma_db/`).
- **Память диалога:** `PostgresSaver` (LangGraph checkpointer) хранит историю сообщений в PostgreSQL по `thread_id`.
- **Логирование:** консоль + `agent.log`, строки `TOOL_CALL tool=... input=... -> ...` для каждого вызова инструмента.
- **Langfuse:** трейсинг шагов агента через `CallbackHandler` (если заданы ключи) и датасет `local-agent-rag-testset` для тестирования RAG.

## Структура файлов

```
local-agent/
├── .env.example          # пример переменных окружения
├── .gitignore
├── requirements.txt
├── docs/
│   ├── rag_intro.txt     # учебный текст про RAG
│   ├── langchain_agents.txt  # учебный текст про агентов и инструменты LangChain
│   └── langfuse_tracing.png  # скриншот трейса в Langfuse
├── rag.py                # загрузка docs, чанкинг, Chroma, search(query, k=3)
├── tools.py              # calculator, get_current_datetime, rag_search
├── agent.py              # агент: модель, память, логирование, Langfuse, CLI и --demo
├── make_dataset.py       # создание датасета в Langfuse
└── README.md
```

## Запуск

```bash
cd local-agent

# 1. Виртуальное окружение и зависимости (нужен Python 3.10+, например python3.11)
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. База данных (если ещё нет)
createdb agent_memory

# 3. Переменные окружения
cp .env.example .env
# заполнить .env: при необходимости LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY,
# при необходимости поправить DATABASE_URL и OLLAMA_MODEL

# 4. Ollama должна быть запущена, модели загружены
ollama pull qwen3.5:4b
ollama pull nomic-embed-text

# 5. Интерактивный режим
.venv/bin/python agent.py

# 6. Демо (4 запроса подряд, без интерактива)
.venv/bin/python agent.py --demo

# 7. Датасет для проверки RAG в Langfuse
.venv/bin/python make_dataset.py
```

При первом запуске (`agent.py` или `make_dataset.py`) `rag.py` сам строит индекс в `chroma_db/`, если коллекция пуста.

## Инструменты

| Инструмент | Аргументы | Что делает |
|---|---|---|
| `calculator` | `expression: str` | Безопасно вычисляет арифметику (`+ - * / // % **`, скобки, унарный минус) через `ast`, без `eval()` |
| `get_current_datetime` | — | Возвращает текущие дату, время и день недели |
| `rag_search` | `query: str` | Ищет 3 релевантных фрагмента в `docs/` через Chroma и возвращает их с именами файлов |

## Примеры запросов

- Калькулятор: `Сколько будет 123*17+45?`
- RAG: `Что такое RAG и зачем нужен векторный поиск?`
- Дата/время: `Какой сегодня день недели и время?`
- Память диалога (в том же `thread_id` после вопроса про RAG): `Иными словами, зачем тогда нужен векторный поиск?`

## Логи и трейсы

- `agent.log` — ход работы агента и строки `TOOL_CALL tool=<имя> input=<...> -> <результат>`. Быстрый просмотр:
  ```bash
  grep TOOL_CALL agent.log | tail -20
  ```
- Langfuse — трейсы запросов и вызовов инструментов в интерфейсе `LANGFUSE_BASE_URL` (раздел Tracing), датасет `local-agent-rag-testset` (раздел Datasets).
  Если ключи `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` не заданы, трейсинг отключается (в лог пишется «Трейсинг Langfuse отключён»), а `make_dataset.py` печатает вопросы датасета локально.

  ![Трейс запуска агента в Langfuse](docs/langfuse_tracing.png)

  На скриншоте — раздел Tracing в Langfuse после демо-запуска (`agent.py --demo`): слева список трейсов, справа открыт трейс запроса «Что такое RAG и зачем нужен векторный поиск?». В дереве трейса видно ход работы агента: вызов локальной модели `ChatOllama`, затем инструмент `rag_search` с аргументом-запросом и найденным фрагментом из `rag_intro.txt`, после чего модель формирует финальный ответ. Так по трейсу видно, какой инструмент выбрал агент и что он вернул.

## Проверенная строка подключения

```env
DATABASE_URL=postgresql:///agent_memory
```

Подходит для локального PostgreSQL с текущим пользователем ОС (сокет по умолчанию). Если требуется явный сокет:

```env
DATABASE_URL=postgresql://<user>@/agent_memory?host=/tmp
```
