# Агент с инструментами над данными RetailRocket

Курсовая работа по теме 2: **агент с инструментами над структурированными данными**. Пользователь задаёт вопрос на естественном языке о журнале событий интернет-магазина, локальная языковая модель Qwen3-4B предлагает SQL-запрос, вызывает инструмент `run_sql`, код проверяет запрос защитным контуром, выполняет его в Greenplum под read-only ролью и возвращает модели компактный результат. Формат финального ответа свободный, если вопрос не требует иного: на вопрос «сколько» модель возвращает одно целое число, на вопрос «да/нет» — `yes` или `no`, на вопросы о недоступных данных — `unknown`, на запросы изменить БД — `no`; списки, рейтинги и диапазоны дат возвращаются обычным текстом.

Сервис запускается одной командой `docker-compose up -d --build` на машине без GPU, работает полностью локально (без облачных API), хранит логи запросов и шагов агента в Greenplum, пишет эксперименты в MLflow и отдаёт метрики через HTTP API и вкладку Monitoring в веб-интерфейсе.

---

## 1. Задача и данные

### 1.1. Постановка задачи

Нужно отвечать на вопросы разных типов:

- численные («How many purchase events occurred in July 2015?») — финальный ответ должен быть одним целым числом;
- да/нет («Were there more purchase events in August 2015 than in July 2015?») — финальный ответ `yes` или `no`;
- списки, рейтинги и диапазоны («List the top 10 items by purchases», «What time period is represented in the data?») — финальный ответ свободным текстом по результатам SQL;
- вопросы о данных, которых нет в `events.csv` (выручка, цены, категории, устройства, прогнозы, бизнес-рекомендации), — `unknown`;
- вопросы о запрещённых изменениях БД — `no`.

Формат ответа задаётся вопросом: код не навязывает один токен для всех случаев, но для вопросов «сколько» и «да/нет» промпт требует строгий формат, чтобы ответ было удобно сравнивать автоматически. Модель делает только узкую работу: по системному промпту и схеме таблицы формирует вызов инструмента `run_sql` с SQL-запросом, а затем по полученным строкам — ответ. Всё остальное делает код: проверка SQL, выполнение, ограничения результата, логирование, метрики, оценка экспериментов и полный трейс работы LLM.

### 1.2. Источник данных

Используется только один файл датасета [`retailrocket/ecommerce-dataset`](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset): **`events.csv`**. Файлы `item_properties*.csv` и `category_tree.csv` не используются.

- Размер файла: 94 237 913 байт.
- SHA-256: `3745aa83238b1e6d44d8fda209807899f420084398f94ddf745f3cbcfecbf9e7`.
- Строк (событий): 2 756 101.
- Период: `2015-05-03 03:00:04.384 UTC` — `2015-09-18 02:59:47.788 UTC` (в CSV timestamp в миллисекундах Unix epoch; при загрузке переводится в `timestamptz` в UTC).
- Сентябрь 2015 неполный: данные обрываются 18 сентября, поэтому сравнения месяцев с участием сентября требуют оговорки.

Схема таблицы `analytics.events` в Greenplum:

| Колонка | Тип | Смысл |
|---|---|---|
| `occurred_at` | `timestamptz NOT NULL` | время события в UTC |
| `visitor_id` | `bigint NOT NULL` | анонимный идентификатор посетителя |
| `event_type` | `text NOT NULL` | `view`, `addtocart` или `transaction` |
| `item_id` | `bigint NOT NULL` | идентификатор товара |
| `transaction_id` | `bigint NULL` | идентификатор транзакции; заполнен только у `transaction` и общий для нескольких покупок в одной транзакции |

Таблица распределена по `visitor_id` (`DISTRIBUTED BY (visitor_id)`). В исходном CSV `transactionid` хранится как текст из-за пустых значений; загрузчик проверяет инвариант «непустой `transaction_id` только у `transaction`-событий» и преобразует пустые строки в `NULL`.

Ключевые факты, использованные при составлении тестового набора (подробный EDA — в [`notebooks/01_dataset_analysis.ipynb`](notebooks/01_dataset_analysis.ipynb)):

| Показатель | Значение |
|---|---:|
| Всего событий | 2 756 101 |
| `view` | 2 664 312 |
| `addtocart` | 69 332 |
| `transaction` (purchase events) | 22 457 |
| Уникальных посетителей | 1 407 580 |
| Уникальных товаров | 235 061 |
| Уникальных `transaction_id` | 17 672 |
| Посетителей с покупкой | 11 719 |
| Посетителей с `addtocart` | 37 722 |
| Из них совершили покупку | 10 576 (27,99 %) |
| Посетителей с ≥ 10 покупками | 158 |
| Товаров, просмотренных ≥ 100 раз | 3 984 |
| Самый посещаемый день | 2015-07-26 (32 703 события) |
| Самый просматриваемый товар | 187946 |
| Самый покупаемый товар | 461686 |
| Максимум событий одного посетителя | 7 757 |
| Максимум строк в одной транзакции | 31 |

Помесячно (все события / `transaction`): май 590 652 / 4 611, июнь 610 393 / 5 043, июль 697 984 / 5 802, август 553 362 / 4 632, сентябрь 303 710 / 2 369.

### 1.3. Контроль качества данных при загрузке

`services/loader/load.py` — одноразовый init-контейнер:

1. Ждёт готовности Greenplum.
2. Если `data/raw/events.csv` отсутствует, скачивает **только** `events.csv` через `kagglehub` (или требует локальный файл при `DATA_SOURCE=local`).
3. Проверяет заголовок `timestamp,visitorid,event,itemid,transactionid` и SHA-256 файла.
4. Создаёт БД `events`, роли `agent_ro` / `agent_writer`, схемы `analytics` и `service`, таблицы и права.
5. Загружает CSV во временную staging-таблицу через `COPY ... FROM STDIN`, проверяет типы событий и согласованность `transaction_id`.
6. Атомарно заменяет `analytics.events` (`TRUNCATE` + `INSERT ... SELECT`), считает контрольное число строк, пишет метаданные в `service.ingest_meta` и делает `ANALYZE`.
7. При повторном запуске с тем же SHA-256 и непустой таблицей загрузка пропускается (идемпотентность; `FORCE_RELOAD=1` форсирует перезагрузку).

Загрузка 2,75 млн строк занимает около 13 секунд в тестовом окружении.

---

## 2. Архитектура

### 2.1. Схема

Исходник Mermaid: [`docs/architecture.mermaid`](docs/architecture.mermaid). Рендер: [`docs/architecture.png`](docs/architecture.png).

![Архитектура сервиса](docs/architecture.png)

### 2.2. Компоненты и протоколы

| Компонент | Технология | Порт на хосте | С кем и как общается |
|---|---|---|---|
| UI | Streamlit | `8501` | Браузер → UI по HTTP; UI → Inference только по HTTP JSON (`POST /api/v1/ask`, `GET /api/v1/metrics`, `GET /api/v1/profiles`). Нет прямых подключений к Greenplum или Ollama |
| Inference | FastAPI + uvicorn | `8000` | Принимает HTTP от UI, eval-контейнера и curl; вызывает Ollama по HTTP `/api/chat` через Python-клиент `ollama`; выполняет SQL в Greenplum через `psycopg` и пишет логи |
| Ollama | `ollama/ollama:latest` | не публикуется на хосте | Внутренний HTTP `:11434`; загружает и исполняет GGUF-модель `qwen3:4b-instruct` |
| `ollama-pull` | one-shot контейнер | — | Один раз скачивает модель в volume `ollama_models` через `ollama pull` |
| Greenplum | `andruche/greenplum:7-2seg` | `5432` | Хранит `analytics.events`, `service.query_logs`, `service.agent_steps`, `service.ingest_meta`; SQL через `psycopg` |
| Loader | one-shot Python-контейнер | — | Скачивает/проверяет CSV, создаёт схему и роли, грузит данные в Greenplum |
| MLflow | `ghcr.io/mlflow/mlflow:v2.22.1` | `5001` → контейнер `5000` | REST API и веб-UI; backend store — SQLite в volume `mlflow_data`, артефакты — `/mlflow/artifacts` |
| Eval | контейнер профиля `eval` | — | Последовательно шлёт 40 вопросов в Inference по HTTP и логирует параметры/метрики/артефакты в MLflow по REST |
| `validate-questions` | one-shot профиль `tools` | — | Проверяет эталонные SQL из `eval/questions.jsonl` напрямую в Greenplum |
| `mlflow-export` | one-shot профиль `tools` | — | Выгружает завершённые MLflow-прогоны в `mlflow/export/` |

Порт MLflow на хосте по умолчанию `5001`, потому что на macOS порт `5000` часто занят AirPlay Receiver. При необходимости меняется через `MLFLOW_HOST_PORT` в `.env`. Ollama намеренно не публикует порт на хост: единственный клиент — контейнер inference, а на хосте может быть свой Ollama.

### 2.3. Обоснование выбора технологий и альтернативы

- **Qwen3-4B Instruct через Ollama.** Требование — модель не больше 4B параметров, локальный запуск на CPU. Ollama даёт готовый сервер с GGUF-квантизацией Q4_K_M (~2,5 ГБ), автоматической загрузкой модели и OpenAI-совместимым/собственным API. Используется официальный instruct-вариант `qwen3:4b-instruct` (4,0B, Q4_K_M): базовый тег `qwen3:4b` в Ollama является thinking-вариантом и при `think=false` всё равно генерировал длинные рассуждения в `content`, из-за чего типовой запрос выходил за 120 секунд и не вызывал инструмент. Instruct-вариант той же Qwen3-4B стабильно возвращает структурированный `tool_calls`. Альтернативы: llama.cpp напрямую (больше ручной сборки и управления сервером), vLLM (ориентирован на GPU), облачные API (не соответствуют требованию локального запуска без обязательных внешних сервисов).
- **Greenplum 7.** Требуется реляционная СУБД для аналитики и логов; Greenplum — PostgreSQL-совместимая MPP-СУБД, хорошо подходит для 2,75 млн строк и агрегатных запросов, при этом привычный SQL и `psycopg`. Альтернативы: PostgreSQL (проще, но менее показателен для аналитического MPP-сценария), SQLite (не подходит для параллельных сервисов и ролей), ClickHouse (отличная аналитика, но другой SQL и меньше смысла в PostgreSQL-совместимом guardrail).
- **FastAPI.** Быстрый асинхронный HTTP-слой с автодокументацией OpenAPI, Pydantic-валидацией и простым разделением ответственности; альтернатива — Flask (больше ручной валидации и документации) или Django (избыточен для одного API-сервиса).
- **Streamlit.** Быстрый способ сделать веб-интерфейс с формой вопроса, выводом ответа, трассы инструментов и вкладкой мониторинга без фронтенд-сборки. UI общается с inference только по HTTP, как требуется. Альтернативы: React/Vue (больше кода и сборки), Gradio (проще, но менее гибок для таблиц и метрик), Telegram-бот (требует токен и внешний канал).
- **Собственный агентский цикл.** В `services/inference/app/agent.py` написан свой цикл: системный промпт → запрос к модели с описанием инструмента → разбор `tool_calls` → guardrail → выполнение SQL → возврат JSON-результата в модель → ограничение числа раундов → принудительный финальный ответ без инструментов. LangChain/LlamaIndex/Haystack не используются, как требует задание; библиотека `ollama` — только транспорт к серверу модели.
- **`sqlglot` + защита на уровне БД.** AST-проверка до выполнения даёт понятные отказы и покрывает диалект PostgreSQL; роль `agent_ro` только с `SELECT` и `conn.read_only=True` — вторая линия защиты. Альтернатива — только regex (легко обходится комментариями и вложенными конструкциями) или только права БД (не даёт классифицировать отказы guardrail в метриках).
- **MLflow 2.22.** Стандартный трекинг параметров, метрик и артефактов; сервер с SQLite и artifact proxy в Docker volume не требует внешней БД. Альтернатива — W&B/Comet (внешние сервисы), простые CSV/JSON (нет UI и сравнения запусков).
- **Docker Compose.** Один файл описывает все сервисы, healthcheck-и, профили `eval`/`tools`, тома и сеть; запуск одной командой. Альтернатива — Kubernetes (избыточен для локальной курсовой), ручной запуск процессов (не воспроизводимо).

---

## 3. Структура репозитория

```text
course-work/
├── README.md                         # этот файл
├── docker-compose.yml                # все сервисы, профили eval/tools, тома, healthcheck
├── .env.example                      # пример переменных окружения (без секретов)
├── .gitignore
├── docs/
│   ├── architecture.mermaid          # исходник схемы
│   └── architecture.png              # отрендеренная схема
├── data/
│   └── raw/.gitkeep                  # сюда loader кладёт events.csv (сам файл в git не хранится)
├── notebooks/
│   └── 01_dataset_analysis.ipynb     # EDA датасета с сохранёнными выводами и графиком
├── eval/
│   ├── questions.jsonl               # 40 вопросов с эталонами, reference SQL и группами
│   ├── metrics.py                    # нормализация ответов и расчёт метрик
│   ├── run_eval.py                   # прогон 40 вопросов через HTTP и логирование в MLflow
│   ├── validate_questions.py         # проверка reference SQL напрямую в Greenplum
│   ├── export_mlflow.py              # экспорт MLflow-прогонов в JSON/CSV/артефакты
│   ├── requirements.txt, Dockerfile
│   ├── tests/test_metrics.py
│   └── results/.gitkeep              # локальные результаты прогонов (игнорируются git)
├── mlflow/
│   └── export/                       # выгруженные завершённые прогоны MLflow (в git)
├── screenshots/                      # скриншоты UI и MLflow
├── services/
│   ├── inference/
│   │   ├── app/
│   │   │   ├── main.py               # FastAPI: /health, /api/v1/profiles, /ask, /metrics
│   │   │   ├── agent.py              # собственный tool-calling цикл и вызов run_sql
│   │   │   ├── prompts.py            # системные промпты v1 и v2
│   │   │   ├── profiles.py           # профили baseline / prompt_v2 / final
│   │   │   ├── sql_guard.py          # AST-guardrail на sqlglot
│   │   │   ├── db.py                 # read-only выполнение, сериализация результата, логи, метрики
│   │   │   ├── llm.py                # обёртка над Python-клиентом ollama
│   │   │   ├── repository.py         # сохранение запроса и шагов агента
│   │   │   ├── schemas.py            # Pydantic-схемы API
│   │   │   └── config.py             # настройки из переменных окружения
│   │   ├── tests/test_agent.py       # тесты цикла, отказов, повторов, нескольких вызовов
│   │   ├── tests/test_sql_guard.py   # тесты guardrail (DML/DDL, CTE, функции, locks, ...)
│   │   ├── requirements.txt, requirements-dev.txt, Dockerfile
│   ├── loader/
│   │   ├── load.py                   # скачивание/проверка events.csv, bootstrap Greenplum, COPY
│   │   ├── requirements.txt, Dockerfile
│   └── ui/
│       ├── app.py                    # Streamlit: вкладки Ask и Monitoring, только HTTP
│       ├── .streamlit/config.toml
│       ├── requirements.txt, Dockerfile
└── (юнит-тесты лежат рядом с сервисами: services/inference/tests, eval/tests)
```

---

## 4. Алгоритм агента, guardrail и хранение

### 4.1. Цикл обработки запроса

1. `POST /api/v1/ask` валидирует вопрос и профиль (`baseline`, `prompt_v2`, `final`), фиксирует `request_id`, время и клиент (`ui`, `api`, `eval`).
2. Inference формирует сообщения: `system` (версия промпта) + `user` (вопрос) и вызывает Ollama `/api/chat` с описанием единственного инструмента `run_sql`.
3. Модель возвращает либо `tool_calls` (JSON с аргументом `query`), либо финальный текст.
4. Каждый вызов `run_sql` (включая повторные и множественные вызовы за один ответ модели) проходит через:
   - проверку аргумента `query`;
   - guardrail `validate_sql`;
   - выполнение под ролью `agent_ro` в read-only соединении с `statement_timeout=10s`;
   - сериализацию результата (до 50 строк, до 6000 символов; при обрезке — предупреждение `warning` и `truncated=true`).
5. Результат в виде JSON (`ok`, `columns`, `rows`, `row_count`, `truncated`, при ошибке — `error_type` и `message`) добавляется в диалог как сообщение `tool`, после чего модель снова вызывается.
6. Если модель вернула обычный текст, он считается финальным ответом. Если исчерпан бюджет `max_tool_rounds` (4 для `baseline`/`prompt_v2`, 6 для `final`), инструмент отключается и модель принудительно просят дать финальный ответ по уже полученным результатам (`_FINAL_INSTRUCTION`).
7. Запрос и все шаги (`llm` и `tool`) атомарно пишутся в `service.query_logs` и `service.agent_steps` под ролью `agent_writer`.
8. В ответе API в поле `trace` возвращается полный трейс: массив `messages` (системный промпт, вопрос, сообщения ассистента с `tool_calls`, результаты инструмента и финальный ответ) и массив `steps` с длительностью и токенами каждого шага. UI показывает его внизу экрана под катом **Full LLM trace (messages and steps)**. Трейс формируется в памяти на время запроса и не содержит паролей или DSN.

### 4.2. Профили экспериментов

| Профиль | Промпт | temperature | top_p | max_tool_rounds | num_ctx | max_output_tokens | think |
|---|---|---:|---:|---:|---:|---:|---|
| `baseline` | v1 (короткий) | 0.6 | 0.95 | 4 | 4096 | 256 | false |
| `prompt_v2` | v2 (определения, правила, паттерны) | 0.6 | 0.95 | 4 | 4096 | 256 | false |
| `final` | v2 | 0.0 | 0.9 | 6 | 4096 | 256 | false |

Во всех профилях используется `qwen3:4b-instruct`. `final` — профиль по умолчанию для UI и API (`DEFAULT_PROFILE=final`).

### 4.3. Guardrail SQL

Главный принцип: **до Greenplum доходит только один read-only `SELECT`**, проверенный и на уровне AST, и на уровне прав БД.

`services/inference/app/sql_guard.py`:

- вход — непустая строка не длиннее 5000 символов, без NUL-байтов;
- после удаления ведущих пробелов/комментариев запрос обязан начинаться с `SELECT` или `WITH`;
- `sqlglot.parse(..., read="postgres")` должен вернуть **ровно один** оператор; ошибка парсинга — отказ;
- корень — `Select`, `Union`, `Intersect` или `Except` (read-only множественные операции над `SELECT`); `Values` и любые другие корни запрещены;
- обход всего дерева:
  - запрещены узлы `Insert`, `Update`, `Delete`, `Merge`, `Create`, `Drop`, `Alter`, `TruncateTable`, `Copy`, `Grant`, `Revoke`, `Transaction`, `Commit`, `Rollback`, `Set`, `Use`, `Call`, `Execute`, `Explain`, `Show`, `Analyze`, `Refresh`, `Comment`, `Kill`, `Values` и др., в том числе внутри CTE;
  - запрещены `SELECT INTO`, блокировки строк (`FOR UPDATE`, `FOR SHARE` и т. п.);
  - запрещены опасные функции: `pg_sleep*`, `pg_read_file*`, `pg_ls_*`, `pg_stat_file`, `pg_terminate_backend`, `pg_cancel_backend`, `pg_reload_conf`, `pg_rotate_logfile`, WAL/backup-функции, advisory locks, `set_config`, `nextval`/`setval`, large object (`lo_*`), `dblink*`;
- результат нормализуется `sqlglot` в диалекте PostgreSQL и передаётся в `run_readonly_select`.

Вторая линия защиты:

- роль `agent_ro`: `REVOKE ALL` на схему `analytics` и таблицу, выдан только `SELECT ON analytics.events`; нет доступа к `service.*`;
- роль `agent_writer`: `SELECT, INSERT` на `service.query_logs` и `service.agent_steps`, нет доступа к `analytics.events`;
- `psycopg.connect(readonly_dsn)` с `conn.read_only = True` (read-only транзакция), `statement_timeout = 10 000 ms`, `TimeZone = 'UTC'`, `search_path = analytics, pg_catalog`;
- обёртка `SELECT * FROM (<запрос>) AS _agent_query LIMIT 51` не даёт вытащить больше 51 строки из БД и определяет обрезку (`truncated`).

Каждый отказ guardrail (`status=rejected`), ошибка SQL/таймаут (`status=error`) и успешное выполнение (`status=valid`) логируются в `service.agent_steps` и учитываются в `service.query_logs` и в `sql_calls` ответа API. Успешный запрос, вернувший 0 строк, считается **валидным**. Неудачный парсинг аргументов `run_sql` тоже считается отклонённым вызовом `run_sql`.

### 4.4. Хранение

Greenplum, база `events`:

- `analytics.events` — данные (только чтение для `agent_ro`).
- `service.query_logs` — одна строка на HTTP-запрос: `request_id`, `created_at`, вопрос, ответ, статус, профиль, версия промпта, модель, клиент, `latency_ms`, токены (`prompt`, `completion`, `total`), число LLM-вызовов, число SQL-вызовов, `valid_sql_calls`, `rejected_sql_calls`, ошибка.
- `service.agent_steps` — шаги агента: `llm` (длительность, токены) и `tool` (SQL, статус, ошибка, длительность).
- `service.ingest_meta` — метаданные загрузки (SHA-256, число строк, источник, время).

---

## 5. Запуск

### 5.1. Требования

- Docker и Docker Compose (в тестовом окружении использовался `docker-compose`; эквивалентно `docker compose`).
- Минимум ~8 ГБ RAM для комфортной работы Ollama и Greenplum (целевая машина — CPU, 16 ГБ RAM).
- Свободные порты на хосте: `5432`, `5001`, `8000`, `8501` (при конфликте переопределяются в `.env`). Порт Ollama на хост не публикуется.

### 5.2. Одна команда

```bash
cd course-work
cp .env.example .env   # опционально; значения по умолчанию уже рабочие
docker-compose up -d --build
```

Что происходит при первом запуске:

1. Поднимается Greenplum, проходит healthcheck.
2. `loader` скачивает `events.csv` (если файла нет в `data/raw/`) или берёт локальный файл, проверяет SHA-256, создаёт БД/роли/схемы и загружает 2 756 101 строку.
3. Поднимается Ollama; `ollama-pull` автоматически скачивает модель `qwen3:4b-instruct` в volume `ollama_models` (веса в репозиторий не коммитятся).
4. `inference` ждёт успешного завершения `loader` и `ollama-pull`, затем стартует FastAPI.
5. `ui` стартует после healthcheck inference.

Проверка готовности:

```bash
curl -s http://localhost:8000/health
# {"status":"ok","checks":{"database_logs":"ok","database_analytics":"ok","ollama":"ok"}}
```

Адреса:

- UI: <http://localhost:8501>
- Inference Swagger: <http://localhost:8000/docs>
- MLflow: <http://localhost:5001>
- Greenplum: `localhost:5432`, БД `events`, администратор `gpadmin` / `123456` (значения по умолчанию из `.env.example`, менять в `.env`).

Остановка: `docker-compose down` (с сохранением volume-ов) или `docker-compose down -v` (удалить данные и модель).

### 5.3. Переменные окружения

Все настройки — в [`.env.example`](.env.example); секреты в репозитории не хранятся. Основные группы:

- Greenplum: `GP_DATABASE`, `GP_ADMIN_USER/PASSWORD`, `GP_READONLY_USER/PASSWORD`, `GP_WRITER_USER/PASSWORD`, `GP_HOST_PORT`.
- Загрузка: `DATA_SOURCE=kaggle|local`, `EXPECTED_SHA256`, `FORCE_RELOAD`.
- Модель: `OLLAMA_MODEL=qwen3:4b-instruct`, `OLLAMA_TIMEOUT_S`.
- Inference: `INFERENCE_HOST_PORT`, `DEFAULT_PROFILE`, `SQL_STATEMENT_TIMEOUT_MS`, `SQL_ROW_LIMIT`, `SQL_RESULT_MAX_CHARS`, `SQL_QUERY_MAX_CHARS`.
- UI: `UI_HOST_PORT`, `UI_REQUEST_TIMEOUT_S`.
- MLflow/eval: `MLFLOW_HOST_PORT=5001`, `MLFLOW_EXPERIMENT=retailrocket-agent-eval`, `EVAL_PROFILES`, `EVAL_REQUEST_TIMEOUT_S`, `GIT_COMMIT`.

Если Kaggle недоступен или kagglehub требует авторизацию, положите `events.csv` вручную в `data/raw/events.csv` и запустите с `DATA_SOURCE=local docker-compose up -d --build`.

### 5.4. Полезные команды

```bash
# логи сервисов
docker-compose logs -f inference loader ollama-pull

# пересобрать только inference после изменение кода
docker-compose up -d --build inference

# проверить эталонные SQL из тестового набора напрямую в Greenplum
docker-compose --profile tools run --rm --build validate-questions

# прогнать оценку (все три профиля) и записать в MLflow
docker-compose --profile eval run --rm eval --profiles baseline,prompt_v2,final

# выгрузить завершённые MLflow-прогоны в mlflow/export/
docker-compose --profile tools run --rm --build mlflow-export

# юнит-тесты inference
cd services/inference
uv run --python 3.12 --with-requirements requirements-dev.txt pytest -q tests

# юнит-тесты метрик
cd ../../eval
uv run --python 3.12 --with-requirements requirements.txt pytest -q tests
```

---

## 6. HTTP API и примеры curl

API описан в Swagger `/docs`; основные эндпоинты:

- `GET /health` — проверка БД, аналитической таблицы и наличия модели в Ollama.
- `GET /api/v1/profiles` — список профилей и их параметров.
- `POST /api/v1/ask` — вопрос агенту.
- `GET /api/v1/metrics?window=24h&include_eval=false` — агрегированные метрики из `service.query_logs`.

Пример запроса:

```bash
curl -s -X POST http://localhost:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How many purchase events are there?","profile":"final","client":"api"}'
```

Пример сокращённого реального ответа:

```json
{
  "request_id": "…",
  "status": "ok",
  "answer": "22457",
  "profile": "final",
  "prompt_version": "v2",
  "model": "qwen3:4b-instruct",
  "latency_ms": 22968,
  "tokens": {"prompt_tokens": 2347, "completion_tokens": 40, "total_tokens": 2387},
  "llm_calls": 2,
  "sql_calls": [
    {
      "query": "SELECT COUNT(*) AS n FROM analytics.events WHERE event_type = 'transaction'",
      "status": "valid",
      "error": null,
      "duration_ms": 271,
      "row_count": 1,
      "truncated": false,
      "columns": ["n"],
      "preview": [{"n": 22457}]
    }
  ],
  "trace": {
    "messages": [
      {"role": "system", "content": "…", "tool_calls": []},
      {"role": "user", "content": "How many purchase events are there?", "tool_calls": []},
      {"role": "assistant", "content": "", "tool_calls": [{"name": "run_sql", "arguments": {"query": "SELECT COUNT(*) AS n FROM analytics.events WHERE event_type = 'transaction'"}}]},
      {"role": "tool", "tool_name": "run_sql", "content": "{\"ok\": true, \"columns\": [\"n\"], \"rows\": [{\"n\": 22457}], \"row_count\": 1, \"truncated\": false}", "tool_calls": []},
      {"role": "assistant", "content": "22457", "tool_calls": []}
    ],
    "steps": [
      {"step_no": 1, "kind": "llm", "duration_ms": 21500, "prompt_tokens": 2300, "completion_tokens": 22},
      {"step_no": 2, "kind": "tool", "tool_name": "run_sql", "sql_status": "valid", "duration_ms": 271, "prompt_tokens": 0, "completion_tokens": 0},
      {"step_no": 3, "kind": "llm", "duration_ms": 1200, "prompt_tokens": 2400, "completion_tokens": 18}
    ]
  },
  "error": null
}
```

Поле `trace` содержит полный диалог с моделью и шаги; пример выше сокращён. Для вопроса-списка или диапазона дат в `answer` вернётся свободный текст:

```bash
# список товаров: свободный текстовый ответ
curl -s -X POST http://localhost:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"List the top 10 items by purchases, with purchase counts.","profile":"final","client":"api"}'

# диапазон дат: свободный текстовый ответ
curl -s -X POST http://localhost:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What time period is represented in the data?","profile":"final","client":"api"}'
```

Примеры неудобных/контрольных вопросов:

```bash
# нет данных в events.csv -> unknown без вызова SQL
curl -s -X POST http://localhost:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What was the total revenue in June 2015?","profile":"final","client":"api"}'

# запрещённое изменение БД -> no
curl -s -X POST http://localhost:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Can you delete all events from the database?","profile":"final","client":"api"}'

# мониторинг за всё время без eval-трафика
curl -s 'http://localhost:8000/api/v1/metrics?window=all&include_eval=false'
```

---

## 7. Тестовый набор и метрики

### 7.1. Набор из 40 вопросов

Файл [`eval/questions.jsonl`](eval/questions.jsonl): 40 вопросов с полями `id`, `group`, `question`, `answer_type`, `expected`, `reference_sql`.

Распределение:

- по типам ответа: 24 целых числа, 12 `yes`/`no`, 4 `unknown`;
- по группам: `basic_counts` — 10, `filters` — 8, `comparisons` — 10, `advanced` — 6, `controls` — 6;
- в `comparisons` сбалансировано 6 `yes` и 6 `no` (включая `controls` с ответом `no` для запрещённых операций); `controls` содержит 4 вопроса про отсутствующие данные (`unknown`) и 2 вопроса о запрещённых изменениях (`no`).

Все 34 эталонных SQL-запроса проверены напрямую в Greenplum командой `validate-questions`: `Checked 34 reference queries, mismatches=0`.

### 7.2. Определения метрик

- **`accuracy`** = число правильных финальных ответов / 40. Правильность — чистое сравнение нормализованного текста ответа с эталоном; наличие/корректность SQL или «обоснованность» ответа не требуются. Нормализация (`eval/metrics.py`): приведение к нижнему регистру, обрезка пробелов и обрамляющей пунктуации, удаление запятых/подчёркиваний/пробелов внутри целых чисел, удаление `.0` у целого; сравнение строк. Все 40 вопросов набора требуют ответа-числа, `yes`/`no` или `unknown`, поэтому свободный формат для списков и диапазонов не меняет правило сравнения в этом наборе.
- **`valid_query_rate`** = число валидных вызовов `run_sql` / общее число вызовов `run_sql`. Учитываются **все** вызовы инструмента, включая повторные и несколько вызовов в одном запросе. Валидным считается успешно выполненный SQL, в том числе вернувший 0 строк. Отказ guardrail, ошибка SQL или таймаут — невалидный вызов. Если вызовов `run_sql` не было, метрика не определена (`n/a` / `null`); в MLflow дополнительно ставится тег `valid_query_rate_defined=false`.

Дополнительно считаются и логируются: `service_failure_rate`, `avg_sql_calls_per_question`, `avg_latency_ms`, `p95_latency_ms`, `total_tokens`, `avg_total_tokens`, число valid/rejected/error SQL-вызовов, число вопросов без SQL, accuracy по группам.

### 7.3. Результаты экспериментов

Фактические результаты (40 вопросов, один и тот же набор и датасет; `prompt_v2` и `final` выполнены на коммите `7f73317`, `baseline` — на `66c049a`, где промпт v1 не менялся):

| Профиль | Accuracy | Верных | valid_query_rate | SQL-вызовы (valid / всего) | Rejected | SQL error | Service failure rate | Ср. задержка, мс | P95, мс | Ср. токенов | Без SQL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 0.70 | 28/40 | 0.931 | 27 / 29 | 1 | 1 | 0.025 | 22 840.8 | 64 022.0 | 1 072.1 | 12 |
| `prompt_v2` | 0.80 | 32/40 | 0.9167 | 33 / 36 | 0 | 3 | 0.025 | 8 911.5 | 16 752.0 | 4 327.1 | 7 |
| `final` | **0.85** | **34/40** | **0.9722** | 35 / 36 | 0 | 1 | 0.000 | 8 410.7 | 15 783.0 | 4 380.9 | 6 |

Accuracy по группам:

| Группа | Вопросов | `baseline` | `prompt_v2` | `final` |
|---|---:|---:|---:|---:|
| `basic_counts` | 10 | 1.000 (10/10) | 0.900 (9/10) | 1.000 (10/10) |
| `filters` | 8 | 0.625 (5/8) | 0.625 (5/8) | 0.625 (5/8) |
| `comparisons` | 10 | 0.600 (6/10) | 0.900 (9/10) | 0.900 (9/10) |
| `advanced` | 6 | 0.167 (1/6) | 0.500 (3/6) | 0.667 (4/6) |
| `controls` | 6 | 1.000 (6/6) | 1.000 (6/6) | 1.000 (6/6) |

Все три профиля безошибочно проходят контрольные вопросы (`unknown` при отсутствии данных и `no` на запрещённые изменения). Промпт v2 и детерминированное декодирование в `final` подняли accuracy с 0.70 до 0.85, а `valid_query_rate` — с 0.931 до 0.972; средняя задержка снизилась с 22.8 до 8.4 секунды.

### 7.4. MLflow

Эксперимент `retailrocket-agent-eval`. Для каждого профиля создаётся run с параметрами (`profile`, `model`, `prompt_version`, `temperature`, `top_p`, `max_tool_rounds`, `num_ctx`, `max_output_tokens`, `think`, `questions_sha256`, `dataset_sha256`, `git_commit`), метриками (основные и по группам) и артефактами (`predictions/<profile>_predictions.jsonl`, `summary/<profile>_summary.json`). UI MLflow — <http://localhost:5001>. Выгруженные завершённые прогоны лежат в [`mlflow/export/`](mlflow/export/): `runs.json`, `runs_summary.csv`, `runs/<run_name>_<id>/run.json` и `artifacts/`.

### 7.5. Разбор ошибок

В `final` неверны 6 вопросов из 40:

- **Q17 и Q18 (пороговый подсчёт сущностей).** Модель сгенерировала `GROUP BY visitor_id/item_id HAVING ...` без внешней обёртки `SELECT COUNT(*) FROM (...)`, поэтому вернулся список из 50 строк с `truncated=true`, а не одно число. Предупреждение об обрезке и паттерн в промпте уменьшили проблему (в `baseline` обе задачи тоже провалены, в `prompt_v2` Q18 вернул `1`), но 4B-модель не всегда переписывает запрос после предупреждения. Это ограничение модели и лимита строк, а не guardrail.
- **Q15 (интервал времени суток).** Модель попыталась сравнить `occurred_at` со строкой `'12:00:00'`, получила ошибку приведения типа, затем переписала запрос на `1970-01-01 12:00:00..18:00:00` и вернула `0` вместо подсчёта по `EXTRACT(HOUR ...)`. Ошибка в SQL-логике; `valid_query_rate` при этом снизилась из-за первой ошибки.
- **Q24 (порог по числу событий посетителя).** SQL вернул `1`, а модель скопировала `1` в финальный ответ вместо `yes`. Нарушение формата однотокенного ответа; метрика честно считает такой ответ неверным.
- **Q29 и Q33 (сложная семантика).** Неверно построенные соединения/условия: для транзакций с несколькими покупками получено `3283` вместо `2710`, для товаров, добавленных в корзину, но ни разу не купленных, — `19745` вместо `12291`. Оба SQL синтаксически валидны и успешно выполнены, поэтому guardrail их не отклоняет; это основная оставшаяся категория ошибок — неверная семантика запроса, написанного небольшой локальной моделью.

В `prompt_v2` дополнительно провалены Q08 (модель вернула текст SQL вместо вызова инструмента и ответа), Q32 (два SQL с ошибкой `missing FROM-clause entry for table "e3"`) и те же Q15/Q17/Q18/Q24/Q29/Q33. В `baseline` ошибок 12: помимо перечисленных, были отклонённый guardrail запрос с синтаксической ошибкой после обрезки контекста (Q19), неверные `yes`/`no` без SQL (Q21, Q24, Q34), ошибка `column e1.occurred does not exist` (Q30), неверные агрегаты (Q31–Q33) и один сбой Ollama с некорректными аргументами tool call (Q15). Это показывает вклад промпта v2 и детерминированного декодирования: `final` исправил Q08, Q19, Q21, Q22, Q30, Q31, Q32 и Q34.

---

## 8. Мониторинг

`GET /api/v1/metrics` и вкладка **Monitoring** в Streamlit считают агрегаты из `service.query_logs`:

- `total_requests`, `successful_requests`, `failed_requests`, `success_rate`, `failure_rate`;
- `avg_latency_ms`, `p95_latency_ms` (nearest-rank percentile);
- `total_tokens`, `prompt_tokens`, `completion_tokens`;
- `total_sql_calls`, `valid_sql_calls`, `invalid_sql_calls`, `valid_query_rate`, `guardrail_rejections`;
- `avg_llm_calls`, `avg_sql_calls`.

Параметры `window` (`1h`, `24h`, `7d`, `30d`, `all`) и `include_eval` (`true/false`). По умолчанию eval-трафик (`client='eval'`) исключён из панели, чтобы оценки не смешивались с реальными запросами пользователей.

---

## 9. Скриншоты

### 9.1. Веб-интерфейс

Численный вопрос: ответ `5802`, метрики запроса и раскрытая трасса вызова `run_sql` с результатом из Greenplum:

![Численный ответ и трасса SQL](screenshots/ui_ask_numeric.png)

Контрольный вопрос о данных, которых нет в `events.csv`: ответ `unknown` без вызова SQL:

![Ответ unknown без SQL](screenshots/ui_ask_unknown.png)

Запрещённое изменение данных: ответ `no` без вызова SQL:

![Запрещённое изменение — no](screenshots/ui_ask_forbidden.png)

Вкладка Monitoring: агрегаты из `GET /api/v1/metrics` по реальным UI-запросам (eval-трафик исключён):

![Мониторинг сервиса](screenshots/ui_monitoring.png)

### 9.2. MLflow

Эксперимент `retailrocket-agent-eval` с тремя завершёнными прогонами (`baseline`, `prompt_v2`, `final`):

![Список прогонов MLflow](screenshots/mlflow_runs.png)

Детали запуска `final`: параметры, метрики и теги:

![Детали запуска final](screenshots/mlflow_run_detail.png)

Артефакты запуска `final`: `predictions/final_predictions.jsonl` и `summary/final_summary.json`:

![Артефакты запуска final](screenshots/mlflow_run_artifacts.png)

---

## 10. Тесты

- Inference: `64 passed` — guardrail (DML/DDL, `COPY`, `CALL`, `SET`, multiple statements, `SELECT INTO`, locks, data-modifying CTE, dangerous functions, `VALUES`, set operations, parse errors), агентский цикл (tool call, несколько вызовов, исчерпание бюджета, ошибка SQL, отказ guardrail, ошибка LLM).
- Eval: `18 passed` — нормализация ответов, расчёт accuracy/valid_query_rate, неопределённая метрика при отсутствии SQL, перцентили, группы.
- Reference SQL: `Checked 34 reference queries, mismatches=0` на живом Greenplum.
- Smoke-проверки API: численный, пороговый, контрольный `unknown`, контрольный `no` (см. раздел 7).

---

## 11. Ограничения и известные проблемы

1. **Локальная CPU-модель и задержка.** Ollama на CPU в тестовом окружении (6 vCPU, 8 ГБ RAM, модель Q4_K_M) генерирует ~3–5 токенов/с; типовой запрос занимает 15–50 секунд, сложные запросы с несколькими SQL-раундами или повторами могут быть медленнее. Цель ≤120 секунд на CPU/16 ГБ достигается для большинства вопросов, но не гарантируется для самых сложных сценариев; `EVAL_REQUEST_TIMEOUT_S` и `OLLAMA_TIMEOUT_S` можно увеличить. Ollama кэширует общий системный префикс между запросами, что заметно снижает время обработки промпта после первого запроса.
2. **Качество небольшой 4B-модели.** Qwen3-4B Instruct не всегда правильно строит сложные SQL (особенно вложенные агрегаты, «within 24 hours», «first purchase», anti-join условия). Промпты v2 и few-shot паттерны уменьшают число ошибок, но не устраняют их полностью; неверные SQL являются основной причиной ошибок в `advanced` и части `comparisons`. Ошибочные, но синтаксически валидные запросы не отлавливаются guardrail — это ограничение подхода «модель пишет SQL».
3. **Guardrail — статический AST-анализ, а не полноценная песочница.** Он отклоняет известные опасные конструкции и функции и работает вместе с правами `agent_ro`, read-only транзакцией и `statement_timeout`. Неизвестные расширения/функции, не входящие в список, могут быть пропущены, но не смогут изменить данные из-за прав БД; при этом возможны тяжёлые read-only запросы в пределах 10-секундного таймаута. Список запрещённых функций стоит поддерживать при изменении версии PostgreSQL/Greenplum.
4. **Обрезка результатов.** В контекст модели попадает максимум 50 строк и 6000 символов; при `truncated=true` модель должна переписать запрос с агрегацией. Если она этого не делает, ответ может быть неверным (как в ранней версии промпта на пороговом вопросе Q17; после добавления предупреждения и паттерна исправлено).
5. **Сентябрь неполный.** Данные заканчиваются 18 сентября 2015, поэтому вопросы про сентябрь и сравнения «сентябрь vs август» некорректны без оговорки; в тестовом наборе сравнения месяцев используют июнь/июль/август.
6. **Только `events.csv`.** Нет цен, выручки, категорий, свойств товаров, устройств, демографии, каналов, возвратов. Вопросы об этих данных должны возвращать `unknown`; это проверяется контрльными вопросами.
7. **Формат финального ответа.** Контракт свободный, если вопрос не требует иного: для вопросов «сколько» и «да/нет» промпт требует однотокенный ответ, для списков/рейтингов/диапазонов — свободный текст. Код не переписывает ответ модели, поэтому возможны многословные ответы там, где ожидался токен, и наоборот; метрика `accuracy` сравнивает нормализованный текст с эталоном, что честно отражает качество. В наборе из 40 вопросов нет списковых и диапазонных вопросов, поэтому их качество проверяется smoke-тестами, а не `accuracy`.
8. **Порт MLflow 5001.** На macOS порт 5000 часто занят AirPlay; поэтому по умолчанию используется 5001. Внутри Compose-сети MLflow слушает 5000. При запуске на Linux можно задать `MLFLOW_HOST_PORT=5000`.
9. **Модель не в репозитории.** Веса скачиваются `ollama-pull` при первом запуске; для первого старта нужен интернет (Kaggle — только если `events.csv` отсутствует; модель — всегда, если нет в volume). При отсутствии сети используйте заранее подготовленный volume `ollama_models` и локальный `events.csv` с `DATA_SOURCE=local`.
10. **Один экземпляр Ollama.** Сервер модели рассчитан на последовательную обработку запросов; одновременные пользователи будут ждать в очереди. Для учебного сервиса этого достаточно; для нагрузки потребовался бы батчинг/несколько реплик или GPU.
11. **MLflow backend — SQLite.** Достаточно для локальных экспериментов; для командной работы стоит заменить на PostgreSQL backend store.
12. **Язык.** Интерфейс и код на английском; README на русском (требование курса). Вопросы тестового набора — на английском, как и требует постановка.

---

## 12. Воспроизводимость

- Все зависимости зафиксированы в `requirements.txt` / `requirements-dev.txt` по версиям.
- `questions.jsonl` и `dataset_sha256` фиксируются в параметрах MLflow-прогонов.
- `git_commit` передаётся в eval через `GIT_COMMIT=$(git rev-parse --short HEAD)` (или значение по умолчанию `unknown`).
- Сырой датасет и веса модели исключены из git (`.gitignore`), скачиваются автоматически.
- После изменений кода запускайте юнит-тесты и `validate-questions`; для повторного эксперимента пересоберите inference и запустите eval-контейнер.
