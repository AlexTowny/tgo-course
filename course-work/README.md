# Агент с инструментами над данными RetailRocket

![Пример ответа с линейным графиком по месяцам](screenshots/ui_ask_average_check_chart.png)

Курсовая работа по теме 2: **агент с инструментами над структурированными данными**. Пользователь задаёт вопрос на естественном языке о журнале событий и каталоге товаров интернет-магазина (цены и категории из `item_properties`), локальная языковая модель Qwen3-4B предлагает SQL-запрос, вызывает инструмент `run_sql`, а при запросе графика — инструмент `generate_chart` (seaborn), код проверяет SQL защитным контуром, выполняет его в Greenplum под read-only ролью и возвращает модели компактный результат. Финальный ответ выводится в Markdown; для вопросов «сколько», «да/нет», цены/выручки и недоступных данных сохраняются строгие форматы (одно число, `yes`/`no`, `unknown`), списки, рейтинги и пояснения оформляются Markdown, а сгенерированные PNG-графики автоматически прикладываются к ответу.

Сервис запускается одной командой `docker-compose up -d --build` на машине без GPU, работает полностью локально (без облачных API), хранит логи запросов и шагов агента в Greenplum, пишет эксперименты в MLflow и отдаёт метрики через HTTP API и вкладку Monitoring в веб-интерфейсе.

---

## 1. Задача и данные

### 1.1. Постановка задачи

Нужно отвечать на вопросы разных типов:

- численные («How many purchase events occurred in July 2015?») — финальный ответ должен быть одним целым числом;
- да/нет («Were there more purchase events in August 2015 than in July 2015?») — финальный ответ `yes` или `no`;
- списки, рейтинги и диапазоны («List the top 10 items by purchases», «What time period is represented in the data?») — финальный ответ в Markdown по результатам SQL;
- запросы графиков («Show a bar chart of purchases per month in 2015») — модель вызывает `generate_chart`, seaborn строит простой bar/line/scatter-график, PNG прикладывается к Markdown-ответу и отдаётся по HTTP;
- вопросы о данных, которых нет в доступных таблицах (названия товаров, бренды, устройства, демография, каналы, возвраты, прогнозы, бизнес-рекомендации), — `unknown`;
- вопросы о запрещённых изменениях БД — `no`.

Цены, выручка и категории теперь доступны: они загружаются из `item_properties_part1.csv` и `item_properties_part2.csv` в таблицы `analytics.item_prices`, `analytics.item_categories` и сырую `analytics.item_properties`. Выручка считается по цене, действовавшей на момент покупки (последний снимок цены с `observed_at <= occurred_at`), а не по последней цене из датасета. Формат ответа задаётся вопросом: код не навязывает один токен для всех случаев, но для вопросов «сколько» и «да/нет» промпт требует строгий формат, чтобы ответ было удобно сравнивать автоматически. Модель делает только узкую работу: по системному промпту и схеме таблиц формирует вызов инструмента `run_sql` с SQL-запросом (и при необходимости `generate_chart` с SQL и настройками графика), а затем по полученным строкам — Markdown-ответ. Всё остальное делает код: проверка SQL, выполнение, ограничения результата, рендер графиков, логирование, метрики, оценка экспериментов и полный трейс работы LLM.

### 1.2. Источник данных

Используются файлы датасета [`retailrocket/ecommerce-dataset`](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset): **`events.csv`**, **`item_properties_part1.csv`** и **`item_properties_part2.csv`**. Файл `category_tree.csv` не используется: в нём только дерево категорий без названий, а числовые `categoryid` уже есть в `item_properties`.

**`events.csv`** — поведенческие события:

- Размер файла: 94 237 913 байт.
- SHA-256: `3745aa83238b1e6d44d8fda209807899f420084398f94ddf745f3cbcfecbf9e7`.
- Строк (событий): 2 756 101.
- Период: `2015-05-03 03:00:04.384 UTC` — `2015-09-18 02:59:47.788 UTC` (в CSV timestamp в миллисекундах Unix epoch; при загрузке переводится в `timestamptz` в UTC).
- Сентябрь 2015 неполный: данные обрываются 18 сентября, поэтому сравнения месяцев с участием сентября требуют оговорки.

**`item_properties_part1.csv`**:

- Размер файла: 484 315 749 байт.
- SHA-256: `30aad5aeca58b2dc27dcc73e1708565f5818e45adb3eb57401f91e87355b0b81`.
- Строк: 20 275 902 в сумме с part2 (после объединения двух файлов).

**`item_properties_part2.csv`**:

- Размер файла: 408 929 907 байт.
- SHA-256: `d5e7d1a91dc40f522aeb596b267e6c87d8aed689a7192d12369cfb165eb987e5`.

Файлы `item_properties` содержат снимки свойств товаров (`timestamp,itemid,property,value`): 18 недельных срезов с `2015-05-10 03:00:00 UTC` по `2015-09-13 03:00:00 UTC`. В них найдены:

- `property = '790'` — **цена**: 1 790 516 снимков для 417 053 уникальных товаров, значения в формате `n15360.000` (число в единицах датасета, без валюты); 185 246 товаров из `events.csv` имеют хотя бы один снимок цены;
- `property = 'categoryid'` — **категория**: 788 214 снимков для 417 053 товаров, 1 242 уникальных числовых `category_id` (у части товаров категория со временем меняется);
- остальные `property` — служебные/каталожные числовые идентификаторы без документации; они сохраняются только в сырой таблице и не используются агентом.

Важно: цена в датасете — недельный снимок, а не событие; для покупки берётся последний снимок с `observed_at <= occurred_at`. У 20 529 снимков цена равна `0`, встречаются экстремальные значения (до ~1.2 млрд); валюта и правила очистки в исходном датасете не заданы, поэтому значения не пересчитываются и не чистятся.

Схема таблицы `analytics.events` в Greenplum:

| Колонка | Тип | Смысл |
|---|---|---|
| `occurred_at` | `timestamptz NOT NULL` | время события в UTC |
| `visitor_id` | `bigint NOT NULL` | анонимный идентификатор посетителя |
| `event_type` | `text NOT NULL` | `view`, `addtocart` или `transaction` |
| `item_id` | `bigint NOT NULL` | идентификатор товара |
| `transaction_id` | `bigint NULL` | идентификатор транзакции; заполнен только у `transaction` и общий для нескольких покупок в одной транзакции |

Таблица распределена по `visitor_id` (`DISTRIBUTED BY (visitor_id)`). В исходном CSV `transactionid` хранится как текст из-за пустых значений; загрузчик проверяет инвариант «непустой `transaction_id` только у `transaction`-событий» и преобразует пустые строки в `NULL`.

Дополнительные таблицы в схеме `analytics`:

| Таблица | Колонки | Назначение |
|---|---|---|
| `analytics.item_properties` | `observed_at timestamptz`, `item_id bigint`, `property text`, `value text` | сырые 20 275 902 строки из `item_properties_part1/part2` (`DISTRIBUTED BY (item_id)`) |
| `analytics.item_prices` | `observed_at timestamptz`, `item_id bigint`, `price numeric(18,2)` | разобранные цены из `property='790'`, 1 790 516 снимков; индекс `(item_id, observed_at DESC)` |
| `analytics.item_categories` | `observed_at timestamptz`, `item_id bigint`, `category_id bigint` | разобранные категории из `property='categoryid'`, 788 214 снимков; индекс `(item_id, observed_at DESC)` |

Все три таблицы доступны роли `agent_ro` только на чтение.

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

Справочные значения по `item_properties` (проверены в Greenplum):

| Показатель | Значение |
|---|---:|
| Строк в `analytics.item_properties` | 20 275 902 |
| Снимков цены (`item_prices`) | 1 790 516 |
| Уникальных товаров с ценой | 417 053 |
| Снимков категорий (`item_categories`) | 788 214 |
| Уникальных категорий | 1 242 |
| Товаров из событий с ценой/категорией | 185 246 |
| Выручка июня 2015 по доступным ценам (учтено 4 883 покупочных события из 5 043) | 508 522 584.00 |

### 1.3. Контроль качества данных при загрузке

`services/loader/load.py` — одноразовый init-контейнер:

1. Ждёт готовности Greenplum.
2. Если `data/raw/events.csv` или `data/raw/item_properties_part1.csv` / `item_properties_part2.csv` отсутствуют, скачивает соответствующие файлы через `kagglehub` (или требует локальные файлы при `DATA_SOURCE=local`; для `item_properties` есть fallback на скачивание всего архива, если точечная загрузка не поддерживается версией `kagglehub`).
3. Проверяет заголовки (`timestamp,visitorid,event,itemid,transactionid` и `timestamp,itemid,property,value`) и SHA-256 каждого файла.
4. Создаёт БД `events`, роли `agent_ro` / `agent_writer`, схемы `analytics` и `service`, таблицы `events`, `item_properties`, `item_prices`, `item_categories`, индексы и права.
5. Загружает `events.csv` во временную staging-таблицу через `COPY ... FROM STDIN`, проверяет типы событий и согласованность `transaction_id`, атомарно заменяет `analytics.events` (`TRUNCATE` + `INSERT ... SELECT`), проверяет число строк, пишет метаданные и делает `ANALYZE`.
6. Загружает оба `item_properties` CSV в staging через `COPY ... FROM STDIN` (заголовки пропускаются), валидирует формат `property='790'` (`^n[0-9]+(\.[0-9]+)?$`) и `property='categoryid'` (целое), атомарно заполняет `analytics.item_properties`, `analytics.item_prices` и `analytics.item_categories`, проверяет число строк, пишет метаданные и делает `ANALYZE`.
7. При повторном запуске с теми же SHA-256 и непустыми таблицами каждая загрузка пропускается независимо (идемпотентность; `FORCE_RELOAD=1` форсирует перезагрузку).

В тестовом окружении загрузка 2,75 млн событий занимает около 13 секунд, а 20,28 млн строк `item_properties` — около 17 секунд.

---

## 2. Архитектура

### 2.1. Схема

Исходник Mermaid: [`docs/architecture.mermaid`](docs/architecture.mermaid). Рендер: [`docs/architecture.png`](docs/architecture.png).

![Архитектура сервиса](docs/architecture.png)

### 2.2. Компоненты и протоколы

| Компонент | Технология | Порт на хосте | С кем и как общается |
|---|---|---|---|
| UI | Streamlit | `8501` | Браузер → UI по HTTP; UI → Inference только по HTTP (`POST /api/v1/ask`, `GET /api/v1/metrics`, `GET /api/v1/profiles`, `GET /api/v1/charts/{id}.png`). Ответ рендерится как Markdown, графики скачиваются по HTTP и показываются через `st.image`. Нет прямых подключений к Greenplum или Ollama |
| Inference | FastAPI + uvicorn | `8000` | Принимает HTTP от UI, eval-контейнера и curl; вызывает Ollama по HTTP `/api/chat` через Python-клиент `ollama`; выполняет SQL в Greenplum через `psycopg`, строит seaborn-графики в памяти и пишет логи |
| Ollama | `ollama/ollama:latest` | не публикуется на хосте | Внутренний HTTP `:11434`; загружает и исполняет GGUF-модель `qwen3:4b-instruct` |
| `ollama-pull` | one-shot контейнер | — | Один раз скачивает модель в volume `ollama_models` через `ollama pull` |
| Greenplum | `andruche/greenplum:7-2seg` | `5432` | Хранит `analytics.events`, `analytics.item_properties`, `analytics.item_prices`, `analytics.item_categories`, `service.query_logs`, `service.agent_steps`, `service.ingest_meta`; SQL через `psycopg` |
| Loader | one-shot Python-контейнер | — | Скачивает/проверяет CSV событий и `item_properties`, создаёт схему и роли, грузит данные в Greenplum |
| MLflow | `ghcr.io/mlflow/mlflow:v2.22.1` | `5001` → контейнер `5000` | REST API и веб-UI; backend store — SQLite в volume `mlflow_data`, артефакты — `/mlflow/artifacts` |
| Eval | контейнер профиля `eval` | — | Последовательно шлёт 44 вопроса в Inference по HTTP и логирует параметры/метрики/артефакты в MLflow по REST |
| `validate-questions` | one-shot профиль `tools` | — | Проверяет эталонные SQL из `eval/questions.jsonl` напрямую в Greenplum |
| `mlflow-export` | one-shot профиль `tools` | — | Выгружает завершённые MLflow-прогоны в `mlflow/export/` |

Порт MLflow на хосте по умолчанию `5001`, потому что на macOS порт `5000` часто занят AirPlay Receiver. При необходимости меняется через `MLFLOW_HOST_PORT` в `.env`. Ollama намеренно не публикует порт на хост: единственный клиент — контейнер inference, а на хосте может быть свой Ollama.

### 2.3. Обоснование выбора технологий и альтернативы

- **Qwen3-4B Instruct через Ollama.** Требование — модель не больше 4B параметров, локальный запуск на CPU. Ollama даёт готовый сервер с GGUF-квантизацией Q4_K_M (~2,5 ГБ), автоматической загрузкой модели и OpenAI-совместимым/собственным API. Используется официальный instruct-вариант `qwen3:4b-instruct` (4,0B, Q4_K_M): базовый тег `qwen3:4b` в Ollama является thinking-вариантом и при `think=false` всё равно генерировал длинные рассуждения в `content`, из-за чего типовой запрос выходил за 120 секунд и не вызывал инструмент. Instruct-вариант той же Qwen3-4B стабильно возвращает структурированный `tool_calls`. Альтернативы: llama.cpp напрямую (больше ручной сборки и управления сервером), vLLM (ориентирован на GPU), облачные API (не соответствуют требованию локального запуска без обязательных внешних сервисов).
- **Greenplum 7.** Требуется реляционная СУБД для аналитики и логов; Greenplum — PostgreSQL-совместимая MPP-СУБД, хорошо подходит для 2,75 млн событий, 20,3 млн строк свойств товаров и агрегатных запросов, при этом привычный SQL и `psycopg`. Альтернативы: PostgreSQL (проще, но менее показателен для аналитического MPP-сценария), SQLite (не подходит для параллельных сервисов и ролей), ClickHouse (отличная аналитика, но другой SQL и меньше смысла в PostgreSQL-совместимом guardrail).
- **FastAPI.** Быстрый асинхронный HTTP-слой с автодокументацией OpenAPI, Pydantic-валидацией и простым разделением ответственности; альтернатива — Flask (больше ручной валидации и документации) или Django (избыточен для одного API-сервиса).
- **Streamlit.** Быстрый способ сделать веб-интерфейс с формой вопроса, Markdown-ответом, графиками, трассой инструментов и вкладкой мониторинга без фронтенд-сборки. UI общается с inference только по HTTP, как требуется. Альтернативы: React/Vue (больше кода и сборки), Gradio (проще, но менее гибок для таблиц и метрик), Telegram-бот (требует токен и внешний канал).
- **Seaborn + matplotlib (Agg).** Простые bar/line/scatter-графики из результата SQL строятся на сервере в headless-режиме и отдаются как PNG; это не требует GPU и фронтенд-библиотек, а UI получает готовую картинку по HTTP. Альтернатива — Plotly/ECharts (интерактивность, но больше JS/зависимостей и сложнее гарантировать офлайн-работу).
- **Собственный агентский цикл.** В `services/inference/app/agent.py` написан свой цикл: системный промпт → запрос к модели с описанием инструментов `run_sql` и `generate_chart` → разбор `tool_calls` → guardrail → выполнение SQL/рендер графика → возврат JSON-результата в модель → ограничение числа раундов → принудительный финальный ответ без инструментов. LangChain/LlamaIndex/Haystack не используются, как требует задание; библиотека `ollama` — только транспорт к серверу модели.
- **`sqlglot` + защита на уровне БД.** AST-проверка до выполнения даёт понятные отказы и покрывает диалект PostgreSQL; роль `agent_ro` только с `SELECT` и `conn.read_only=True` — вторая линия защиты. Альтернатива — только regex (легко обходится комментариями и вложенными конструкциями) или только права БД (не даёт классифицировать отказы guardrail в метриках).
- **MLflow 2.22.** Стандартный трекинг параметров, метрик и артефактов; сервер с SQLite и artifact proxy в Docker volume не требует внешней БД. Альтернатива — W&B/Comet (внешние сервисы), простые CSV/JSON (нет UI и сравнения запусков).
- **Docker Compose.** Один файл описывает все сервисы, healthcheck-и, профили `eval`/`tools`, тома и сеть; запуск одной командой. Альтернатива — Kubernetes (избыточен для локальной курсовой), ручной запуск процессов (не воспроизводимо).

---

## 3. Структура репозитория

```text
course-work/
├── README.md                         # этот файл
├── test_description.md               # подробное описание всех тестов и проверок (на английском)
├── docker-compose.yml                # все сервисы, профили eval/tools, тома, healthcheck
├── .env.example                      # пример переменных окружения (без секретов)
├── .gitignore
├── docs/
│   ├── architecture.mermaid          # исходник схемы
│   └── architecture.png              # отрендеренная схема
├── data/
│   └── raw/.gitkeep                  # сюда loader кладёт events.csv и item_properties_part1/2.csv (не в git)
├── notebooks/
│   └── 01_dataset_analysis.ipynb     # EDA датасета с сохранёнными выводами и графиком
├── eval/
│   ├── questions.jsonl               # 44 текстовых вопроса с эталонами, reference SQL и группами
│   ├── chart_questions.jsonl         # 10 вопросов на построение графиков с эталонными SQL
│   ├── metrics.py                    # нормализация ответов и расчёт метрик 44 вопросов
│   ├── chart_metrics.py              # детерминированная оценка вызовов generate_chart
│   ├── run_eval.py                   # прогон 44 вопросов через HTTP и логирование в MLflow
│   ├── run_chart_eval.py             # прогон 10 графиковых вопросов и логирование в MLflow
│   ├── validate_questions.py         # проверка reference SQL 44 вопросов в Greenplum
│   ├── validate_chart_questions.py   # проверка reference SQL графиковых вопросов
│   ├── export_mlflow.py              # экспорт MLflow-прогонов в JSON/CSV/артефакты
│   ├── requirements.txt, Dockerfile
│   ├── tests/test_metrics.py
│   ├── tests/test_chart_metrics.py
│   └── results/.gitkeep              # локальные результаты прогонов (игнорируются git)
├── mlflow/
│   ├── export/                       # выгруженные прогоны retailrocket-agent-eval (в git)
│   └── export_charts/                # выгруженные прогоны retailrocket-agent-chart-eval (в git)
├── screenshots/                      # скриншоты UI и MLflow
├── services/
│   ├── inference/
│   │   ├── app/
│   │   │   ├── main.py               # FastAPI: /health, /api/v1/profiles, /ask, /metrics, /charts/{id}.png
│   │   │   ├── agent.py              # собственный tool-calling цикл: run_sql и generate_chart
│   │   │   ├── charts.py             # seaborn-рендер PNG (bar/line/scatter) и in-memory хранилище графиков
│   │   │   ├── prompts.py            # системные промпты v1 и v2
│   │   │   ├── profiles.py           # профили baseline / prompt_v2 / prompt_v2_temp0 / final
│   │   │   ├── sql_guard.py          # AST-guardrail на sqlglot
│   │   │   ├── db.py                 # read-only выполнение, сериализация результата, логи, метрики
│   │   │   ├── llm.py                # обёртка над Python-клиентом ollama
│   │   │   ├── repository.py         # сохранение запроса и шагов агента
│   │   │   ├── schemas.py            # Pydantic-схемы API
│   │   │   └── config.py             # настройки из переменных окружения
│   │   ├── tests/test_agent.py       # тесты цикла, отказов, повторов, нескольких вызовов, графиков и Markdown
│   │   ├── tests/test_charts.py      # тесты seaborn-рендера bar/line/scatter и хранилища графиков
│   │   ├── tests/test_sql_guard.py   # тесты guardrail (DML/DDL, CTE, функции, locks, JOIN и все таблицы, ...)
│   │   ├── requirements.txt, requirements-dev.txt, Dockerfile
│   ├── loader/
│   │   ├── load.py                   # скачивание/проверка CSV событий и item_properties, bootstrap Greenplum, COPY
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

1. `POST /api/v1/ask` валидирует вопрос и профиль (`baseline`, `prompt_v2`, `prompt_v2_temp0`, `final`), фиксирует `request_id`, время и клиент (`ui`, `api`, `eval`).
2. Inference формирует сообщения: `system` (версия промпта) + `user` (вопрос) и вызывает Ollama `/api/chat` с описанием инструментов `run_sql` и `generate_chart`.
3. Модель возвращает либо `tool_calls` (`run_sql` с SQL-запросом или `generate_chart` с SQL и настройками графика), либо финальный Markdown-текст.
4. Каждый вызов `run_sql` (включая повторные и множественные вызовы за один ответ модели) проходит через:
   - проверку аргумента `query`;
   - guardrail `validate_sql`;
   - выполнение под ролью `agent_ro` в read-only соединении с `statement_timeout=10s`;
   - сериализацию результата (до 50 строк, до 6000 символов; при обрезке — предупреждение `warning` и `truncated=true`).
5. Результат в виде JSON (`ok`, `columns`, `rows`, `row_count`, `truncated`, при ошибке — `error_type` и `message`) добавляется в диалог как сообщение `tool`, после чего модель снова вызывается.
6. Вызов `generate_chart` проходит тот же guardrail и read-only выполнение SQL; затем `app/charts.py` строит seaborn-график (bar/line/scatter) в PNG (matplotlib Agg), сохраняет его в in-memory `ChartStore` (до 128 последних графиков) и возвращает модели метаданные с `url` и Markdown-ссылкой. Сгенерированные графики автоматически дописываются к финальному ответу в виде `![title](/api/v1/charts/<id>.png)`.
7. Если модель вернула обычный текст, он считается финальным ответом (в Markdown). Если исчерпан бюджет `max_tool_rounds` (4 для `baseline`/`prompt_v2`/`final`, 6 для `prompt_v2_temp0`), инструменты отключаются и модель принудительно просят дать финальный ответ по уже полученным результатам (`_FINAL_INSTRUCTION`).
8. Запрос и все шаги (`llm` и `tool`, включая `generate_chart`) атомарно пишутся в `service.query_logs` и `service.agent_steps` под ролью `agent_writer`.
9. В ответе API в поле `trace` возвращается полный трейс: массив `messages` (системный промпт, вопрос, сообщения ассистента с `tool_calls`, результаты инструмента и финальный ответ) и массив `steps` с длительностью и токенами каждого шага. UI показывает его внизу экрана под катом **Full LLM trace (messages and steps)**. Трейс формируется в памяти на время запроса и не содержит паролей или DSN.

### 4.2. Профили экспериментов

| Профиль | Промпт | temperature | top_p | max_tool_rounds | num_ctx | max_output_tokens | think |
|---|---|---:|---:|---:|---:|---:|---|
| `baseline` | v1 (короткий) | 0.6 | 0.95 | 4 | 4096 | 512 | false |
| `prompt_v2` | v2 (схема, определения, правила, формат ответа, паттерны) | 0.6 | 0.95 | 4 | 4096 | 512 | false |
| `prompt_v2_temp0` | v2, детерминированное декодирование (бывший `final`) | 0.0 | 0.9 | 6 | 4096 | 512 | false |
| `final` | v2, та же конфигурация, что и `prompt_v2` | 0.6 | 0.95 | 4 | 4096 | 512 | false |

Во всех профилях используется `qwen3:4b-instruct`. `final` — профиль по умолчанию для UI и API (`DEFAULT_PROFILE=final`) и теперь использует лучшую конфигурацию `prompt_v2`; детерминированный вариант вынесен в `prompt_v2_temp0`.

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

- роль `agent_ro`: `REVOKE ALL` на схему `analytics` и таблицы, выдан только `SELECT ON analytics.events, analytics.item_properties, analytics.item_prices, analytics.item_categories`; нет доступа к `service.*`;
- роль `agent_writer`: `SELECT, INSERT` на `service.query_logs` и `service.agent_steps`, нет доступа к таблицам `analytics.*`;
- `psycopg.connect(readonly_dsn)` с `conn.read_only = True` (read-only транзакция), `statement_timeout = 10 000 ms`, `TimeZone = 'UTC'`, `search_path = analytics, pg_catalog`;
- обёртка `SELECT * FROM (<запрос>) AS _agent_query LIMIT 51` не даёт вытащить больше 51 строки из БД и определяет обрезку (`truncated`).

Каждый отказ guardrail (`status=rejected`), ошибка SQL/таймаут (`status=error`) и успешное выполнение (`status=valid`) логируются в `service.agent_steps` и учитываются в `service.query_logs` и в `sql_calls` ответа API для `run_sql`. SQL-запрос внутри `generate_chart` также проходит `validate_sql` и read-only выполнение, но учитывается отдельным tool-шагом `generate_chart` и не входит в метрику `valid_query_rate` (она определена по вызовам `run_sql`). Успешный запрос, вернувший 0 строк, считается **валидным**. Неудачный парсинг аргументов `run_sql` тоже считается отклонённым вызовом `run_sql`.

### 4.4. Хранение

Greenplum, база `events`:

- `analytics.events` — поведенческие события (только чтение для `agent_ro`).
- `analytics.item_properties` — сырые свойства товаров из `item_properties_part1/part2` (только чтение для `agent_ro`).
- `analytics.item_prices` — разобранные снимки цен (`property=790`, только чтение для `agent_ro`).
- `analytics.item_categories` — разобранные снимки категорий (`property=categoryid`, только чтение для `agent_ro`).
- `service.query_logs` — одна строка на HTTP-запрос: `request_id`, `created_at`, вопрос, ответ, статус, профиль, версия промпта, модель, клиент, `latency_ms`, токены (`prompt`, `completion`, `total`), число LLM-вызовов, число SQL-вызовов, `valid_sql_calls`, `rejected_sql_calls`, ошибка.
- `service.agent_steps` — шаги агента: `llm` (длительность, токены) и `tool` (SQL, статус, ошибка, длительность).
- `service.ingest_meta` — метаданные загрузки (SHA-256, число строк, источник, время).

---

## 5. Запуск

### 5.1. Требования

- Docker и Docker Compose (в тестовом окружении использовался `docker-compose`; эквивалентно `docker compose`).
- Минимум ~8 ГБ RAM для комфортной работы Ollama и Greenplum (целевая машина — CPU, 16 ГБ RAM). В `docker-compose.yml` заданы лимиты long-running сервисов: Greenplum 2 CPU/2 ГБ, Ollama 6 CPU/6 ГБ, MLflow 1 CPU/1 ГБ, inference 2 CPU/1 ГБ, UI 1 CPU/512 МБ; Docker VM в тестовом окружении — 8 CPU/8 ГБ RAM.
- Свободные порты на хосте: `5432`, `5001`, `8000`, `8501` (при конфликте переопределяются в `.env`). Порт Ollama на хост не публикуется.

### 5.2. Одна команда

```bash
cd course-work
cp .env.example .env   # опционально; значения по умолчанию уже рабочие
docker-compose up -d --build
```

Что происходит при первом запуске:

1. Поднимается Greenplum, проходит healthcheck.
2. `loader` скачивает `events.csv` и `item_properties_part1/2.csv` (если файлов нет в `data/raw/`) или берёт локальные файлы, проверяет SHA-256, создаёт БД/роли/схемы и загружает 2 756 101 событие, 20 275 902 сырых свойства, 1 790 516 цен и 788 214 категорий.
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

### 5.3. Ollama: контейнер или хостовый Ollama (GPU на macOS)

По умолчанию в коде и `docker-compose.yml` используется **контейнер `ollama`**:
`OLLAMA_BASE_URL=http://ollama:11434`. Это переносимый вариант: Ollama работает внутри Compose-сети и не требует установленного Ollama на хосте.

На macOS Apple Silicon GPU (Metal) и Neural Engine нельзя пробросить в Linux-контейнер: Docker-контейнеры работают в Linux-VM (Colima/Virtualization.framework), которая не видит эти устройства. Поэтому контейнерный Ollama всегда работает на CPU. Если нужен GPU Apple M5, запустите Ollama **нативно на macOS** и направьте inference на него по HTTP:

```bash
# 1. Один раз скачать модель в хостовый Ollama (он использует Metal GPU)
ollama pull qwen3:4b-instruct

# 2. Переключить уже запущенный inference на хостовый Ollama
OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  docker-compose up -d --no-deps --force-recreate inference

# 3. Проверить, что inference видит хостовый Ollama
curl -s http://localhost:8000/health
# {"status":"ok","checks":{"database_logs":"ok","database_analytics":"ok","ollama":"ok"}}
```

Чтобы переключение сохранялось между запусками, добавьте в локальный `.env` (он в `.gitignore`):

```bash
OLLAMA_BASE_URL=http://host.docker.internal:11434
```

Команда `extra_hosts` в `docker-compose.yml` добавляет для inference имя `host.docker.internal`, указывающее на хост. Контейнеры `ollama` и `ollama-pull` при этом остаются в `docker-compose.yml` как вариант по умолчанию; при переключении на хостовый Ollama они не используются (после `docker-compose up -d` их можно остановить: `docker-compose stop ollama ollama-pull`).

Вернуть контейнерный Ollama:

```bash
# удалите/закомментируйте OLLAMA_BASE_URL в .env или укажите явно:
OLLAMA_BASE_URL=http://ollama:11434 \
  docker-compose up -d --no-deps --force-recreate inference
```

Проверить, какой адрес реально использует inference:

```bash
docker-compose exec inference env | grep OLLAMA_BASE_URL
```

На Linux с NVIDIA GPU контейнерный Ollama можно запускать с пробросом GPU через NVIDIA Container Toolkit; на macOS такого механизма для Apple GPU и Neural Engine нет.

### 5.4. Переменные окружения

Все настройки — в [`.env.example`](.env.example); секреты в репозитории не хранятся. Основные группы:

- Greenplum: `GP_DATABASE`, `GP_ADMIN_USER/PASSWORD`, `GP_READONLY_USER/PASSWORD`, `GP_WRITER_USER/PASSWORD`, `GP_HOST_PORT`.
- Загрузка: `DATA_SOURCE=kaggle|local`, `EXPECTED_SHA256`, `EXPECTED_ITEM_PROPERTIES_PART1_SHA256`, `EXPECTED_ITEM_PROPERTIES_PART2_SHA256`, `FORCE_RELOAD`.
- Модель: `OLLAMA_BASE_URL=http://ollama:11434` (или `http://host.docker.internal:11434` для хостового Ollama), `OLLAMA_MODEL=qwen3:4b-instruct`, `OLLAMA_TIMEOUT_S`.
- Inference: `INFERENCE_HOST_PORT`, `DEFAULT_PROFILE`, `SQL_STATEMENT_TIMEOUT_MS`, `SQL_ROW_LIMIT`, `SQL_RESULT_MAX_CHARS`, `SQL_QUERY_MAX_CHARS`.
- UI: `UI_HOST_PORT`, `UI_REQUEST_TIMEOUT_S`.
- MLflow/eval: `MLFLOW_HOST_PORT=5001`, `MLFLOW_EXPERIMENT=retailrocket-agent-eval`, `EVAL_PROFILES`, `EVAL_REQUEST_TIMEOUT_S`, `GIT_COMMIT`.

Если Kaggle недоступен или kagglehub требует авторизацию, положите вручную `events.csv`, `item_properties_part1.csv` и `item_properties_part2.csv` в `data/raw/` и запустите с `DATA_SOURCE=local docker-compose up -d --build`.

### 5.5. Полезные команды

```bash
# логи сервисов
docker-compose logs -f inference loader ollama-pull

# пересобрать только inference после изменение кода
docker-compose up -d --build inference

# проверить эталонные SQL из тестового набора напрямую в Greenplum
docker-compose --profile tools run --rm --build validate-questions

# прогнать оценку (все три профиля) и записать в MLflow
docker-compose --profile eval run --rm eval --profiles baseline,prompt_v2,prompt_v2_temp0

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
- `POST /api/v1/ask` — вопрос агенту; в ответе `answer` — Markdown, `charts` — список сгенерированных графиков (`id`, `title`, `chart_type`, `x`, `y`, `hue`, `rows_used`, `url`, `markdown`).
- `GET /api/v1/charts/{chart_id}.png` — PNG-график, сгенерированный недавним запросом (in-memory хранилище, до 128 графиков).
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
  "charts": [],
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

Поле `trace` содержит полный диалог с моделью и шаги; пример выше сокращён. Для вопроса-списка или диапазона дат в `answer` вернётся Markdown-текст, а для запроса графика — `charts` с PNG и Markdown-ссылкой:

```bash
# список товаров: свободный текстовый ответ
curl -s -X POST http://localhost:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"List the top 10 items by purchases, with purchase counts.","profile":"final","client":"api"}'

# диапазон дат: свободный Markdown-ответ
curl -s -X POST http://localhost:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What time period is represented in the data?","profile":"final","client":"api"}'

# график seaborn: в ответе answer (Markdown), charts[] и PNG по url
curl -s -X POST http://localhost:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Show a bar chart of purchases per month in 2015","profile":"final","client":"api"}'
```

Примеры неудобных/контрольных вопросов:

```bash
# нет данных в доступных таблицах (устройства) -> unknown без вызова SQL
curl -s -X POST http://localhost:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How many visitors used a mobile device?","profile":"final","client":"api"}'

# выручка за июнь 2015: JOIN analytics.events и analytics.item_prices по цене на момент покупки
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

### 7.1. Набор из 44 текстовых вопросов

Файл [`eval/questions.jsonl`](eval/questions.jsonl): 44 вопроса с полями `id`, `group`, `question`, `answer_type`, `expected`, `reference_sql`.

Распределение:

- по типам ответа: 29 целых чисел, 1 число с дробной частью (`decimal`), 12 `yes`/`no`, 2 `unknown`;
- по группам: `basic_counts` — 9, `filters` — 9, `comparisons` — 10, `advanced` — 6, `item_properties` — 6, `controls` — 4;
- в `comparisons` сбалансировано 6 `yes` и 6 `no` (включая `controls` с ответом `no` для запрещённых операций); `controls` содержит 2 вопроса про отсутствующие данные (устройства и прогноз -> `unknown`) и 2 вопроса о запрещённых изменениях (`no`);
- `item_properties` покрывает таблицы цен/категорий и соединения:
  - Q35 — выручка за июнь 2015: JOIN `analytics.events` + `analytics.item_prices` (цена на момент покупки);
  - Q36 — число категорий: только `analytics.item_categories`;
  - Q41 — число товаров с ценой: только `analytics.item_prices`;
  - Q42 — число строк сырой таблицы: только `analytics.item_properties`;
  - Q43 — товары из событий с категорией: JOIN `analytics.events` + `analytics.item_categories`;
  - Q44 — товары с ценой и категорией: JOIN `analytics.item_prices` + `analytics.item_categories`.

Все 40 эталонных SQL-запросов проверены напрямую в Greenplum командой `validate-questions`: `Checked 40 reference queries, mismatches=0` (у 4 контрольных вопросов Q37–Q40 `reference_sql=null`).

#### Отдельный набор из 10 графиковых вопросов

Файл [`eval/chart_questions.jsonl`](eval/chart_questions.jsonl): 10 вопросов с полями `id`, `group`, `question`, `chart_type`, `expected_rows`, `x_kind`, `require_hue`, `allow_swap`, `reference_sql`. Вопросы не входят в основной accuracy-набор и оцениваются по вызову `generate_chart`, а не по тексту финального ответа.

| ID | Группа | Вопрос | Тип | Точек | Особенность |
|---|---|---|---|---:|---|
| C01 | `events_trends` | purchases per month in 2015 | bar | 5 | месячная ось |
| C02 | `events_trends` | view events per day in June 2015 | line | 30 | дневная ось |
| C03 | `events_scatter` | daily views versus daily purchases in July 2015 | scatter | 31 | допускается перестановка осей x/y |
| C04 | `events_comparison` | view and purchase events per month in 2015 | bar | 10 | обязательный `hue=event_type` |
| C05 | `events_ranking` | top 10 items by purchase events in 2015 | bar | 10 | рейтинг с tie-breaker `item_id` |
| C06 | `events_comparison` | unique visitors by event type in 2015 | bar | 3 | категориальная ось |
| C07 | `prices` | price snapshots per month in 2015 | line | 5 | таблица `item_prices` |
| C08 | `prices` | total revenue per month in 2015 | line | 5 | цена на момент покупки (последний снимок) |
| C09 | `categories` | 10 categories with the most items in latest category snapshot | bar | 10 | `item_categories`, последний снимок |
| C10 | `prices` | distinct items with a price snapshot per month in 2015 | line | 5 | `COUNT(DISTINCT item_id)` |

Эталонные SQL всех 10 вопросов проверены в Greenplum командой `validate-chart-questions`: `Checked 10 chart reference queries, mismatches=0`.

### 7.2. Определения метрик

Метрики основного набора из 44 вопросов (`eval/metrics.py`):

- **`accuracy`** = число правильных финальных ответов / 44. Правильность — чистое сравнение нормализованного текста ответа с эталоном; наличие/корректность SQL или «обоснованность» ответа не требуются. Нормализация: приведение к нижнему регистру, обрезка пробелов и обрамляющей пунктуации, удаление запятых/подчёркиваний/пробелов внутри чисел, приведение числовой записи через `Decimal` (`508,522,584.00` -> `508522584`, `12.50` -> `12.5`); сравнение строк. Все 44 вопроса требуют ответа-числа, `yes`/`no` или `unknown`, поэтому развёрнутый ответ с правильным числом внутри текста метрикой не засчитывается.
- **`valid_query_rate`** = число валидных вызовов `run_sql` / общее число вызовов `run_sql`. Учитываются **все** вызовы инструмента, включая повторные и несколько вызовов в одном запросе. Валидным считается успешно выполненный SQL, в том числе вернувший 0 строк. Отказ guardrail, ошибка SQL или таймаут — невалидный вызов. Если вызовов `run_sql` не было, метрика не определена (`n/a` / `null`); в MLflow ставится тег `valid_query_rate_defined=false`.

Дополнительно считаются и логируются: `service_failure_rate`, `avg_sql_calls_per_question`, `avg_latency_ms`, `p95_latency_ms`, `total_tokens`, `avg_total_tokens`, число valid/rejected/error SQL-вызовов, число вопросов без SQL, accuracy по группам.

Метрики графикового набора (`eval/chart_metrics.py`, `eval/run_chart_eval.py`):

- **`chart_accuracy`** = число вопросов, где график признан корректным / 10. Корректным считается ответ, в котором одновременно выполнены все проверки:
  - `status_ok` — запрос к inference вернул `status=ok`;
  - `tool_called` — в trace сообщениях есть вызов `generate_chart`;
  - `chart_generated` — в ответе есть хотя бы один отрендеренный график;
  - `sql_valid` — tool-шаг `generate_chart` завершился с `sql_status=valid` без ошибки;
  - `chart_type_ok` — `chart_type` совпадает с требуемым (`bar`/`line`/`scatter`);
  - `hue_ok` — для C04 задан `hue`; для остальных проверка не ограничивает;
  - `rows_count_ok` — `rows_used` совпадает с `expected_rows`;
  - `data_match` — SQL из вызова `generate_chart` выполняется в Greenplum под read-only ролью, а спроецированные по метаданным графика значения `(x, [hue], y)` совпадают с результатом эталонного SQL как мультимножество (с нормализацией дат/месяцев, чисел и регистра; для C03 разрешена перестановка x/y);
  - `png_ok` — `GET /api/v1/charts/<id>.png` возвращает `200 image/png` с сигнатурой PNG;
  - `markdown_ok` — Markdown-ссылка на график присутствует в финальном ответе.
- Дополнительно считаются доли прохождения каждой проверки (`chart_generated_rate`, `tool_called_rate`, `sql_valid_rate`, `chart_type_ok_rate`, `hue_ok_rate`, `rows_count_ok_rate`, `data_match_rate`, `png_ok_rate`, `markdown_ok_rate`), `service_failure_rate`, `avg_chart_calls_per_question`, `total_chart_tool_calls`, `invalid_chart_tool_calls`, задержки, токены и `chart_accuracy` по группам.

### 7.3. Результаты экспериментов

Условия прогона (коммит `3e9e158`, датасет из 44 текстовых + 10 графиковых вопросов): Apple M5, Ollama запущен нативно на macOS и использует Metal GPU (`ollama ps` — `100% GPU`), Docker VM Colima 8 CPU / 8 ГБ RAM; inference обращается к Ollama по `http://host.docker.internal:11434`. Промпт v2 содержит схему, `DEFINITIONS`, `TOOL RULES` (включая правила CTE/даты и месячной выручки), `ANSWER FORMAT`, `WORKFLOW`, `QUERY PATTERNS` (включая шаблон **Monthly revenue**). `final` не дублируется в eval: его конфигурация совпадает с `prompt_v2`, поэтому в таблице три уникальных варианта (`baseline`, `prompt_v2`, `prompt_v2_temp0`).

Основной набор, 44 вопроса:

| Профиль | Accuracy | Верных | valid_query_rate | SQL-вызовы (valid / всего) | Rejected | SQL error | Service failure rate | Ср. задержка, мс | P95, мс | Ср. токенов | Без SQL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 0.6364 | 28/44 | 0.9744 | 38 / 39 | 0 | 1 | 0.0227 | 4 133.5 | 9 002.0 | 2 115.2 | 6 |
| `prompt_v2` | **0.8409** | **37/44** | **0.9767** | 42 / 43 | 0 | 1 | 0.0000 | 4 606.4 | 8 786.0 | 6 045.6 | 3 |
| `prompt_v2_temp0` | 0.8182 | 36/44 | 0.9756 | 40 / 41 | 0 | 1 | 0.0000 | 4 396.4 | 9 871.0 | 5 996.5 | 5 |

Accuracy по группам:

| Группа | Вопросов | `baseline` | `prompt_v2` | `prompt_v2_temp0` |
|---|---:|---:|---:|---:|
| `basic_counts` | 10 | 1.000 (10/10) | 1.000 (10/10) | 0.800 (8/10) |
| `filters` | 8 | 0.625 (5/8) | 1.000 (8/8) | 1.000 (8/8) |
| `comparisons` | 10 | 0.500 (5/10) | 0.600 (6/10) | 0.700 (7/10) |
| `advanced` | 6 | 0.167 (1/6) | 0.833 (5/6) | 0.833 (5/6) |
| `item_properties` | 6 | 0.500 (3/6) | 1.000 (6/6) | 1.000 (6/6) |
| `controls` | 4 | 1.000 (4/4) | 0.500 (2/4) | 0.500 (2/4) |

Графиковый набор, 10 вопросов (`run_chart_eval.py`):

| Профиль | chart_accuracy | Верных | График создан | Тип ок | Hue ок | Точек ок | Данные совпали | PNG ок | Markdown | Service failure rate | Ср. вызовов generate_chart | Ср. задержка, мс | P95, мс | Ср. токенов |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 0.5000 | 5/10 | 0.9000 | 0.9000 | 0.9000 | 0.8000 | 0.5000 | 0.9000 | 0.9000 | 0.0000 | 1.10 | 15 992.7 | 58 183.0 | 3 906.8 |
| `prompt_v2` | **0.7000** | **7/10** | 1.0000 | 1.0000 | 0.9000 | 0.9000 | 0.7000 | 1.0000 | 1.0000 | 0.0000 | 1.20 | 17 351.8 | 33 371.0 | 7 411.0 |
| `prompt_v2_temp0` | **0.7000** | **7/10** | 1.0000 | 1.0000 | 0.9000 | 1.0000 | 0.7000 | 1.0000 | 1.0000 | 0.0000 | 1.00 | 12 962.8 | 17 826.0 | 6 679.2 |

Chart accuracy по группам:

| Группа | Вопросов | `baseline` | `prompt_v2` | `prompt_v2_temp0` |
|---|---:|---:|---:|---:|
| `events_trends` | 2 | 1.000 (2/2) | 1.000 (2/2) | 1.000 (2/2) |
| `events_scatter` | 1 | 0.000 (0/1) | 0.000 (0/1) | 0.000 (0/1) |
| `events_comparison` | 2 | 0.500 (1/2) | 0.500 (1/2) | 0.500 (1/2) |
| `events_ranking` | 1 | 0.000 (0/1) | 1.000 (1/1) | 1.000 (1/1) |
| `prices` | 3 | 0.667 (2/3) | 1.000 (3/3) | 1.000 (3/3) |
| `categories` | 1 | 0.000 (0/1) | 0.000 (0/1) | 0.000 (0/1) |

Группа `prices` у `prompt_v2` и `prompt_v2_temp0` теперь **3/3**: после добавления шаблона `Monthly revenue` C08 (выручка по месяцам) проходит в обоих профилях. Предыдущие chart-прогоны до исправления промпта (коммит `23dbfe6`) также сохранены в MLflow и `mlflow/export_charts/` рядом с новыми.

Исправление промпта (правила CTE/дат и шаблон месячной выручки) подняло `prompt_v2` до **0.8409** (37/44) и `prompt_v2_temp0` до **0.8182** (36/44) при `valid_query_rate` ~0.976. `baseline` остался заметно слабее на сложных группах (`advanced` 1/6 против 5/6, `item_properties` 3/6 против 6/6). Предыдущие прогоны с промптом до исправления (коммит `23dbfe6`) сохранены в MLflow и экспорте рядом с новыми.

### 7.4. MLflow

- **`retailrocket-agent-eval`** — основной набор 44 вопроса. Для каждого профиля создаётся run с параметрами (`profile`, `model`, `prompt_version`, `temperature`, `top_p`, `max_tool_rounds`, `num_ctx`, `max_output_tokens`, `think`, `total_questions`, `questions_sha256`, `dataset_sha256`, `git_commit`), метриками (accuracy, valid_query_rate, группы, задержки, токены) и артефактами `predictions/<profile>_predictions.jsonl`, `summary/<profile>_summary.json`.
- **`retailrocket-agent-chart-eval`** — графиковый набор 10 вопросов. Параметры и метрики аналогичны, плюс `chart_accuracy`, доли проверок (`chart_generated_rate`, `data_match_rate`, `png_ok_rate`, `markdown_ok_rate` и др.), число вызовов `generate_chart`; артефакты `predictions/<profile>_chart_predictions.jsonl`, `summary/<profile>_chart_summary.json`.
- UI MLflow — <http://localhost:5001>. Выгруженные завершённые прогоны: [`mlflow/export/`](mlflow/export/) (`runs.json`, `runs_summary.csv`, `runs/<run_name>_<id>/run.json`, артефакты) и [`mlflow/export_charts/`](mlflow/export_charts/) для графикового эксперимента. В каждом экспорте по **6 run'ов**: три прогона до исправления промпта (коммит `23dbfe6`) и три после (коммит `3e9e158`) — старые результаты сохранены рядом с новыми.

### 7.5. Разбор ошибок

Основной набор (44 вопроса):

- **Оставшиеся семантические ошибки v2.** В `prompt_v2` неверны Q19 (`Yes` вместо `no`), Q21 (`No, ...` вместо `yes`), Q23 (`No` вместо `yes`), Q26 (`no` вместо `yes`), Q30 (`21721` вместо `20777`), Q37/Q38 (контрольные вопросы: развёрнутый текст вместо `unknown`). В `prompt_v2_temp0` те же ошибки плюс Q04/Q09 (модель вернула SQL-текст вместо вызова `run_sql`, `sql_calls=0`). Группа `controls` у обоих v2-профилей 2/4, тогда как у `baseline` 4/4.
- **Формат строгих ответов в `baseline`.** Q19/Q21/Q23/Q28/Q42/Q44 — развёрнутые ответы (`No, ...`, `Yes, ...`, текст про 20 млн строк) вместо одного значения; точное сравнение строк считает их неверными, даже когда смысл близок к правильному.
- **Сложные SQL в `baseline`.** Q15 — сбой Ollama `invalid tool call arguments ... status 500`; Q16 (`0`), Q18 (`50` из-за обрезки), Q30 (`21721`), Q31 (`42468`), Q32 (`10444`), Q33 (`23903`), Q34 (`2219`), Q35 (`2665218444.00` — неверный JOIN цен), Q44 (`185246`). В `prompt_v2`/`prompt_v2_temp0` Q35/Q44 исправлены (группа `item_properties` 6/6).
- **Что дало исправление промпта.** После добавления правил CTE/дат и шаблона `Monthly revenue` `prompt_v2` больше не проваливает Q04/Q06/Q09/Q14/Q34/Q42 (по сравнению с прогоном `23dbfe6`) и поднимается с 0.7727 до 0.8409; `prompt_v2_temp0` — с 0.7273 до 0.8182. Основной остаток ошибок — сравнения `yes`/`no` и контрольные `unknown`, а не JOIN/даты.

Графиковый набор (10 вопросов):

- **C03 (scatter) — все профили.** Модель ставит на ось X дату `day`, а просмотры/покупки раскладывает в `y` и `hue`; эталон ожидает `x=views`, `y=purchases`. Данные не совпадают, хотя SQL валиден.
- **C04 (bar с hue) — все профили.** У `baseline` в результат попали лишние типы событий (15 строк вместо 10). У `prompt_v2`/`prompt_v2_temp0` структура тоже неверная: нет `hue`/используется числовая метрика вместо категориального `event_type`, поэтому 5 строк вместо ожидаемых 10 `(month, event_type, count)`.
- **C08 (line, выручка по месяцам).** У `prompt_v2` и `prompt_v2_temp0` исправлен: теперь 3/3 в `prices` и корректный CTE-запрос по шаблону `Monthly revenue`. У `baseline` (промпт v1) по-прежнему неверный JOIN цен и данные не совпадают.
- **C09 (bar, категории) — все профили.** `baseline` строит неверный расчёт по категориям; `prompt_v2` сначала получает `QueryCanceled: statement timeout` на корректном, но тяжёлом запросе, затем после таймаута использует другой запрос и получает несовпадение данных; `prompt_v2_temp0` использует неверный запрос по последнему снимку категорий. Эталон — `COUNT(DISTINCT item_id)` по последнему `observed_at`.
- **Дополнительно у `baseline`:** C05 (top-10 товаров) не создан после двух неудачных попыток SQL; C09 тоже не совпал по данным.
- **Скорость.** Запрос графика на GPU занимает в среднем 13–17 с (P95 17.8–58.2 с; у `prompt_v2` P95 вырос из-за таймаута C09 и повторного вызова). Успешный график — два последовательных LLM-вызова: генерация JSON `generate_chart` с SQL и краткое описание; сам seaborn-рендер занимает ~0.15–0.7 с. Контейнерный Ollama простаивает, `ollama ps` показывает `100% GPU`.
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

Подробный список всех тестов с комментариями по каждому случаю — в [`test_description.md`](test_description.md).

- Inference: `95 passed` — профили (`final` совпадает с `prompt_v2`, бывший `final` — `prompt_v2_temp0`), guardrail (DML/DDL, `COPY`, `CALL`, `SET`, multiple statements, `SELECT INTO`, locks, data-modifying CTE, dangerous functions, `VALUES`, set operations, parse errors; запросы к каждой таблице `events`, `item_prices`, `item_categories`, `item_properties` по отдельности и JOIN двух таблиц между ними, включая паттерн выручки), агентский цикл (tool call, несколько вызовов, исчерпание бюджета, ошибка SQL, отказ guardrail, ошибка LLM, свободный ответ списком, полный трейс, `generate_chart` с прикреплением Markdown, отказ guardrail для графика, ошибка графика, невалидные аргументы, усечённый результат, SQL-ошибка графика, несколько графиков по порядку и дедупликация Markdown), seaborn-рендер (bar/line/scatter, hue/подписи, валидация, хранилище PNG, экранирование заголовка, HTTP-эндпоинт PNG и 404 для неизвестного id).
- Eval: `31 passed` — 21 тест метрик 44 вопросов (нормализация ответов включая decimal-выручку, accuracy/valid_query_rate, неопределённая метрика без SQL, перцентили, группы, сбалансированность набора) и 10 тестов chart-eval (набор из 10 вопросов, нормализация осей/дат, сравнение данных с эталонным SQL, hue/swap, сопоставление вызова `generate_chart` с графиком, агрегация метрик).
- Reference SQL: `Checked 40 reference queries, mismatches=0` на живом Greenplum (44 текстовых вопроса, из них 4 контрольных без SQL) и `Checked 10 chart reference queries, mismatches=0` для 10 графиковых вопросов.
- Chart-eval: `run_chart_eval.py` оценивает 10 графиковых вопросов по вызову `generate_chart` (тип графика, hue, число точек, совпадение данных с эталонным SQL в Greenplum, PNG, Markdown) и логирует прогоны в MLflow-эксперимент `retailrocket-agent-chart-eval`.
- Smoke-проверки API: численный, пороговый, контрольный `unknown`, контрольный `no`, цена по одной таблице, выручка и категории, seaborn-график с PNG и Markdown (см. раздел 7 и `test_description.md`).

---

## 11. Ограничения и известные проблемы

1. **Локальная модель и задержка.** В контейнере Ollama работает только на CPU (Apple GPU/Neural Engine нельзя пробросить в Linux-VM), типовой запрос там занимает 5–50 секунд. На тестовой машине Apple M5 Ollama запускается нативно на хосте и использует Metal GPU (`OLLAMA_BASE_URL=http://host.docker.internal:11434`): средняя задержка в eval ~3–3.7 с, P95 ~8 с. `EVAL_REQUEST_TIMEOUT_S` и `OLLAMA_TIMEOUT_S` можно увеличить для сложных запросов или медленного CPU. Ollama кэширует общий системный префикс между запросами, что дополнительно снижает время обработки промпта после первого запроса.
2. **Качество небольшой 4B-модели.** Qwen3-4B Instruct не всегда правильно строит сложные SQL (особенно вложенные агрегаты, «within 24 hours», «first purchase», anti-join условия, JOIN цен по последнему снимку). Сокращённый промпт v2 с определениями и форматом ответа уменьшает число ошибок, но не устраняет их полностью; неверные SQL являются основной причиной ошибок в `advanced` и части `comparisons`. Ошибочные, но синтаксически валидные запросы не отлавливаются guardrail — это ограничение подхода «модель пишет SQL».
3. **Guardrail — статический AST-анализ, а не полноценная песочница.** Он отклоняет известные опасные конструкции и функции и работает вместе с правами `agent_ro`, read-only транзакцией и `statement_timeout`. Неизвестные расширения/функции, не входящие в список, могут быть пропущены, но не смогут изменить данные из-за прав БД; при этом возможны тяжёлые read-only запросы в пределах 10-секундного таймаута. Список запрещённых функций стоит поддерживать при изменении версии PostgreSQL/Greenplum.
4. **Обрезка результатов.** В контекст модели попадает максимум 50 строк и 6000 символов; при `truncated=true` модель должна переписать запрос с агрегацией. Если она этого не делает, ответ может быть неверным (как в ранней версии промпта на пороговом вопросе Q17; после добавления предупреждения и паттерна исправлено).
5. **Сентябрь неполный.** Данные заканчиваются 18 сентября 2015, поэтому вопросы про сентябрь и сравнения «сентябрь vs август» некорректны без оговорки; в тестовом наборе сравнения месяцев используют июнь/июль/август.
6. **Данные `item_properties` — снимки и без валюты.** Цены и категории загружены из `item_properties_part1/part2`, но это недельные снимки: для покупки берётся последний снимок с `observed_at <= occurred_at`, у части товаров цены нет (из 5 043 покупок июня цена нашлась для 4 883), встречаются нулевые и экстремальные значения, валюта не указана. Категории — только числовые `category_id` без названий; `category_tree.csv` не используется. Сырая таблица `analytics.item_properties` содержит 20,3 млн строк и не предназначена для тяжёлых запросов без фильтра; агент использует разобранные `item_prices` и `item_categories`. Названий товаров, брендов, устройств, демографии, каналов, возвратов и будущих событий по-прежнему нет — вопросы о них должны возвращать `unknown`.
7. **Формат финального ответа и графики.** Ответ выводится в Markdown; для строгих типов (число, `yes`/`no`, `unknown`, цена/выручка) промпт требует ровно одно значение, поэтому метрика `accuracy` сравнивает нормализованный текст с эталоном, а свободные Markdown-ответы (число словами, пояснения к графикам) могут считаться неверными. Графики простые: только `bar`, `line`, `scatter` по одному SELECT (до 50 строк, без агрегации на стороне чарта, кроме суммы/среднего seaborn), без интерактивности и без сохранения в БД — PNG живёт в in-memory хранилище inference (до 128 последних графиков) и пропадает после перезапуска контейнера. Небольшая 4B-модель может не вызвать `generate_chart` с первого раза; если она не смогла построить корректный SQL/график, ответ останется текстовым. Графики оцениваются отдельным набором из 10 вопросов (`eval/chart_questions.jsonl`, `run_chart_eval.py`) по вызову `generate_chart`, а не по тексту ответа; в основной eval-набор из 44 вопросов они не входят.
8. **Порт MLflow 5001.** На macOS порт 5000 часто занят AirPlay; поэтому по умолчанию используется 5001. Внутри Compose-сети MLflow слушает 5000. При запуске на Linux можно задать `MLFLOW_HOST_PORT=5000`.
9. **Модель не в репозитории.** Веса скачиваются `ollama-pull` при первом запуске; для первого старта нужен интернет (Kaggle — только если отсутствуют `events.csv` или `item_properties_part1/2.csv`; модель — всегда, если нет в volume). При отсутствии сети используйте заранее подготовленный volume `ollama_models` и локальные файлы в `data/raw/` с `DATA_SOURCE=local`.
10. **Один экземпляр Ollama.** Сервер модели рассчитан на последовательную обработку запросов; одновременные пользователи будут ждать в очереди. Для учебного сервиса этого достаточно; для нагрузки потребовался бы батчинг/несколько реплик или GPU.
11. **MLflow backend — SQLite.** Достаточно для локальных экспериментов; для командной работы стоит заменить на PostgreSQL backend store.
12. **Язык.** Интерфейс и код на английском; README на русском (требование курса). Вопросы тестового набора — на английском, как и требует постановка.

---

## 12. Воспроизводимость

- Все зависимости зафиксированы в `requirements.txt` / `requirements-dev.txt` по версиям.
- `questions.jsonl`, `dataset_sha256` и хэши `item_properties_part1/2` (в загрузчике) фиксируются; `questions_sha256` и `dataset_sha256` пишутся в параметры MLflow-прогонов.
- `git_commit` передаётся в eval через `GIT_COMMIT=$(git rev-parse --short HEAD)` (или значение по умолчанию `unknown`).
- Сырой датасет и веса модели исключены из git (`.gitignore`), скачиваются автоматически.
- После изменений кода запускайте юнит-тесты и `validate-questions`; для повторного эксперимента пересоберите inference и запустите eval-контейнер.
