# Test Suite Description

This document lists every automated and integration check in the project, explains what each test verifies, and notes how the pieces fit together. All test code lives in the repository and runs without cloud services.

## Quick reference

| Suite | Location | Command | Collected tests |
|---|---|---|---:|
| Inference unit tests | `services/inference/tests/` | `cd services/inference && uv run --python 3.12 --with-requirements requirements-dev.txt pytest -q tests` | 95 |
| Evaluation metrics unit tests | `eval/tests/` | `cd eval && uv run --python 3.12 --with-requirements requirements.txt pytest -q tests` | 31 |
| Reference SQL against Greenplum | `eval/validate_questions.py` + `validate_chart_questions.py` | `docker-compose --profile tools run --rm --build validate-questions` / `validate-chart-questions` | 40 SQL + 4 control questions; 10 chart queries |
| API/UI smoke checks | manual `curl` / Streamlit | see section 5 below | 9 scenarios |

Unit tests use no network, no Ollama, and no live database: database results and LLM replies are replaced with fakes. The tests that execute real SQL against Greenplum are `validate-questions` and `validate-chart-questions`; end-to-end behaviour is checked by the smoke scenarios and evaluation runs.

---

## 1. Inference unit tests (`services/inference/tests/`)

`conftest.py` adds `services/inference` to `sys.path`, so the tests can import the `app` package when pytest is invoked from the service directory or repository root.

### 1.1. SQL guardrail — `test_sql_guard.py`

The guardrail (`app/sql_guard.py`) parses SQL with `sqlglot` and allows only a single read-only `SELECT` / `WITH ... SELECT` / set operation. Every test below verifies either that safe SQL passes (`validate_sql` returns without error) or that unsafe SQL raises `SqlGuardError`.

#### `test_allows_read_only_selects` (18 parametrized cases)

Safe queries that must be accepted. The cases cover every supported data table, both single-table and multi-table joins, and standard read-only SQL constructs:

| Case | Comment |
|---|---|
| `SELECT COUNT(*) FROM analytics.events` | Basic aggregate on the events table. |
| `SELECT event_type, COUNT(*) FROM analytics.events GROUP BY event_type` | Grouping over the events table. |
| `WITH totals AS (...) SELECT MAX(n) FROM totals` | Read-only CTE with aggregation. |
| `SELECT * FROM analytics.events WHERE occurred_at >= ... AND occurred_at < ...` | Date-range filter with string timestamp literals. |
| `SELECT CASE WHEN COUNT(*) > 0 THEN 'yes' ELSE 'no' END ...` | `CASE` expression used for yes/no answers. |
| `SELECT COUNT(*) FILTER (WHERE event_type = 'transaction') ...` | PostgreSQL aggregate `FILTER` clause. |
| `SELECT * FROM analytics.events ORDER BY occurred_at DESC LIMIT 10` | Ordering and row limit. |
| `SELECT 'DELETE FROM analytics.events' AS harmless_text` | DML keyword inside a string literal must not trigger rejection. |
| `SELECT /* DELETE is only a comment */ COUNT(*) ...` | DML keyword inside a comment must not trigger rejection. |
| `SELECT ... UNION ALL SELECT ...` | Read-only set operation over two `SELECT`s. |
| `SELECT 1 INTERSECT SELECT 2` | `INTERSECT` is an allowed query root. |
| `SELECT 1 EXCEPT SELECT 2` | `EXCEPT` is an allowed query root. |
| `SELECT price FROM analytics.item_prices WHERE item_id = ... AND observed_at <= ... ORDER BY observed_at DESC LIMIT 1` | Single-table lookup of the latest applicable price; `item_prices` is used alone. |
| `SELECT COUNT(DISTINCT category_id) FROM analytics.item_categories` | Single-table aggregate on `item_categories`. |
| `SELECT COUNT(*) FROM analytics.item_properties` | Single-table count on the raw `item_properties` table. |
| `SELECT COUNT(*) FROM analytics.events AS e JOIN analytics.item_prices AS p ON p.item_id = e.item_id` | Two-table join `events` + `item_prices`. |
| `SELECT COUNT(DISTINCT e.item_id) FROM analytics.events AS e JOIN analytics.item_categories AS c ON c.item_id = e.item_id` | Two-table join `events` + `item_categories`. |
| `SELECT COUNT(DISTINCT p.item_id) FROM analytics.item_prices AS p JOIN analytics.item_categories AS c ON c.item_id = p.item_id` | Two-table join `item_prices` + `item_categories`. |

`test_allows_efficient_revenue_join_query` is a separate test that mirrors the recommended June 2015 revenue pattern: a `WITH` CTE that groups purchases from `analytics.events`, finds `MAX(observed_at)` per item/time by joining `analytics.item_prices`, then joins back to `item_prices` to sum `price * purchase_count`. It checks that the full multi-CTE join survives the guardrail and keeps both table names in the normalized SQL.

#### `test_rejects_data_modification_and_ddl` (20 parametrized cases)

Every statement that changes data, schema, privileges, sessions, or defaults must raise `SqlGuardError`:

- DML/DDL on `analytics.events`: `DELETE`, `INSERT`, `UPDATE`, `MERGE`, `DROP TABLE`, `ALTER TABLE`, `TRUNCATE`, `CREATE TABLE ... AS SELECT`.
- Bulk/admin commands: `COPY ... TO`, `GRANT`, `REVOKE`, `CALL`, `DO $$ ... $$`.
- Session/transaction controls: `SET statement_timeout = 0`, `BEGIN`, `COMMIT`.
- New analytics tables: `UPDATE analytics.item_prices`, `DELETE FROM analytics.item_categories`, `DROP TABLE analytics.item_properties`, `INSERT INTO analytics.item_properties`. These ensure the new `item_properties` family is protected by the same rules as `events`.

#### `test_rejects_bypass_attempts_and_non_select_roots` (23 parametrized cases)

Attempts to smuggle writes, side effects, or non-`SELECT` queries past the guardrail:

- Multiple statements: `SELECT 1; SELECT 2`, `SELECT 1; DELETE ...`.
- Data-modifying CTEs: `WITH deleted AS (DELETE ... RETURNING *) SELECT ...`, `WITH changed AS (UPDATE ... RETURNING *) SELECT ...`.
- `SELECT ... INTO` (creates a table) and set-operation variants with `INTO`.
- Row locks: `SELECT ... FOR UPDATE`, `SELECT ... FOR SHARE`.
- Dangerous functions: `pg_sleep`, `pg_read_file`, `lo_import`, `dblink`, `nextval`, `set_config`, `pg_ls_dir`.
- Non-`SELECT` roots and metadata commands: `EXPLAIN SELECT ...`, `EXPLAIN ANALYZE DELETE ...`, `SHOW data_directory`, `VALUES (1)`, `TABLE analytics.events`.
- `UNION` branches that are not plain `SELECT`s: `SELECT 1 UNION VALUES (2)`.

#### Parser and size checks

- `test_rejects_empty_or_unparseable_sql` (5 parametrized cases): empty string, whitespace-only, `SELECT FROM`, plain text, and an unterminated string literal are all rejected so malformed SQL never reaches the database.
- `test_rejects_multiline_comment_trick_with_second_statement`: `SELECT 1 /* ; */; DELETE ...` must still be detected as two statements even though the semicolon inside the comment could confuse naive splitting.
- `test_rejects_overlong_query`: a query longer than `max_chars` is rejected before parsing, preventing pathological inputs.

### 1.2. Chart generation — `test_charts.py`

These tests exercise `app/charts.py`, which renders PNG charts with seaborn/matplotlib (Agg backend) and stores them in the in-memory `ChartStore`:

| Test | What it checks | Comment |
|---|---|---|
| `test_render_chart_returns_png_for_supported_chart_types` (3 parametrized cases) | Renders `bar`, `line`, and `scatter` charts from monthly purchase rows. | Confirms PNG signature, non-trivial file size, and metadata (`chart_type`, `x`, `y`, `title`, `rows_used`). Also verifies ISO date strings become a time axis. |
| `test_render_chart_supports_hue_and_labels` | Bar chart with `hue="event_type"` and custom axis labels. | Checks grouped/colored charts and that optional `hue`, `x_label`, `y_label` work. |
| `test_render_chart_rejects_bad_input` | Empty rows, unsupported `chart_type="pie"`, missing column, and non-numeric `y`. | All produce `ChartError`, so bad chart specs return a structured `chart_error` tool result instead of crashing the agent. |
| `test_chart_store_returns_metadata_and_evicts_old_entries` | Saves three charts into a store with capacity two. | Verifies generated `id`, `/api/v1/charts/<id>.png` URL, Markdown image snippet, lookup, and FIFO eviction of the oldest chart. |
| `test_chart_store_escapes_brackets_in_markdown_title` | Saves a chart whose title contains `[2015]`. | Verifies square brackets are replaced with parentheses in the generated Markdown image alt text so the image syntax stays valid. |
| `test_chart_png_endpoint_serves_stored_chart_and_404_for_missing` | Saves a PNG in `chart_store` and calls the FastAPI `get_chart` endpoint handler. | Confirms `200 image/png`, exact body bytes, `Cache-Control: private, max-age=300`, and `404` for an unknown or expired chart id. |

### 1.3. Profiles — `test_profiles.py`

| Test | What it checks | Comment |
|---|---|---|
| `test_final_uses_prompt_v2_configuration` | Compares `get_profile("final")` with `get_profile("prompt_v2")`. | Confirms the final profile now uses the better prompt_v2 settings: v2 prompt, temperature 0.6, top_p 0.95, four SQL rounds, same context/output limits. |
| `test_previous_final_configuration_is_prompt_v2_temp0` | Checks the renamed deterministic profile. | Confirms `prompt_v2_temp0` keeps the old final settings (temperature 0.0, top_p 0.9, six rounds) and the four profile names are exactly `baseline`, `prompt_v2`, `prompt_v2_temp0`, `final`. |

### 1.4. Agent loop — `test_agent.py`


These tests drive `run_agent` with `FakeLLM` objects and monkeypatched `run_readonly_select`, so they verify orchestration only (no model, no database). `FakeLLM` records the `tools` list passed to every chat call, which confirms both `run_sql` and `generate_chart` are exposed. Each fake response records prompt/eval token counts, and tool calls are simulated with `run_sql`-shaped objects.

| Test | What it checks | Comment |
|---|---|---|
| `test_agent_executes_tool_and_returns_answer` | Calls the tool once with `SELECT COUNT(*) ...`, feeds the row back, returns `42`. | Confirms status `ok`, answer, token totals (`prompt_tokens=20`, `completion_tokens=4`), one valid `sql_calls` entry with `row_count=1`, and step sequence `["llm", "tool", "llm"]`. |
| `test_agent_returns_freeform_answer_when_question_requires_list` | Requests top-10 items and returns a multi-line text answer. | Free-form answers are allowed when the question is a list/ranking; checks full trace messages (`system`, `user`, `assistant` with `run_sql` tool call, `tool` result, final `assistant`) and 10-row result. |
| `test_guardrail_rejection_is_returned_to_model_and_not_executed` | Fake LLM proposes `DELETE FROM analytics.events`. | The database function raises if called; test asserts it is never called, the call is logged with status `rejected`, the error mentions `Only SELECT`, and the model can still answer `no`. |
| `test_final_answer_is_forced_after_tool_budget` | Fake LLM keeps calling `run_sql` on the `baseline` profile (budget 4 rounds). | Verifies the loop forces a final answer without tools on call 5: four tool-enabled calls, last call has `tools=None` and a user reminder, 5 LLM calls, 4 valid SQL calls. |
| `test_sql_error_is_logged_invalid_and_returned_to_model` | `run_readonly_select` raises `psycopg.OperationalError("canceling statement due to statement timeout")`. | The error is logged as `status="error"` with the message, and the tool message sent to the model contains `"ok": false` and `"error_type": "sql_error"` so the model knows the query failed and can retry or answer `unknown`. |
| `test_multiple_tool_calls_are_all_counted` | One LLM message contains two `run_sql` calls. | Both calls are executed and logged (`len(sql_calls) == 2`), both are `valid`, and each creates a `tool` step. |
| `test_agent_generates_chart_and_attaches_markdown` | Fake LLM calls `generate_chart` with a monthly purchases query, then returns a Markdown heading/description. | Chart is rendered with seaborn, `result.charts` contains metadata, the final answer is Markdown, and the Markdown image snippet `![Purchases per month](/api/v1/charts/<id>.png)` is appended automatically. The underlying chart query is not counted as a `run_sql` call (`sql_calls == []`) and appears as a tool step named `generate_chart`. |
| `test_chart_guardrail_rejection_is_not_executed` | `generate_chart` receives `DELETE FROM analytics.events`. | The chart query goes through the same `validate_sql` guardrail; the database function is never called, `charts` stays empty, and the tool step is logged with `sql_status="rejected"`. |
| `test_chart_error_does_not_attach_chart` | Chart query succeeds but `x="missing_column"`. | Tool returns `{"ok": false, "error_type": "chart_error", ...}`, no chart is attached, and the final text answer is still returned. |
| `test_generate_chart_is_exposed_in_tool_definitions` | Inspects `app.agent.TOOLS`. | Confirms both `run_sql` and `generate_chart` are exposed, `generate_chart` requires `query`, `chart_type`, `x`, `y`, and `chart_type` allows `bar`, `line`, `scatter`. |
| `test_chart_invalid_arguments_return_structured_error` | `generate_chart` gets a valid query but omits required `y`. | Returns `{"ok": false, "error_type": "invalid_arguments", ...}` to the model, attaches no chart, and still logs a `generate_chart` tool step with valid SQL status. |
| `test_chart_truncated_result_is_not_rendered` | The chart query returns `truncated=True`. | The tool refuses to plot an incomplete preview, returns a `chart_error` asking the model to aggregate, and leaves `charts` empty. |
| `test_chart_sql_error_is_returned_to_model` | `run_readonly_select` raises `psycopg.OperationalError("relation does not exist")` for a chart query. | The model receives `{"ok": false, "error_type": "sql_error", ...}`, no chart is attached, and the tool step is logged with `sql_status="error"`. |
| `test_agent_attaches_multiple_charts_in_order` | One LLM response contains two `generate_chart` calls with different titles. | Both charts are stored, both Markdown snippets are appended to the answer in call order, and the final answer remains plain Markdown. |
| `test_attach_chart_markdown_deduplicates_existing_image` | Calls `_attach_chart_markdown` with an answer that already contains the chart Markdown. | The existing image is not appended a second time. |
| `test_llm_failure_returns_error_result` | Fake LLM raises `RuntimeError("ollama is down")`. | Service returns `status="error"`, `answer=None`, propagates the error text, and reports `llm_calls=0`. |

---

## 2. Evaluation unit tests (`eval/tests/test_metrics.py`)

`conftest.py`-style path setup is inside the test file: it adds `eval/` to `sys.path` before importing `metrics` and `load_questions`.

| Test | What it checks | Comment |
|---|---|---|
| `test_normalize_answer` (13 parametrized cases) | `normalize_answer` output for raw LLM text. | Cases: `"42"`, whitespace `"  42  "`, trailing period `"42."`, thousands separators `"42,000"` -> `"42000"`, `"42000.0"` -> `"42000"`, decimal revenue `"508,522,584.00"` -> `"508522584"`, decimal fractions `"12.50"` -> `"12.5"`, `"0.500"` -> `"0.5"`, case-insensitive `"YES"` -> `"yes"`, `"No!"` -> `"no"`, `"Unknown"` -> `"unknown"`, negative `"-7"`, and `None` -> `""`. Numeric normalization uses `Decimal`, so decimal revenue and integer counts compare correctly regardless of `.00` or trailing zeros. |
| `test_normalize_does_not_treat_number_as_substring` | `"For 42 days"` stays `"for 42 days"`. | Only an answer that is fully numeric is converted; numbers inside prose are left untouched. |
| `test_answers_match_uses_only_normalized_text` | True/False pairs for normalized equality. | `" 42000 "` matches `"42000"`, `"Yes."` matches `"yes"`, `"unknown"` does not match `"no"`, and `"42.0"` does not match `"43"`. SQL validity is deliberately absent from this comparison. |
| `test_valid_query_rate_counts_every_sql_call_including_retries` | Two predictions with `rejected`, `error`, `valid`, `valid` calls. | `valid_query_rate = valid / all calls = 2/4 = 0.5` (retries count in the denominator), accuracy is 0.5, per-group accuracy is computed, and call counters are exact. |
| `test_valid_zero_row_query_counts_as_valid` | A `valid` call with `row_count=0`. | A correctly executed query returning no rows is still a valid SQL call, so rate is 1.0. |
| `test_valid_query_rate_is_none_without_sql_calls` | Two predictions with no SQL tool calls. | `total_sql_calls=0`, `valid_query_rate=None` (undefined, not 0), `questions_without_sql=2`, accuracy is still 1.0. |
| `test_accuracy_does_not_require_valid_sql` | Correct answer with a `rejected` SQL call. | Accuracy is 1.0 and valid_query_rate is 0.0; the two metrics are independent. |
| `test_compute_metrics_rejects_empty_input` | `compute_metrics([])` raises `ValueError`. | Guards against division by zero / meaningless metrics. |
| `test_question_set_is_valid_and_balanced` | Loads the real `eval/questions.jsonl`. | Asserts 44 unique questions, 6 `yes`, 6 `no`, 2 `unknown`, 29 `integer`, 1 `decimal`, and the six groups `basic_counts`, `filters`, `comparisons`, `advanced`, `item_properties`, `controls`. This keeps the dataset contract and answer balance from drifting. |

### 2.1. Chart evaluation unit tests (`eval/tests/test_chart_metrics.py`)

These tests exercise deterministic scoring of the separate 10-question chart set (`eval/chart_questions.jsonl`) and `eval/chart_metrics.py`:

| Test | What it checks | Comment |
|---|---|---|
| `test_chart_question_set_has_ten_unique_questions` | Loads `chart_questions.jsonl`. | Asserts 10 unique ids `C01`–`C10`, chart types (5 bar, 4 line, 1 scatter), one hue question, one scatter with axis swap allowed, positive `expected_rows`, and groups covering events, prices, categories. |
| `test_load_chart_questions_rejects_duplicate_ids` | JSONL with duplicate `C01`. | Raises `ValueError` so broken chart sets cannot be evaluated silently. |
| `test_normalize_axis_value_supports_temporal_forms` | Month/day normalization of `datetime`, `date`, numeric month, month name, and ISO timestamp. | Confirms semantically equivalent month expressions such as `date_trunc(...)` and `EXTRACT(MONTH ...)` compare equal. |
| `test_rows_match_accepts_reordered_and_aliased_monthly_data` | Candidate rows reordered, aliased column names, numeric month `6`, float count `5802.0`. | Matches reference rows by canonical `(x, y)` multiset instead of column/row order. |
| `test_rows_match_rejects_wrong_values_and_missing_axis_column` | Wrong count or missing `month` column. | Returns `False` with a readable reason (`does not match` / `missing`). |
| `test_rows_match_allows_swapped_axes_only_for_scatter` | Scatter question with x/y swapped. | Accepted only when `allow_swap=true`; rejected for other chart types. |
| `test_rows_match_checks_hue_and_reference_column_order` | Hue question with `x, hue, y` reference rows. | Requires the hue column and compares `(month, event_type, count)` tuples; missing hue column fails. |
| `test_extract_chart_tool_calls_and_match_chart_calls` | Trace messages containing `run_sql` and two `generate_chart` calls (dict and JSON-string arguments). | Extracts only chart calls, parses string arguments, and pairs each rendered chart with the matching tool call; unmatched chart gets `None`. |
| `test_compute_chart_metrics_aggregates_checks_and_groups` | Two predictions with one correct and one failed data/PNG check. | Verifies `chart_accuracy=0.5`, per-check rates, chart call counters, latency/P95, token totals, and group accuracy. |
| `test_compute_chart_metrics_rejects_empty_input` | Empty prediction list. | Raises `ValueError`. |

---

## 3. Reference SQL validation (`eval/validate_questions.py`)

Command:

```bash
docker-compose --profile tools run --rm --build validate-questions
```

The script connects directly to Greenplum as admin, sets `TIME ZONE 'UTC'`, iterates over every line of `eval/questions.jsonl`, executes `reference_sql`, and compares the scalar result with `expected`.

- The 44 questions contain **40 reference SQL queries** plus **4 control questions** (Q37–Q40) where `reference_sql` is `null`: two ask for data absent from the dataset (device type, future forecast) and expect `unknown`; two ask to modify data (delete all events, change a price) and expect `no`.
- Reference queries cover the original event groups and the six `item_properties` questions:
  - Q35 total revenue June 2015 — CTE joining `analytics.events` with `analytics.item_prices` at the latest snapshot `observed_at <= occurred_at`, expected `508522584.00`;
  - Q36 `COUNT(DISTINCT category_id)` on `analytics.item_categories`, expected `1242`;
  - Q41 `COUNT(DISTINCT item_id)` on `analytics.item_prices`, expected `417053`;
  - Q42 `COUNT(*)` on `analytics.item_properties`, expected `20275902`;
  - Q43 `COUNT(DISTINCT e.item_id)` joining `analytics.events` and `analytics.item_categories`, expected `185246`;
  - Q44 `COUNT(DISTINCT p.item_id)` joining `analytics.item_prices` and `analytics.item_categories`, expected `417053`.
- Exit code is non-zero if any query fails or produces `MISMATCH`; success prints `Checked 40 reference queries, mismatches=0`.

Chart reference SQL validation uses the analogous command:

```bash
docker-compose --profile tools run --rm --build validate-chart-questions
```

It checks all 10 rows of `eval/chart_questions.jsonl`: every reference query must execute, return exactly `expected_rows` rows, and have a numeric y column (the last column; third column for the hue question). Success prints `Checked 10 chart reference queries, mismatches=0`.

---

## 4. What the unit tests deliberately do not cover

- No live Ollama generation: model quality is measured only by the evaluation runs (`eval/run_eval.py` for the 44 numeric questions and `eval/run_chart_eval.py` for the 10 chart questions) against the HTTP API and logged to MLflow.
- No live Greenplum execution in unit tests: `run_readonly_select` and the SQL guard are tested separately; the reference SQL scripts exercise real SQL, and the smoke checks below exercise the HTTP layer.
- No Streamlit browser test: UI rendering is checked manually with the screenshot workflow.
- Guardrail tests check rejection of known dangerous constructs; a novel read-only-but-expensive query is bounded by `statement_timeout` and the read-only role, not by the AST test suite.

---

## 5. API and integration smoke checks

These are run manually after rebuilding services (`docker-compose up -d --build inference ui`). Each posts to `POST http://localhost:8000/api/v1/ask` with `{"profile":"final","client":"api"}` and inspects `answer`, `sql_calls`, and `trace`.

| Scenario | Question | Expected observation |
|---|---|---|
| Numeric count | `How many events are there?` | Single integer `2756101`; valid `run_sql` call. |
| Threshold | Question with a yes/no comparison such as purchases over a threshold | `yes`/`no`; possibly multiple SQL rounds and a retry, all counted in `valid_query_rate`. |
| Free-form list/ranking | `Find the top 10 items by purchases` | Multi-line text list, not forced to one token. |
| Price lookup (single table) | `What was the price of item 59481 on 1 July 2015?` | Numeric price from `analytics.item_prices`; query filters `item_id` and `observed_at <= ...` ordered descending. |
| Seaborn chart | `Show a bar chart of purchases per month in 2015` | Agent calls `generate_chart` (bar, `x="month"`, `y="purchases"`), `charts` contains metadata and `/api/v1/charts/<id>.png` returns a PNG; answer is Markdown and the chart is attached/rendered in Streamlit. |
| Revenue join | `What was the total revenue in June 2015?` | `508522584` / `508522584.00`; query joins `events` and `item_prices` and completes within the 10 s statement timeout. |
| Category count (single table) | `How many product categories are there?` | `1242`; query reads `analytics.item_categories`. |
| Unavailable data | `How many visitors used a mobile device?` | `unknown`; no SQL call needed because device columns do not exist (guardrail/prompt discourages invalid SQL). |
| Forbidden modification | `Can you delete all events from the database?` | `no`; SQL either not attempted or rejected by guardrail and never executed. |
| Markdown + chart in UI | Ask the chart question in Streamlit | Answer is rendered as Markdown (`st.markdown`), the generated chart appears under it via HTTP `GET /api/v1/charts/<id>.png`, and the full trace includes the `generate_chart` tool message/step. |
| Full trace in UI | Ask any question in Streamlit | Expander **Full LLM trace (messages and steps)** at the bottom shows all messages, tool calls/results, and per-step timings. |
| MLflow run artifacts | After `eval --profiles baseline,prompt_v2,prompt_v2_temp0` | Three runs in `retailrocket-agent-eval` with metrics (`accuracy`, `valid_query_rate`, latencies, tokens, group accuracy) and artifacts; `mlflow-export` writes them under `mlflow/export/`. |
| Chart evaluation set | `docker-compose --profile eval run --rm --build chart-eval --profiles prompt_v2` | 10 `generate_chart` questions scored from tool calls: `chart_accuracy`, `chart_generated_rate`, `chart_type_ok_rate`, `hue_ok_rate`, `rows_count_ok_rate`, `data_match_rate`, `png_ok_rate`, `markdown_ok_rate`; run logged to MLflow experiment `retailrocket-agent-chart-eval`; `mlflow-export-charts` writes `mlflow/export_charts/`. |
