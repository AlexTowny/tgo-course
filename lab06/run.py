"""Лабораторная 6. Помощник как сервис: три GGUF-варианта через llama-server.

Запуск:
    python lab06/run.py            # полный прогон: bf16, q8_0, q4_k_m на 40 вопросах
    python lab06/run.py --fast     # только пересчитать metrics.json по requests.jsonl

Фрагменты, поиск e5, системная инструкция, шаблон чата и разбор ответа
перенесены из lab05/run.py без изменений.
"""
import argparse
import http.client
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
MODELS_DIR = HERE / "models"
DATA_DIR = HERE / "data"

MODEL_NAME = "Qwen/Qwen3-0.6B"
ENCODER_NAME = "intfloat/multilingual-e5-small"
K = 5
MAX_NEW_TOKENS = 64
MAX_CHUNK_WORDS = 120
CTX_SIZE = 4096
PORT = 8090
VARIANTS = ["bf16", "q8_0", "q4_k_m"]
MODEL_FILES = {
    "bf16": "qwen3-0.6b-bf16.gguf",
    "q8_0": "qwen3-0.6b-q8_0.gguf",
    "q4_k_m": "qwen3-0.6b-q4_k_m.gguf",
}
DATA_URLS = {
    "corpus.json": "https://raw.githubusercontent.com/pmenshih/tgo-course/main/assignments/05/data/corpus.json",
    "questions.json": "https://raw.githubusercontent.com/pmenshih/tgo-course/main/assignments/05/data/questions.json",
}

RAG_SYSTEM = (
    "Ты отвечаешь на вопросы по фрагментам материалов курса. "
    'Ответь коротко, одной строкой JSON вида {"answer": "...", "source": номер}. '
    'Возьми ответ из фрагмента и укажи в "source" номер этого фрагмента. '
    'Если ответа во фрагментах нет, в поле "answer" напиши "нет данных", а "source" равен null. '
    "Без пояснений."
)

REFUSAL = "нет данных"
JSON_PATTERN = re.compile(r"\{.*?\}", re.DOTALL)


# ------------------------------------------------------------------ данные

def resolve_data_dir(data_arg=None):
    source = data_arg or os.environ.get("LAB_DATA")
    if source:
        path = Path(source).expanduser()
        if not path.is_absolute() and not path.exists():
            for candidate in (Path.cwd() / path, HERE / path, HERE.parent / path):
                if candidate.exists():
                    path = candidate
                    break
        if path.is_dir() and (path / "questions.json").exists():
            return path
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    local_course_data = HERE.parent / "assignments" / "05" / "data"
    for name, url in DATA_URLS.items():
        target = DATA_DIR / name
        if target.exists():
            continue
        source_file = local_course_data / name
        if source_file.exists():
            shutil.copyfile(source_file, target)
        else:
            print(f"скачиваю {name}...", flush=True)
            with urllib.request.urlopen(url, timeout=60) as response:
                target.write_bytes(response.read())
    return DATA_DIR


def load_corpus(data_dir):
    return json.loads((Path(data_dir) / "corpus.json").read_text(encoding="utf-8"))


def load_questions(data_dir):
    return json.loads((Path(data_dir) / "questions.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ фрагменты и поиск (из lab05)

def make_chunks(documents):
    chunks = []
    for document in documents:
        doc = document["doc"]
        blocks = re.split(r"\n\s*\n", document["text"].strip())
        heading = ""
        pending = []

        def flush():
            nonlocal pending
            if pending:
                chunks.append({
                    "doc": doc,
                    "heading": heading,
                    "text": "\n\n".join(pending),
                })
                pending = []

        for block in blocks:
            block = block.strip()
            if not block:
                continue
            if block.startswith("#"):
                flush()
                heading = block.splitlines()[0].lstrip("#").strip()
                continue
            words = len(block.split())
            if words > MAX_CHUNK_WORDS:
                flush()
                chunks.append({"doc": doc, "heading": heading, "text": block})
                continue
            pending_words = sum(len(part.split()) for part in pending)
            if pending and pending_words + words > MAX_CHUNK_WORDS:
                flush()
            pending.append(block)
        flush()

    for i, chunk in enumerate(chunks):
        chunk["id"] = i
    return chunks


def count_tokens(text, tokenizer):
    """Число токенов Qwen3 в тексте, как count_tokens из лабораторной 2."""
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def encode_texts(texts, prefix, tokenizer, encoder, device, batch_size=16):
    import torch

    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = [prefix + text for text in texts[start:start + batch_size]]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = encoder(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).float()
        pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        vectors.append(pooled.detach().cpu().numpy())
    import numpy as np

    return np.vstack(vectors)


def build_search(chunks, tokenizer, encoder, device):
    import numpy as np

    chunk_texts = [
        (chunk["heading"] + "\n" + chunk["text"]).strip()
        for chunk in chunks
    ]
    chunk_vectors = encode_texts(
        chunk_texts, "passage: ", tokenizer, encoder, device
    )

    def search(query, k=K):
        query_vector = encode_texts(
            [query], "query: ", tokenizer, encoder, device, batch_size=1
        )
        scores = chunk_vectors @ query_vector[0]
        order = np.argsort(-scores)[:k]
        return [int(i) for i in order], [round(float(scores[i]), 4) for i in order]

    return search


# ------------------------------------------------------------------ промпт и разбор (из lab05)

def normalize(text):
    lowered = str(text).lower().replace("ё", "е")
    return "".join(symbol for symbol in lowered if symbol.isalnum())


def is_refusal(answer):
    return answer is not None and normalize(REFUSAL) in normalize(answer)


def is_correct(answer, reference_answers):
    if answer is None:
        return False
    normalized = normalize(answer)
    return any(normalize(reference) in normalized for reference in reference_answers)


def outcome(question, answer):
    if is_refusal(answer):
        return "refusal_correct" if not question["answerable"] else "refusal_wrong"
    if answer is not None and question["answerable"] and is_correct(
        answer, question["answers"]
    ):
        return "correct"
    return "fabricated"


def render_chat(tokenizer, system, user):
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def rag_user_message(chunks, chunk_ids, question):
    parts = []
    for number, chunk_id in enumerate(chunk_ids, start=1):
        chunk = chunks[chunk_id]
        parts.append(f"[{number}] {chunk['heading']}\n{chunk['text']}")
    return (
        "Фрагменты:\n"
        + "\n\n".join(parts)
        + f"\n\nВопрос: {question}\n"
        'Ответ одной строкой JSON: {"answer": "...", "source": номер}.'
    )


def parse_answer(raw):
    """Разбор ответа так же, как в тестах лабораторной 6."""
    match = JSON_PATTERN.search(raw or "")
    if match is None:
        return None, None
    try:
        parsed = json.loads(match.group())
    except json.JSONDecodeError:
        return None, None
    if not isinstance(parsed, dict):
        return None, None
    answer = parsed.get("answer")
    source = parsed.get("source")
    if not isinstance(answer, (str, int, float)) or isinstance(answer, bool):
        return None, None
    if not str(answer).strip():
        return None, None
    if not isinstance(source, int) or isinstance(source, bool):
        source = None
    return str(answer).strip(), source


# ------------------------------------------------------------------ llama-server

def find_server(server_arg):
    value = server_arg or os.environ.get("LAB_SERVER") or "llama-server"
    candidate = Path(value).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    found = shutil.which(value)
    if found:
        return found
    raise SystemExit(
        f"llama-server не найден: {value!r}. Установите llama.cpp или передайте --server / LAB_SERVER."
    )


def server_version(server_path):
    try:
        result = subprocess.run(
            [server_path, "--version"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        output = (result.stdout or "") + "\n" + (result.stderr or "")
        for line in output.splitlines():
            line = line.strip()
            if line:
                return line
    except Exception:
        pass
    return "llama-server (version unknown)"


def wait_for_health(process, log_path, timeout=180.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            tail = ""
            try:
                tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-2000:]
            except OSError:
                pass
            raise RuntimeError(f"llama-server завершился до готовности:\n{tail}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=2)
            conn.request("GET", "/health")
            response = conn.getresponse()
            status = response.status
            response.read()
            conn.close()
            if status == 200:
                return
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(0.2)
    raise RuntimeError("llama-server не ответил 200 на /health за отведённое время")


class RssMonitor:
    def __init__(self, pid):
        import psutil

        self.process = psutil.Process(pid)
        self.max_rss = 0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop_event.is_set():
            try:
                rss = self.process.memory_info().rss
                if rss > self.max_rss:
                    self.max_rss = rss
            except Exception:
                break
            self.stop_event.wait(0.05)

    def start(self):
        self.thread.start()

    def stop(self):
        try:
            rss = self.process.memory_info().rss
            if rss > self.max_rss:
                self.max_rss = rss
        except Exception:
            pass
        self.stop_event.set()
        self.thread.join(timeout=2)
        return int(self.max_rss)


def completion_request(prompt):
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": MAX_NEW_TOKENS,
        "temperature": 0,
        "stream": True,
        "cache_prompt": False,
    }).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    start = time.perf_counter()
    try:
        conn.request(
            "POST",
            "/completion",
            body=payload,
            headers={"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            body = response.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"/completion вернул {response.status}: {body[:500]}")
        ttft = None
        pieces = []
        while True:
            line = response.readline()
            if not line:
                break
            line = line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            content = chunk.get("content")
            if content:
                if ttft is None:
                    ttft = time.perf_counter() - start
                pieces.append(content)
            if chunk.get("stop"):
                # дочитываем поток до конца, чтобы total_sec был временем конца потока
                continue
        total = time.perf_counter() - start
        if ttft is None:
            ttft = total
        return "".join(pieces), ttft, total
    finally:
        conn.close()


def run_variant(variant, server_path, chunks, questions, retrieval, tokenizer, journal_file):
    model_path = MODELS_DIR / MODEL_FILES[variant]
    if not model_path.is_file():
        raise SystemExit(
            f"нет файла весов {model_path}. Сконвертируйте Qwen3-0.6B в GGUF и положите "
            f"bf16/q8_0/q4_k_m в lab06/models/."
        )
    version = server_version(server_path)

    prompts = []
    for question, retrieval_row in zip(questions, retrieval):
        prompts.append(
            render_chat(
                tokenizer,
                RAG_SYSTEM,
                rag_user_message(chunks, retrieval_row["top"], question["question"]),
            )
        )
    prompt_tokens = [count_tokens(prompt, tokenizer) for prompt in prompts]

    log_file = tempfile.NamedTemporaryFile(
        prefix=f"lab06_server_{variant}_", suffix=".log", delete=False
    )
    log_path = log_file.name
    log_file.close()
    log_handle = open(log_path, "wb")
    cmd = [
        server_path,
        "--model", str(model_path),
        "--port", str(PORT),
        "--ctx-size", str(CTX_SIZE),
        "--parallel", "1",
        "--cache-ram", "0",
    ]
    print("запускаю", " ".join(cmd), flush=True)
    process = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT)
    monitor = RssMonitor(process.pid)
    monitor.start()
    try:
        wait_for_health(process, log_path)

        def send(index, warmup):
            question = questions[index]
            retrieval_row = retrieval[index]
            started = datetime.now().astimezone().isoformat(timespec="seconds")
            raw, ttft, total = completion_request(prompts[index])
            answer, source = parse_answer(raw)
            row = {
                "variant": variant,
                "id": question["id"],
                "warmup": bool(warmup),
                "started": started,
                "top": retrieval_row["top"],
                "scores": retrieval_row["scores"],
                "prompt_tokens": prompt_tokens[index],
                "output_tokens": count_tokens(raw, tokenizer),
                "ttft_sec": round(ttft, 4),
                "total_sec": round(total, 4),
                "raw": raw,
                "answer": answer,
                "source": source,
            }
            journal_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            journal_file.flush()
            print(
                f"{variant} {'warmup' if warmup else 'q'} id={question['id']} "
                f"ttft={row['ttft_sec']:.3f}s total={row['total_sec']:.3f}s",
                flush=True,
            )

        # прогревочный запрос с первым вопросом
        send(0, True)
        for i in range(len(questions)):
            send(i, False)
        time.sleep(0.2)
        rss_bytes = monitor.stop()
    finally:
        try:
            process.terminate()
            process.wait(timeout=10)
        except Exception:
            try:
                process.kill()
                process.wait(timeout=5)
            except Exception:
                pass
        log_handle.close()
        try:
            os.unlink(log_path)
        except OSError:
            pass
    file_bytes = model_path.stat().st_size
    print(f"{variant}: file_bytes={file_bytes}, rss_bytes={rss_bytes}", flush=True)
    return version, file_bytes, rss_bytes


# ------------------------------------------------------------------ метрики по журналу

def load_journal(path=ARTIFACTS / "requests.jsonl"):
    if not path.exists():
        raise SystemExit(f"нет журнала {path}: сначала запустите полный прогон python lab06/run.py")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def percentile(values, share):
    ordered = sorted(values)
    return ordered[math.ceil(share * len(ordered)) - 1]


def compute_variant_metrics(rows, question_by_id):
    n = len(rows)
    if not n:
        raise ValueError("в журнале нет запросов без warmup")
    total_times = [row["total_sec"] for row in rows]
    output_tokens = sum(row["output_tokens"] for row in rows)
    generation_time = sum(row["total_sec"] - row["ttft_sec"] for row in rows)
    outcomes = [
        outcome(question_by_id[row["id"]], row["answer"])
        for row in rows
    ]
    answerable = sum(
        1 for row in rows if question_by_id[row["id"]]["answerable"]
    )
    unanswerable = n - answerable
    refusals = sum(1 for row in rows if is_refusal(row["answer"]))
    return {
        "n_requests": n,
        "ttft_mean": round(sum(row["ttft_sec"] for row in rows) / n, 4),
        "total_mean": round(sum(total_times) / n, 4),
        "total_p95": round(percentile(total_times, 0.95), 4),
        "tokens_per_second": round(
            output_tokens / generation_time, 2
        ) if generation_time > 0 else 0.0,
        "prompt_tokens_mean": round(
            sum(row["prompt_tokens"] for row in rows) / n, 1
        ),
        "output_tokens_total": int(output_tokens),
        "refusal_rate": round(refusals / n, 4),
        "correct": round(outcomes.count("correct") / answerable, 4),
        "fabricated": round(outcomes.count("fabricated") / n, 4),
        "refusal_correct": round(
            outcomes.count("refusal_correct") / unanswerable, 4
        ),
        "refusal_wrong": round(
            outcomes.count("refusal_wrong") / answerable, 4
        ),
        "invalid": sum(1 for row in rows if row["answer"] is None),
    }


def recompute_metrics_fast(data_dir):
    metrics_path = ARTIFACTS / "metrics.json"
    if not metrics_path.exists():
        raise SystemExit(
            f"нет {metrics_path}: --fast пересчитывает metrics.json только после полного прогона"
        )
    existing = json.loads(metrics_path.read_text(encoding="utf-8"))
    journal = load_journal()
    questions = load_questions(data_dir)
    question_by_id = {int(question["id"]): question for question in questions}
    variants = {}
    for variant in VARIANTS:
        rows = [
            row for row in journal
            if row["variant"] == variant and not row["warmup"]
        ]
        previous = existing.get("variants", {}).get(variant, {})
        computed = compute_variant_metrics(rows, question_by_id)
        variants[variant] = {
            "file": previous.get("file", MODEL_FILES[variant]),
            "file_bytes": int(previous.get("file_bytes", 0)),
            "rss_bytes": int(previous.get("rss_bytes", 0)),
            **computed,
        }
    metrics = {
        "model": existing.get("model", MODEL_NAME),
        "encoder": existing.get("encoder", ENCODER_NAME),
        "server": existing.get("server", "llama-server"),
        "k": int(existing.get("k", K)),
        "ctx_size": int(existing.get("ctx_size", CTX_SIZE)),
        "n_questions": int(existing.get("n_questions", len(questions))),
        "variants": variants,
    }
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


# ------------------------------------------------------------------ основной сценарий

def main():
    parser = argparse.ArgumentParser(description="lab06: сервис с llama-server и GGUF")
    parser.add_argument("--fast", action="store_true", help="пересчитать metrics.json по requests.jsonl")
    parser.add_argument("--data", default=None, help="папка с corpus.json и questions.json")
    parser.add_argument("--server", default=None, help="путь к llama-server")
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data)
    if args.fast:
        recompute_metrics_fast(data_dir)
        return

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    server_path = find_server(args.server)
    for variant in VARIANTS:
        model_path = MODELS_DIR / MODEL_FILES[variant]
        if not model_path.is_file():
            raise SystemExit(
                f"нет файла весов {model_path}. Нужны bf16, q8_0 и q4_k_m в lab06/models/."
            )

    import torch
    from transformers import AutoModel, AutoTokenizer

    def pick_device():
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    device = pick_device()
    print(f"device={device}", flush=True)
    torch.manual_seed(0)
    corpus = load_corpus(data_dir)
    questions = load_questions(data_dir)
    chunks = make_chunks(corpus["documents"])

    qwen_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    encoder_tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME)
    encoder = AutoModel.from_pretrained(ENCODER_NAME)
    encoder.to(device)
    encoder.eval()

    print("индексирую фрагменты...", flush=True)
    search = build_search(chunks, encoder_tokenizer, encoder, device)
    retrieval = []
    for question in questions:
        top, scores = search(question["question"], K)
        retrieval.append({"top": top, "scores": scores})

    journal_path = ARTIFACTS / "requests.jsonl"
    metrics_by_variant = {}
    server_version_string = None
    with open(journal_path, "w", encoding="utf-8") as journal_file:
        for variant in VARIANTS:
            version, file_bytes, rss_bytes = run_variant(
                variant,
                server_path,
                chunks,
                questions,
                retrieval,
                qwen_tokenizer,
                journal_file,
            )
            server_version_string = version
            rows = [
                row for row in load_journal(journal_path)
                if row["variant"] == variant and not row["warmup"]
            ]
            question_by_id = {int(q["id"]): q for q in questions}
            metrics_by_variant[variant] = {
                "file": MODEL_FILES[variant],
                "file_bytes": int(file_bytes),
                "rss_bytes": int(rss_bytes),
                **compute_variant_metrics(rows, question_by_id),
            }

    metrics = {
        "model": MODEL_NAME,
        "encoder": ENCODER_NAME,
        "server": server_version_string or "llama-server",
        "k": K,
        "ctx_size": CTX_SIZE,
        "n_questions": len(questions),
        "variants": metrics_by_variant,
    }
    (ARTIFACTS / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"Артефакты записаны в {ARTIFACTS}", flush=True)


if __name__ == "__main__":
    main()
