"""Лабораторная 5. Ответы по документам с поиском и проверкой.

Задание: assignments/05/README.md.
Запуск: python lab05/run.py (40 вопросов), python lab05/run.py --fast (первые 10).

Скрипт скачивает corpus.json и questions.json в lab05/data/ (или берёт папку
из --data / LAB_DATA), режет корпус на фрагменты, ищет пять ближайших
фрагментов энкодером e5, отвечает Qwen3-0.6B в трёх режимах и проверяет
ответы с поиском повторным вызовом модели.
"""
import argparse
import csv
import json
import os
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
DATA_DIR = HERE / "data"

MODEL_NAME = "Qwen/Qwen3-0.6B"
ENCODER_NAME = "intfloat/multilingual-e5-small"
K = 5
MAX_NEW_TOKENS = 64
MAX_CHUNK_WORDS = 120
DATA_URLS = {
    "corpus.json": "https://raw.githubusercontent.com/pmenshih/tgo-course/main/assignments/05/data/corpus.json",
    "questions.json": "https://raw.githubusercontent.com/pmenshih/tgo-course/main/assignments/05/data/questions.json",
}

NO_SEARCH_SYSTEM = (
    "Ты отвечаешь на вопросы по материалам курса. "
    'Ответь коротко, одной строкой JSON вида {"answer": "...", "source": номер}. '
    'Если ответа нет, в поле "answer" напиши "нет данных", а "source" равен null. '
    'В этом режиме "source" всегда null. Без пояснений.'
)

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
        if path.is_dir() and (path / "corpus.json").exists():
            return path
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in DATA_URLS.items():
        target = DATA_DIR / name
        if not target.exists():
            print(f"скачиваю {name}...")
            with urllib.request.urlopen(url, timeout=60) as response:
                target.write_bytes(response.read())
    return DATA_DIR


def load_corpus(data_dir):
    return json.loads((Path(data_dir) / "corpus.json").read_text(encoding="utf-8"))


def load_questions(data_dir):
    return json.loads((Path(data_dir) / "questions.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ фрагменты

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


# ------------------------------------------------------------------ токены и поиск

def count_tokens(text, tokenizer):
    """Число токенов Qwen3 в тексте, как count_tokens из лабораторной 2."""
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def encode_texts(texts, prefix, tokenizer, encoder, device, batch_size=16):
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
    return np.vstack(vectors)


def build_search(chunks, tokenizer, encoder, device):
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


def squeeze(text):
    return "".join(text.split())


# ------------------------------------------------------------------ промпт и разбор

def normalize(text):
    lowered = str(text).lower().replace("ё", "е")
    return "".join(symbol for symbol in lowered if symbol.isalnum())


def is_refusal(answer):
    return normalize(REFUSAL) in normalize(answer)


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
        parts.append(
            f"[{number}] {chunk['heading']}\n{chunk['text']}"
        )
    return (
        "Фрагменты:\n"
        + "\n\n".join(parts)
        + f"\n\nВопрос: {question}\n"
        'Ответ одной строкой JSON: {"answer": "...", "source": номер}.'
    )


def verifier_user_message(chunks, chunk_id, source, question):
    chunk = chunks[chunk_id]
    return (
        f"Фрагмент [{source}] {chunk['heading']}\n{chunk['text']}\n\n"
        f"Вопрос: {question}\n"
        'Ответ одной строкой JSON: {"answer": "...", "source": номер}.'
    )


def parse_model_answer(raw):
    """Возвращает (answer, source, ok); answer пустой, если JSON не разобрался."""
    match = JSON_PATTERN.search(raw or "")
    if match is None:
        return "", None, False
    try:
        parsed = json.loads(match.group())
    except json.JSONDecodeError:
        return "", None, False
    if not isinstance(parsed, dict):
        return "", None, False
    answer = parsed.get("answer")
    if not isinstance(answer, (str, int, float)) or isinstance(answer, bool):
        return "", None, False
    answer = str(answer).strip()
    source = parsed.get("source")
    if isinstance(source, bool):
        source = None
    elif isinstance(source, (int, float)):
        source = int(source) if float(source).is_integer() else None
    elif isinstance(source, str) and source.strip().isdigit():
        source = int(source.strip())
    else:
        source = None
    return answer, source, True


def parse_refusal_or_empty(answer):
    return not answer.strip() or is_refusal(answer)


def same_answer(first, second):
    first_normalized = normalize(first)
    second_normalized = normalize(second)
    if not first_normalized or not second_normalized:
        return False
    return (
        first_normalized in second_normalized
        or second_normalized in first_normalized
    )


# ------------------------------------------------------------------ генерация

def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(device):
    if device == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def generate_raw(model, tokenizer, prompts, device, batch_size=4):
    raws = []
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        input_len = encoded["input_ids"].shape[1]
        with torch.inference_mode():
            output = model.generate(
                **encoded,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
        generated = output[:, input_len:].detach().cpu()
        for row in generated:
            raws.append(
                tokenizer.decode(row, skip_special_tokens=True).strip()
            )
    return raws


# ------------------------------------------------------------------ метрики

def outcome(question, answer):
    if answer.strip() and is_refusal(answer):
        return "refusal_correct" if not question["answerable"] else "refusal_wrong"
    normalized = normalize(answer)
    matches = [
        reference
        for reference in question["answers"]
        if normalize(reference) in normalized
    ]
    if answer.strip() and question["answerable"] and matches:
        return "correct"
    return "fabricated"


def mode_metrics(rows, questions, mode, prompt_tokens, elapsed):
    outcomes = [
        outcome(questions[int(row["id"])], row[mode])
        for row in rows
    ]
    answerable = sum(
        1 for row in rows if questions[int(row["id"])]["answerable"]
    )
    unanswerable = len(rows) - answerable
    return {
        "correct": round(outcomes.count("correct") / answerable, 4),
        "fabricated": round(outcomes.count("fabricated") / len(rows), 4),
        "refusal_correct": round(
            outcomes.count("refusal_correct") / unanswerable, 4
        ),
        "refusal_wrong": round(
            outcomes.count("refusal_wrong") / answerable, 4
        ),
        "invalid": sum(1 for row in rows if not row[mode].strip()),
        "prompt_tokens": round(float(np.mean(prompt_tokens)), 1),
        "sec_per_question": round(elapsed / len(rows), 4),
    }


# ------------------------------------------------------------------ основной сценарий

def main():
    parser = argparse.ArgumentParser(description="lab05: ответы по документам с проверкой")
    parser.add_argument("--fast", action="store_true", help="корпус целиком и первые 10 вопросов")
    parser.add_argument("--data", default=None, help="папка с corpus.json и questions.json")
    args = parser.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = pick_device()
    print(f"device={device}, fast={args.fast}", flush=True)

    data_dir = resolve_data_dir(args.data)
    corpus = load_corpus(data_dir)
    all_questions = load_questions(data_dir)
    questions = all_questions[:10] if args.fast else all_questions

    chunks = make_chunks(corpus["documents"])
    print(f"chunks={len(chunks)}, questions={len(questions)}", flush=True)

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )

    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    qwen_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if qwen_tokenizer.pad_token_id is None:
        qwen_tokenizer.pad_token = qwen_tokenizer.eos_token
    qwen_tokenizer.padding_side = "left"
    dtype = pick_dtype(device)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=dtype,
            attn_implementation="sdpa",
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=dtype
        )
    model.to(device)
    model.eval()

    encoder_tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME)
    encoder = AutoModel.from_pretrained(ENCODER_NAME)
    encoder.to(device)
    encoder.eval()

    print("индексирую фрагменты...", flush=True)
    search = build_search(chunks, encoder_tokenizer, encoder, device)

    retrieval_rows = []
    hits = []
    for question in questions:
        top, scores = search(question["question"], K)
        if question["answerable"]:
            evidence = squeeze(question["evidence"])
            hit = any(
                evidence in squeeze(chunks[chunk_id]["text"])
                for chunk_id in top
            )
            hits.append(hit)
        else:
            hit = None
        retrieval_rows.append({
            "id": question["id"],
            "top": top,
            "scores": scores,
            "hit": hit,
        })
    hit_rate = round(sum(hits) / len(hits), 4) if hits else 0.0
    retrieval_payload = {
        "encoder": ENCODER_NAME,
        "k": K,
        "questions": retrieval_rows,
        "hit_rate": hit_rate,
    }
    (ARTIFACTS / "retrieval.json").write_text(
        json.dumps(retrieval_payload, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"retrieval hit_rate={hit_rate}", flush=True)

    # 1. Без поиска
    print("no_search...", flush=True)
    no_search_prompts = [
        render_chat(qwen_tokenizer, NO_SEARCH_SYSTEM, question["question"])
        for question in questions
    ]
    no_search_prompt_tokens = [
        count_tokens(prompt, qwen_tokenizer) for prompt in no_search_prompts
    ]
    start = time.perf_counter()
    raw_no_search = generate_raw(model, qwen_tokenizer, no_search_prompts, device)
    no_search_elapsed = time.perf_counter() - start
    no_search_answers = [parse_model_answer(raw)[0] for raw in raw_no_search]

    # 2. С поиском
    print("rag...", flush=True)
    rag_prompts = []
    rag_sources_from_prompt = []
    for question, retrieval in zip(questions, retrieval_rows):
        top = retrieval["top"]
        rag_sources_from_prompt.append(top)
        rag_prompts.append(
            render_chat(
                qwen_tokenizer,
                RAG_SYSTEM,
                rag_user_message(chunks, top, question["question"]),
            )
        )
    rag_prompt_tokens = [
        count_tokens(prompt, qwen_tokenizer) for prompt in rag_prompts
    ]
    start = time.perf_counter()
    raw_rag = generate_raw(model, qwen_tokenizer, rag_prompts, device)
    rag_elapsed = time.perf_counter() - start

    rag_answers = []
    rag_source_values = []
    rag_source_numbers = []
    for raw in raw_rag:
        answer, source, _ = parse_model_answer(raw)
        rag_answers.append(answer)
        rag_source_values.append("" if source is None else str(source))
        rag_source_numbers.append(source)

    # 3. Проверка повторным вызовом на одном фрагменте
    print("verifier...", flush=True)
    verdicts = [""] * len(questions)
    rag_verified = list(rag_answers)
    raw_verifier = [""] * len(questions)
    verifier_prompts_by_row = [None] * len(questions)
    verifier_rows = []

    for i, question in enumerate(questions):
        answer = rag_answers[i]
        if parse_refusal_or_empty(answer):
            continue
        source = rag_source_numbers[i]
        top = rag_sources_from_prompt[i]
        if source is None or not (1 <= source <= len(top)):
            verdicts[i] = "нет"
            rag_verified[i] = REFUSAL
            continue
        chunk_id = top[source - 1]
        prompt = render_chat(
            qwen_tokenizer,
            RAG_SYSTEM,
            verifier_user_message(chunks, chunk_id, source, question["question"]),
        )
        verifier_prompts_by_row[i] = prompt
        verifier_rows.append(i)

    start = time.perf_counter()
    verifier_prompts = [verifier_prompts_by_row[i] for i in verifier_rows]
    if verifier_prompts:
        verifier_raws = generate_raw(
            model, qwen_tokenizer, verifier_prompts, device
        )
    else:
        verifier_raws = []
    verifier_elapsed = time.perf_counter() - start

    for i, raw in zip(verifier_rows, verifier_raws):
        raw_verifier[i] = raw
        second_answer, _, _ = parse_model_answer(raw)
        agreed = (
            bool(second_answer)
            and not is_refusal(second_answer)
            and same_answer(rag_answers[i], second_answer)
        )
        if agreed:
            verdicts[i] = "да"
        else:
            verdicts[i] = "нет"
            rag_verified[i] = REFUSAL

    verifier_prompt_tokens = [
        count_tokens(prompt, qwen_tokenizer) if prompt is not None else 0
        for prompt in verifier_prompts_by_row
    ]

    rows = []
    for i, question in enumerate(questions):
        rows.append({
            "id": question["id"],
            "answerable": int(question["answerable"]),
            "no_search": no_search_answers[i],
            "rag": rag_answers[i],
            "rag_source": rag_source_values[i],
            "verdict": verdicts[i],
            "rag_verified": rag_verified[i],
            "raw_no_search": raw_no_search[i],
            "raw_rag": raw_rag[i],
            "raw_verifier": raw_verifier[i],
        })

    columns = [
        "id", "answerable", "no_search", "rag", "rag_source",
        "verdict", "rag_verified",
        "raw_no_search", "raw_rag", "raw_verifier",
    ]
    with open(ARTIFACTS / "answers.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    questions_by_id = {int(question["id"]): question for question in questions}
    verified_prompt_tokens = [
        rag_prompt_tokens[i] + verifier_prompt_tokens[i]
        for i in range(len(questions))
    ]
    modes = {
        "no_search": mode_metrics(
            rows, questions_by_id, "no_search",
            no_search_prompt_tokens, no_search_elapsed,
        ),
        "rag": mode_metrics(
            rows, questions_by_id, "rag",
            rag_prompt_tokens, rag_elapsed,
        ),
        "rag_verified": mode_metrics(
            rows, questions_by_id, "rag_verified",
            verified_prompt_tokens, rag_elapsed + verifier_elapsed,
        ),
    }

    checked = sum(1 for row in rows if row["verdict"])
    flagged = 0
    flagged_fabricated = 0
    fabricated_checked = 0
    for row in rows:
        if not row["verdict"]:
            continue
        is_fabricated = (
            outcome(questions_by_id[int(row["id"])], row["rag"]) == "fabricated"
        )
        fabricated_checked += int(is_fabricated)
        if row["verdict"] == "нет":
            flagged += 1
            flagged_fabricated += int(is_fabricated)
    verifier_metrics = {
        "checked": checked,
        "flagged": flagged,
        "precision": round(
            flagged_fabricated / flagged, 4
        ) if flagged else 0.0,
        "recall": round(
            flagged_fabricated / fabricated_checked, 4
        ) if fabricated_checked else 0.0,
    }

    word_counts = [len(chunk["text"].split()) for chunk in chunks]
    corpus_tokens = sum(
        count_tokens(chunk["heading"] + "\n" + chunk["text"], qwen_tokenizer)
        for chunk in chunks
    )
    metrics = {
        "model": MODEL_NAME,
        "encoder": ENCODER_NAME,
        "fast": bool(args.fast),
        "device": device,
        "k": K,
        "n_questions": len(questions),
        "n_unanswerable": sum(
            1 for question in questions if not question["answerable"]
        ),
        "n_chunks": len(chunks),
        "chunk_words_mean": round(float(np.mean(word_counts)), 1),
        "chunk_words_max": max(word_counts),
        "corpus_tokens": int(corpus_tokens),
        "modes": modes,
        "verifier": verifier_metrics,
    }
    (ARTIFACTS / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"Артефакты записаны в {ARTIFACTS}", flush=True)


if __name__ == "__main__":
    main()
