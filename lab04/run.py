"""Лабораторная 4. Дообучение под узкую задачу.

Задание: assignments/04/README.md в репозитории курса.
Запуск: python lab04/run.py (1000 примеров test),
        python lab04/run.py --fast (первые 24 примера test).

Скрипт оценивает три режима на одной тестовой выборке:
zero-shot, few-shot и базовая модель с LoRA-адаптером из artifacts/adapter/.
Адаптер обучается в train.ipynb; здесь он только загружается.
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
ADAPTER_DIR = ARTIFACTS / "adapter"

MODEL_NAME = "Qwen/Qwen3-0.6B"
DATASET_NAME = "mteb/GeoreviewClassification"
LABELS = [1, 2, 3, 4, 5]
SEED = 0
MAX_NEW_TOKENS = 3

SYSTEM_PROMPT = (
    "Ты классифицируешь отзывы об организациях по оценке автора от 1 до 5 звёзд. "
    "1 — ужасно, 2 — плохо, 3 — средне, 4 — хорошо, 5 — отлично. "
    "Ответь только одной цифрой от 1 до 5, без пояснений."
)
USER_TEMPLATE = "Отзыв:\n{text}\n\nОценка (одна цифра от 1 до 5):"


# ------------------------------------------------------------------ данные

def load_georeview(data_arg=None):
    """Загружает датасет из HF или с диска (путь из --data / LAB_DATA)."""
    from datasets import load_dataset, load_from_disk

    source = data_arg or os.environ.get("LAB_DATA")
    if source:
        path = Path(source).expanduser()
        if not path.is_absolute() and not path.exists():
            for candidate in (Path.cwd() / path, HERE / path, HERE.parent / path):
                if candidate.exists():
                    path = candidate
                    break
        if path.exists():
            return load_from_disk(str(path))
        return load_dataset(str(source))
    return load_dataset(DATASET_NAME)


def select_few_shot(validation):
    """По одному фиксированному короткому примеру на класс из validation.

    Берём самый короткий отзыв класса длиной хотя бы 40 символов: он
    представительный, но не раздувает контекст few-shot промпта.
    """
    found = {}
    for row in validation:
        star = int(row["label"]) + 1
        text = row["text"].strip()
        if len(text) < 40:
            continue
        if star not in found or len(text) < len(found[star]["text"]):
            found[star] = {"text": text, "label": star}
    missing = [label for label in LABELS if label not in found]
    if missing:
        raise RuntimeError(f"в validation нет примеров классов: {missing}")
    return [found[label] for label in LABELS]


# ------------------------------------------------------------------ промпт

def user_content(text):
    return USER_TEMPLATE.format(text=text)


def build_messages(text, few_shot=None):
    """Сообщения для apply_chat_template; few-shot идёт прошлыми репликами."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example in few_shot or []:
        messages.append({"role": "user", "content": user_content(example["text"])})
        messages.append(
            {"role": "assistant", "content": str(example["label"])}
        )
    messages.append({"role": "user", "content": user_content(text)})
    return messages


def prompt_token_ids(tokenizer, text, few_shot=None):
    """Токены промпта с тем же шаблоном Qwen3 и выключенным thinking."""
    messages = build_messages(text, few_shot)
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer(prompt_text, add_special_tokens=False)["input_ids"]


def parse_answer(raw):
    """Первая цифра 1-5 из ответа модели; иначе None (invalid)."""
    match = re.search(r"[1-5]", raw or "")
    return int(match.group(0)) if match else None


# ------------------------------------------------------------------ устройство и память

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


def reset_peak_memory(device):
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def peak_memory_gb(device):
    if device == "cuda":
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / (1024 ** 3)
    if device == "mps":
        try:
            return max(
                torch.mps.driver_allocated_memory(),
                torch.mps.current_allocated_memory(),
            ) / (1024 ** 3)
        except Exception:
            return 0.0
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return rss / (1024 ** 3)
        return rss / (1024 ** 2)
    except Exception:
        return 0.0


# ------------------------------------------------------------------ генерация

def make_batches(lengths, max_batch, max_tokens):
    """Группирует индексы так, чтобы не превышать лимит токенов в батче."""
    batch = []
    total = 0
    for i, length in enumerate(lengths):
        if batch and (
            len(batch) >= max_batch
            or (total + length > max_tokens and length <= max_tokens)
        ):
            yield batch
            batch = []
            total = 0
        batch.append(i)
        total += length
    if batch:
        yield batch


def generate_raw(model, tokenizer, prompt_ids, device):
    """Жадная генерация не больше трёх новых токенов для списка промптов."""
    if device == "cpu":
        max_batch, max_tokens = 8, 2500
    else:
        max_batch, max_tokens = 8, 6000

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    lengths = [len(ids) for ids in prompt_ids]

    raw_answers = [""] * len(prompt_ids)
    # Сортируем по длине, чтобы в батч попадали промпты близкого размера:
    # меньше паддинга и вычислений, ответы возвращаются на исходные места.
    order = sorted(range(len(prompt_ids)), key=lambda idx: lengths[idx])
    sorted_lengths = [lengths[idx] for idx in order]
    for batch_pos in make_batches(sorted_lengths, max_batch, max_tokens):
        batch = [order[pos] for pos in batch_pos]
        max_len = max(lengths[i] for i in batch)
        input_ids = torch.full(
            (len(batch), max_len), pad_id, dtype=torch.long
        )
        attention_mask = torch.zeros(
            (len(batch), max_len), dtype=torch.long
        )
        for row, i in enumerate(batch):
            ids = torch.tensor(prompt_ids[i], dtype=torch.long)
            start = max_len - len(prompt_ids[i])
            input_ids[row, start:] = ids
            attention_mask[row, start:] = 1
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        with torch.inference_mode():
            output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
        new_tokens = output[:, max_len:].detach().cpu()
        for row, i in enumerate(batch):
            raw_answers[i] = tokenizer.decode(
                new_tokens[row], skip_special_tokens=True
            ).strip()
    return raw_answers


def evaluate_mode(
    model,
    tokenizer,
    texts,
    few_shot,
    labels,
    device,
    prompt_cache=None,
):
    """Строит промпты, генерирует ответы и считает метрики режима."""
    start = time.perf_counter()
    if prompt_cache is None:
        prompt_ids = [prompt_token_ids(tokenizer, text, few_shot) for text in texts]
    else:
        prompt_ids = prompt_cache
    prompt_tokens = float(np.mean([len(ids) for ids in prompt_ids]))

    reset_peak_memory(device)
    raws = generate_raw(model, tokenizer, prompt_ids, device)
    elapsed = time.perf_counter() - start
    memory = peak_memory_gb(device)

    predictions = [parse_answer(raw) for raw in raws]
    y_true = np.asarray(labels, dtype=int)
    # invalid — это ошибка: для accuracy/F1 подставляем класс 0 вне шкалы.
    y_pred = np.asarray(
        [pred if pred is not None else 0 for pred in predictions], dtype=int
    )

    accuracy = float(accuracy_score(y_true, y_pred))
    f1_per_class_values = f1_score(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    f1_per_class = {
        str(label): round(float(value), 6)
        for label, value in zip(LABELS, f1_per_class_values)
    }
    f1_macro = float(
        f1_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0
        )
    )

    valid_mask = np.asarray([pred is not None for pred in predictions], dtype=bool)
    if valid_mask.any():
        valid_true = y_true[valid_mask]
        valid_pred = np.asarray(
            [pred for pred in predictions if pred is not None], dtype=int
        )
        mae_stars = float(np.mean(np.abs(valid_true - valid_pred)))
    else:
        mae_stars = 0.0

    n = len(labels)
    metrics = {
        "accuracy": round(accuracy, 6),
        "f1_macro": round(f1_macro, 6),
        "f1_per_class": f1_per_class,
        "mae_stars": round(mae_stars, 6),
        "invalid": int((~valid_mask).sum()),
        "sec_per_example": round(elapsed / n, 6),
        "prompt_tokens": round(prompt_tokens, 1),
        "peak_memory_gb": round(float(memory), 3),
    }
    return metrics, raws, predictions, prompt_ids


# ------------------------------------------------------------------ основной сценарий

def main():
    parser = argparse.ArgumentParser(description="Оценка lab04: zero-shot, few-shot, LoRA adapter")
    parser.add_argument("--fast", action="store_true", help="первые 24 примера test")
    parser.add_argument("--data", default=None, help="путь к сохранённому датасету")
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    device = pick_device()
    print(f"device={device}, fast={args.fast}")

    dataset = load_georeview(args.data)
    test = dataset["test"]
    n_test = 24 if args.fast else 1000
    n_test = min(n_test, len(test))
    test_rows = [test[i] for i in range(n_test)]

    texts = [row["text"] for row in test_rows]
    labels = [int(row["label"]) + 1 for row in test_rows]
    class_counts = {
        str(label): int(sum(1 for y in labels if y == label)) for label in LABELS
    }
    few_shot_examples = select_few_shot(dataset["validation"])
    print(f"n_test={n_test}, class_counts={class_counts}")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = pick_dtype(device)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=dtype,
            attn_implementation="sdpa",
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype)
    model.to(device)
    model.eval()

    modes = {}
    predictions_by_mode = {}
    raws_by_mode = {}

    print("zero_shot...")
    zero_metrics, zero_raws, zero_preds, zero_prompt_ids = evaluate_mode(
        model, tokenizer, texts, None, labels, device
    )
    modes["zero_shot"] = zero_metrics
    raw_by_mode = {"zero_shot": zero_raws}
    pred_by_mode = {"zero_shot": zero_preds}
    print("zero_shot:", zero_metrics)

    print("few_shot...")
    few_metrics, few_raws, few_preds, _ = evaluate_mode(
        model, tokenizer, texts, few_shot_examples, labels, device
    )
    modes["few_shot"] = few_metrics
    raw_by_mode["few_shot"] = few_raws
    pred_by_mode["few_shot"] = few_preds
    print("few_shot:", few_metrics)

    adapter_ready = (
        (ADAPTER_DIR / "adapter_config.json").exists()
        and (
            (ADAPTER_DIR / "adapter_model.safetensors").exists()
            or (ADAPTER_DIR / "adapter_model.bin").exists()
        )
    )
    adapter_missing = not adapter_ready
    if adapter_ready:
        print("adapter...")
        from peft import PeftModel

        reset_peak_memory(device)
        adapter_model = PeftModel.from_pretrained(model, str(ADAPTER_DIR))
        adapter_model.to(device)
        adapter_model.eval()
        adapter_metrics, adapter_raws, adapter_preds, _ = evaluate_mode(
            adapter_model,
            tokenizer,
            texts,
            None,
            labels,
            device,
            prompt_cache=zero_prompt_ids,
        )
        modes["adapter"] = adapter_metrics
        raw_by_mode["adapter"] = adapter_raws
        pred_by_mode["adapter"] = adapter_preds
        print("adapter:", adapter_metrics)
    else:
        print(
            "adapter не найден в artifacts/adapter/: оцениваются только zero_shot и few_shot"
        )

    # metrics.json
    metrics_payload = {
        "model": MODEL_NAME,
        "dataset": DATASET_NAME,
        "n_test": n_test,
        "fast": bool(args.fast),
        "device": device,
        "class_counts": class_counts,
        "few_shot_examples": few_shot_examples,
        "modes": modes,
    }
    if adapter_missing:
        metrics_payload["adapter_missing"] = True
        metrics_payload["adapter_available"] = False
        metrics_payload["note"] = (
            "adapter не найден в artifacts/adapter/: запущен train.ipynb и "
            "положите adapter_config.json и adapter_model.safetensors в artifacts/adapter/"
        )
    else:
        metrics_payload["adapter_missing"] = False
        metrics_payload["adapter_available"] = True

    (ARTIFACTS / "metrics.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )

    # predictions.csv
    columns = [
        "idx",
        "label",
        "zero_shot",
        "few_shot",
        "adapter",
        "raw_zero_shot",
        "raw_few_shot",
        "raw_adapter",
    ]
    with open(ARTIFACTS / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        for i, label in enumerate(labels):
            row = [i, label]
            for mode in ("zero_shot", "few_shot", "adapter"):
                pred = pred_by_mode.get(mode, [None] * n_test)[i]
                row.append("" if pred is None else int(pred))
            for mode in ("zero_shot", "few_shot", "adapter"):
                raw = raw_by_mode.get(mode, [""] * n_test)[i]
                row.append(raw)
            writer.writerow(row)

    print(f"Артефакты записаны в {ARTIFACTS}")


if __name__ == "__main__":
    main()
