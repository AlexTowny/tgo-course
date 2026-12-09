"""Лабораторная 3. Обучение языковой модели руками.

Задание: assignments/03/README.md в репозитории курса.
Запуск: python lab03/run.py, для CI python lab03/run.py --fast.

Скрипт сам скачивает «Войну и мир», берёт BPE из лабораторной 2,
учит маленький декодер и пишет артефакты в lab03/artifacts/.
Веса модели никуда не сохраняются: их всегда можно получить повторным запуском.
"""
import argparse
import csv
import json
import math
import os
import random
import re
import time
from pathlib import Path

import requests
import torch
import torch.nn as nn
import torch.nn.functional as F


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
DEFAULT_BPE = HERE.parent / "lab02" / "artifacts" / "bpe.json"

CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)
WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")
END = "</w>"


# ------------------------------------------------------------------ данные и BPE

def load_corpus() -> str:
    response = requests.get(CORPUS_URL, timeout=120)
    response.raise_for_status()
    return response.text


def normalize(text: str) -> str:
    """Нижний регистр и ё -> е, как в лабораторных 1 и 2."""
    return text.lower().replace("ё", "е")


class BPETokenizer:
    """Применение готовых слияний из lab02 по возрастанию ранга."""

    def __init__(self, merges):
        self.merges = [tuple(pair) for pair in merges]
        self.ranks = {}
        for rank, pair in enumerate(self.merges):
            # если пара встретилась дважды, действует первый (наименьший) ранг
            self.ranks.setdefault(pair, rank)
        self.cache = {}

    def tokenize_word(self, word: str):
        cached = self.cache.get(word)
        if cached is not None:
            return cached
        symbols = list(word) + [END]
        while len(symbols) > 1:
            best_rank = None
            best_pos = None
            for i in range(len(symbols) - 1):
                rank = self.ranks.get((symbols[i], symbols[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pos = i
            if best_pos is None:
                break
            symbols[best_pos:best_pos + 2] = [
                symbols[best_pos] + symbols[best_pos + 1]
            ]
        result = tuple(symbols)
        self.cache[word] = result
        return result

    def tokenize(self, text: str):
        """Текст -> список BPE-токенов; слова границей уже содержат </w>."""
        tokens = []
        for word in WORD_RE.findall(normalize(text)):
            tokens.extend(self.tokenize_word(word))
        return tokens


class Vocabulary:
    def __init__(self, tokens):
        # Сортировка делает номера токенов воспроизводимыми между запусками.
        self.id_to_token = sorted(set(tokens))
        self.token_to_id = {
            token: i for i, token in enumerate(self.id_to_token)
        }

    def __len__(self):
        return len(self.id_to_token)

    def encode_tokens(self, tokens):
        return [self.token_to_id[token] for token in tokens]

    def decode(self, ids, strip: bool = True) -> str:
        text = "".join(
            self.id_to_token[i].replace(END, " ") for i in ids
        )
        return text.strip() if strip else text


def prepare_data(bpe, fast: bool):
    """Корпус -> обучающий и отложенный потоки номеров токенов."""
    corpus = normalize(load_corpus())
    words = WORD_RE.findall(corpus)
    if len(words) < 1000:
        raise RuntimeError("корпус подозрительно короткий")

    # Последние 10 % слов — проверка; модель их не видит.
    cut = int(len(words) * 0.9)
    train_words = words[:cut]
    val_words = words[cut:]

    # Уникальные слова токенизируем один раз: в корпусе их около 48 тысяч.
    unique_words = set(words)
    token_cache = {
        word: bpe.tokenize_word(word) for word in unique_words
    }
    all_tokens = [token for tokens in token_cache.values() for token in tokens]
    vocab = Vocabulary(all_tokens)

    def stream(part):
        ids = []
        for word in part:
            ids.extend(vocab.encode_tokens(token_cache[word]))
        return ids

    train_ids = stream(train_words)
    val_ids = stream(val_words)
    context = 128
    if len(train_ids) <= context + 1 or len(val_ids) <= context + 1:
        raise RuntimeError("в одной из частей слишком мало токенов")
    return train_ids, val_ids, vocab


# ------------------------------------------------------------------ модель

class CausalSelfAttention(nn.Module):
    """Внимание по формуле softmax(QK^T / sqrt(d_k)) V, написанное руками."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model должно делиться на n_heads")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, seq_len, d_model = x.shape
        q, k, v = self.qkv(x).split(d_model, dim=2)

        # [B, T, d] -> [B, heads, T, d_head]
        q = q.view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)
        # Causal mask: токен i не видит j > i.
        mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        scores = scores.masked_fill(mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, d_model)
        return self.proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Pre-norm блок: x + Attention(LN(x)); x + FFN(LN(x))."""

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 512,
        context: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.context = context
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(context, d_model)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                Block(d_model, n_heads, d_ff, dropout)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=True)

        self.apply(self._init_weights)
        # Небольшой разброс на старте: логиты около нуля, лосс около ln(V).
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lm_head.bias)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        batch, seq_len = idx.shape
        if seq_len > self.context:
            raise ValueError("окно длиннее контекста модели")
        positions = torch.arange(seq_len, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        return logits, loss

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ------------------------------------------------------------------ генерация

@torch.no_grad()
def generate(
    prompt,
    max_new_tokens,
    temperature=1.0,
    top_p=None,
    *,
    model,
    tokenizer,
    vocab,
    device,
):
    """Сгенерировать продолжение затравки.

    temperature=0 означает жадный выбор (argmax). top_p — nucleus sampling:
    оставляем наименьший набор самых вероятных токенов с суммой >= p.
    """
    model.eval()
    prompt_tokens = tokenizer.tokenize(prompt)
    if not prompt_tokens:
        raise ValueError("пустая затравка")
    ids = vocab.encode_tokens(prompt_tokens)
    new_ids = []

    for _ in range(max_new_tokens):
        window = ids[-model.context:]
        idx = torch.tensor([window], dtype=torch.long, device=device)
        logits, _ = model(idx)
        logits = logits[0, -1]

        if temperature == 0:
            next_id = int(torch.argmax(logits).item())
        else:
            logits = logits / temperature
            if top_p is not None:
                probs = F.softmax(logits, dim=-1)
                sorted_probs, sorted_indices = torch.sort(
                    probs, descending=True
                )
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                # Индекс первого токена, после которого масса уже >= p.
                reached = (cumulative >= top_p).nonzero()
                if reached.numel() > 0:
                    keep = int(reached[0].item()) + 1
                    filtered = torch.full_like(logits, float("-inf"))
                    filtered[sorted_indices[:keep]] = logits[
                        sorted_indices[:keep]
                    ]
                    logits = filtered
            probs = F.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())

        ids.append(next_id)
        new_ids.append(next_id)
    return new_ids


def first_repeated_quad(ids, n=4):
    """Позиция начала первой четвёрки, которая уже встречалась раньше."""
    seen = set()
    for i in range(n, len(ids) + 1):
        quad = tuple(ids[i - n:i])
        if quad in seen:
            return i - n
        seen.add(quad)
    return None


# ------------------------------------------------------------------ обучение

def make_windows(ids, context, device):
    tensor = torch.tensor(ids, dtype=torch.long)
    # Каждое окно: context входных токенов и сдвинутая на один цель.
    return tensor.unfold(0, context + 1, 1).to(device)


@torch.no_grad()
def mean_loss(model, windows, indices, context, batch_size=32):
    model.eval()
    total = 0.0
    count = 0
    for start in range(0, len(indices), batch_size):
        chunk = indices[start:start + batch_size]
        batch = windows[torch.tensor(chunk, dtype=torch.long, device=windows.device)]
        _, loss = model(batch[:, :context], batch[:, 1:])
        n_positions = batch.size(0) * context
        total += float(loss.item()) * n_positions
        count += n_positions
    model.train()
    return total / count


def save_json(name, data):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    return path


def sample_step(model, tokenizer, vocab, prompt, n_tokens, temperature, device):
    ids = generate(
        prompt,
        n_tokens,
        temperature=temperature,
        model=model,
        tokenizer=tokenizer,
        vocab=vocab,
        device=device,
    )
    # В samples.json текст включает затравку: по контракту он начинается с неё.
    prompt_ids = vocab.encode_tokens(tokenizer.tokenize(prompt))
    return vocab.decode(prompt_ids + ids)


def train(args):
    fast = args.fast
    seed = 0
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
        # На маленькой модели больше четырёх потоков обычно медленнее:
        # накладные расходы на параллельность больше самих матриц.
        torch.set_num_threads(min(4, os.cpu_count() or 1))

    bpe_path = Path(args.bpe).expanduser()
    if not bpe_path.is_absolute():
        bpe_path = (Path.cwd() / bpe_path).resolve()
    with open(bpe_path, encoding="utf-8") as f:
        bpe_report = json.load(f)
    merges = bpe_report["merges"]
    bpe = BPETokenizer(merges)
    print(f"[1] BPE: {len(merges)} слияний из {bpe_path}", flush=True)

    train_ids, val_ids, vocab = prepare_data(bpe, fast)
    print(
        f"[1] токенов: train={len(train_ids)}, val={len(val_ids)}, "
        f"словарь={len(vocab)}",
        flush=True,
    )

    context = 128
    steps = 200 if fast else 2000
    batch_size = 16 if fast else 32
    lr = 1e-3
    eval_every = 25 if fast else 100
    sample_steps = {50, 100} if fast else {100, 500}
    n_sample_tokens = 60
    n_val_windows = 20

    model = TinyGPT(
        vocab_size=len(vocab),
        d_model=128,
        n_layers=4,
        n_heads=4,
        d_ff=512,
        context=context,
        dropout=0.1,
    ).to(device)
    n_params = model.n_parameters()
    print(f"[2] параметров: {n_params:,}", flush=True)

    train_windows = make_windows(train_ids, context, device)
    val_windows = make_windows(val_ids, context, device)

    data_generator = torch.Generator().manual_seed(seed)
    val_generator = torch.Generator().manual_seed(seed + 1)
    n_train_windows = train_windows.size(0)
    n_val_windows_total = val_windows.size(0)
    val_indices = torch.randperm(
        n_val_windows_total, generator=val_generator
    )[:n_val_windows].tolist()
    train_probe_indices = torch.randperm(
        n_train_windows, generator=val_generator
    )[:n_val_windows].tolist()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0.01
    )

    curve = []
    samples = []

    def record_curve(step, train_loss, val_loss):
        curve.append(
            {
                "step": step,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
            }
        )
        print(
            f"[3] шаг {step}: train={train_loss:.4f}, val={val_loss:.4f}",
            flush=True,
        )

    def make_sample(step):
        generated = sample_step(
            model,
            bpe,
            vocab,
            "князь андрей",
            n_sample_tokens,
            temperature=0.8,
            device=device,
        )
        samples.append({"step": step, "text": generated})
        print(f"[4] образец на шаге {step}: {generated[:100]}", flush=True)

    # Шаг 0: лосс на случайных весах до первого обновления.
    torch.manual_seed(seed + 100)
    make_sample(0)
    initial_train = mean_loss(
        model, train_windows, train_probe_indices, context, batch_size
    )
    initial_val = mean_loss(
        model, val_windows, val_indices, context, batch_size
    )
    record_curve(0, initial_train, initial_val)

    train_start = time.perf_counter()
    model.train()
    running_loss = 0.0
    running_steps = 0

    for step in range(1, steps + 1):
        starts = torch.randint(
            0,
            n_train_windows,
            (batch_size,),
            generator=data_generator,
        )
        batch = train_windows[starts.to(device)]
        inputs = batch[:, :context]
        targets = batch[:, 1:context + 1]

        _, loss = model(inputs, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        running_loss += float(loss.item())
        running_steps += 1

        if step in sample_steps:
            make_sample(step)
            model.train()

        if step % eval_every == 0 or step == steps:
            train_loss = running_loss / running_steps
            val_loss = mean_loss(
                model, val_windows, val_indices, context, batch_size
            )
            record_curve(step, train_loss, val_loss)
            running_loss = 0.0
            running_steps = 0
            model.train()

    train_minutes = (time.perf_counter() - train_start) / 60.0

    # Последний образец — уже после всех обновлений.
    if steps not in sample_steps:
        make_sample(steps)
    else:
        # Если последний шаг совпал с промежуточным, он уже снят в цикле.
        pass

    # ---------------------------------------------------------- генерация
    torch.manual_seed(seed + 200)
    runs = []
    modes = [
        ("greedy", 0.0, None),
        ("t0.7", 0.7, None),
        ("t1.5", 1.5, None),
        ("top_p0.9", 1.0, 0.9),
    ]
    n_new = 40 if fast else 80
    for name, temperature, top_p in modes:
        ids = generate(
            "князь андрей",
            n_new,
            temperature=temperature,
            top_p=top_p,
            model=model,
            tokenizer=bpe,
            vocab=vocab,
            device=device,
        )
        run = {
            "name": name,
            "temperature": temperature,
            "top_p": top_p,
            "text": vocab.decode(ids),
            "ids": ids,
            "n_tokens": len(ids),
        }
        if name == "greedy":
            run["loop_start"] = first_repeated_quad(ids)
        runs.append(run)
        print(f"[5] {name}: {run['text'][:100]}", flush=True)

    config = {
        "vocab_size": len(vocab),
        "d_model": 128,
        "n_layers": 4,
        "n_heads": 4,
        "d_ff": 512,
        "context": context,
        "n_params": n_params,
        "steps": steps,
        "batch": batch_size,
        "lr": lr,
        "seed": seed,
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "bpe_merges": len(merges),
        "train_minutes": round(train_minutes, 2),
        "device": str(device),
    }
    save_json("tiny_config.json", config)
    save_json(
        "samples.json",
        {
            "prompt": "князь андрей",
            "temperature": 0.8,
            "samples": samples,
        },
    )
    save_json(
        "generation.json",
        {
            "model": "tiny",
            "prompt": "князь андрей",
            "max_new_tokens": n_new,
            "runs": runs,
        },
    )

    with open(ARTIFACTS / "train_curve.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["step", "train_loss", "val_loss"]
        )
        writer.writeheader()
        writer.writerows(curve)

    print(
        f"[done] параметров={n_params:,}, обучение={train_minutes:.2f} мин, "
        f"артефакты в {ARTIFACTS}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fast", action="store_true", help="быстрый режим для CI"
    )
    parser.add_argument(
        "--bpe",
        default=str(DEFAULT_BPE),
        help="путь к bpe.json из лабораторной 2",
    )
    args = parser.parse_args()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()
