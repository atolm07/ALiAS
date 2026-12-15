"""Тексты этапа 1: книги PG-19, код, синтетические «телефонные книги» внутри обычного текста.

Список фиксированный, всё случайное — от сида 42:
    short — 32 текста для моделей m-a-p (контекст 2048): 12 книг, 10 файлов кода, 10 телефонных книг;
    long  — 8 текстов для Qwen3.5 (8192 токена): 3 книги, 3 файла кода, 2 телефонные книги.
Тексты одни и те же для всех моделей; длина в токенах у каждого токенизатора своя, поэтому строки берём
с запасом и обрезаем при токенизации (`tokenize`).

Источники:
    книги — тестовая часть PG-19 (`emozilla/pg19`, закреплённая ревизия), отрывок с начала абзаца
            в случайном месте первой половины книги;
    код   — модули стандартной библиотеки CPython 3.12.16 (той же сборки, что в .venv), с начала файла;
    телефонные книги — отрывок книги, затем справочник «Имя Фамилия: номер», снова отрывок книги,
            затем вопросы «The phone number of … is …» по случайным записям справочника.
"""
import hashlib
import sysconfig
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SEED = 42
PG19_REPO, PG19_REV = "emozilla/pg19", "d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4"
PG19_TEST = "data/test-00000-of-00001-29a571947c0b5ccc.parquet"

# на один токен приходится 3–4,5 символа; берём строку с запасом
SETS = {
    # part — длина каждого из двух отрывков книги вокруг справочника, символов
    "short": dict(tokens=2048, chars=16_000, books=12, code=10, phone=10, part=600, entries=45, queries=60),
    "long": dict(tokens=8192, chars=60_000, books=3, code=3, phone=2, part=3_000, entries=180, queries=240),
}

FIRST = ("James Mary Robert Patricia John Jennifer Michael Linda David Elizabeth William Barbara Richard "
         "Susan Joseph Jessica Thomas Sarah Charles Karen Daniel Nancy Matthew Lisa Anthony Betty Mark "
         "Margaret Donald Sandra Steven Ashley Paul Kimberly Andrew Emily Joshua Donna Kenneth Michelle "
         "Kevin Carol Brian Amanda George Melissa Edward Deborah Ronald Stephanie").split()
LAST = ("Smith Johnson Williams Brown Jones Garcia Miller Davis Rodriguez Martinez Hernandez Lopez Gonzalez "
        "Wilson Anderson Thomas Taylor Moore Jackson Martin Lee Perez Thompson White Harris Sanchez Clark "
        "Ramirez Lewis Robinson Walker Young Allen King Wright Scott Torres Nguyen Hill Flores Green Adams "
        "Nelson Baker Hall Rivera Campbell Mitchell Carter Roberts").split()


@dataclass(frozen=True)
class Text:
    id: str        # например book03, code07, phone01
    kind: str      # book | code | phone
    source: str    # откуда взят текст
    text: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()


def pg19_test() -> list[dict]:
    """Тестовая часть PG-19: 100 книг (title, text)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(PG19_REPO, PG19_TEST, repo_type="dataset", revision=PG19_REV)
    t = pq.read_table(path).to_pydict()
    return [dict(title=a, text=b) for a, b in zip(t["short_book_title"], t["text"])]


def book_passage(book: str, chars: int, rng: np.random.Generator) -> tuple[int, str]:
    """Отрывок из `chars` символов с начала абзаца в случайном месте первой половины книги."""
    start = int(rng.integers(len(book) // 10, len(book) // 2))
    para = book.find("\n\n", start)
    start = para + 2 if 0 <= para < len(book) - chars else start
    return start, book[start:start + chars]


def stdlib_modules(min_chars: int) -> list[Path]:
    """Модули верхнего уровня стандартной библиотеки, не короче min_chars символов, по алфавиту."""
    lib = Path(sysconfig.get_paths()["stdlib"])
    return sorted(p for p in lib.glob("*.py") if len(p.read_text(errors="replace")) >= min_chars)


def phonebook(rng: np.random.Generator, entries: int, queries: int) -> tuple[str, str]:
    """Справочник и вопросы к нему. Имена не повторяются."""
    pairs = [(f, l) for f in FIRST for l in LAST]
    names = [f"{f} {l}" for f, l in (pairs[i] for i in rng.choice(len(pairs), entries, replace=False))]
    nums = [f"{rng.integers(200, 1000)}-{rng.integers(200, 1000)}-{rng.integers(0, 10000):04d}"
            for _ in names]
    book = "Phone directory:\n" + "".join(f"{n}: {x}\n" for n, x in zip(names, nums))
    ask = rng.choice(entries, queries, replace=True)
    quiz = "Questions and answers:\n" + "".join(f"The phone number of {names[i]} is {nums[i]}.\n" for i in ask)
    return book, quiz


def build_corpus(name: str) -> list[Text]:
    """Набор текстов `short` или `long`. Порядок: книги, код, телефонные книги."""
    cfg = SETS[name]
    rng = np.random.default_rng(SEED + (0 if name == "short" else 1))
    books = [b for b in pg19_test() if len(b["text"]) >= 4 * cfg["chars"]]
    order = rng.permutation(len(books))
    out: list[Text] = []
    for i in range(cfg["books"]):
        b = books[order[i]]
        start, s = book_passage(b["text"], cfg["chars"], rng)
        out.append(Text(f"book{i:02d}", "book", f"PG-19 test: {b['title']} @{start}", s))
    mods = stdlib_modules(cfg["chars"])
    for i, j in enumerate(sorted(rng.choice(len(mods), cfg["code"], replace=False))):
        out.append(Text(f"code{i:02d}", "code", f"CPython 3.12 stdlib: {mods[j].name}",
                        mods[j].read_text()[:cfg["chars"]]))
    for i in range(cfg["phone"]):
        b = books[order[cfg["books"] + i]]
        part = cfg["part"]
        s1, p1 = book_passage(b["text"], 2 * part, rng)
        directory, quiz = phonebook(rng, cfg["entries"], cfg["queries"])
        text = p1[:part] + "\n\n" + directory + "\n" + p1[part:] + "\n\n" + quiz
        out.append(Text(f"phone{i:02d}", "phone", f"PG-19 test: {b['title']} @{s1} + справочник", text))
    return out


def tokenize(texts: list[Text], tok, n: int) -> np.ndarray:
    """Первые n токенов каждого текста (с BOS, если его добавляет токенизатор): [число текстов, n]."""
    ids = []
    for t in texts:
        x = tok(t.text)["input_ids"]
        if len(x) < n:
            raise ValueError(f"{t.id}: {len(x)} токенов < {n}")
        ids.append(x[:n])
    return np.array(ids, dtype=np.int64)
