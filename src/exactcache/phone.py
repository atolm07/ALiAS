"""Этап 2а: телефонные книги внутри прозы PG-19 и разметка для оценки.

Текст: отрывок книги, справочник «Имя Фамилия: номер» из E записей, второй отрывок, вопросы
«The phone number of X is N.». В отличие от этапа 1, каждая запись спрашивается не больше одного
раза: иначе на повторный вопрос можно ответить копированием недавнего ответа, а не из справочника.

Оценка: вопрос засчитан, если все токены номера предсказаны верно (argmax при правильном префиксе).
"""
from __future__ import annotations

import numpy as np

from exactcache.data import FIRST, LAST, book_passage, pg19_test

KINDS = ("other", "prose", "directory", "quiz")


def make_texts(n: int, entries: int, queries: int, seed: int, part: int = 600) -> list[dict]:
    """n текстов: dict(text, spans, answers). spans — (начало, конец, вид) по символам; answers — символьные
    интервалы номеров в вопросах."""
    assert queries <= entries
    rng = np.random.default_rng(seed)
    books = [b for b in pg19_test() if len(b["text"]) >= 64_000]
    pairs = [(f, l) for f in FIRST for l in LAST]
    out = []
    for _ in range(n):
        b = books[int(rng.integers(len(books)))]
        _, p = book_passage(b["text"], 2 * part, rng)
        names = [f"{f} {l}" for f, l in (pairs[i] for i in rng.choice(len(pairs), entries, replace=False))]
        nums = [f"{rng.integers(200, 1000)}-{rng.integers(200, 1000)}-{rng.integers(0, 10000):04d}" for _ in names]
        ask = rng.choice(entries, queries, replace=False)
        text, spans, answers = "", [], []

        def add(s, kind):
            nonlocal text
            spans.append((len(text), len(text) + len(s), kind))
            text += s
        add(p[:part] + "\n\n", "prose")
        add("Phone directory:\n" + "".join(f"{a}: {x}\n" for a, x in zip(names, nums)), "directory")
        add("\n" + p[part:] + "\n\n", "prose")
        q0 = len(text)
        quiz = "Questions and answers:\n"
        for i in ask:
            line = f"The phone number of {names[i]} is "
            answers.append((q0 + len(quiz) + len(line), q0 + len(quiz) + len(line) + len(nums[i])))
            quiz += line + nums[i] + ".\n"
        add(quiz, "quiz")
        out.append(dict(text=text, spans=spans, answers=answers, book=b["title"]))
    return out


def encode(t: dict, tok, n: int) -> dict:
    """Токены (не длиннее n), вид каждого токена и позиции токенов каждого ответа."""
    enc = tok(t["text"], return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    if len(ids) > n:
        raise ValueError(f"{len(ids)} токенов > {n}")
    kind = np.zeros(len(ids), dtype=np.int64)
    for j, (a, b) in enumerate(offs):
        for s0, s1, k in t["spans"]:
            if b > a and s0 <= a < s1:
                kind[j] = KINDS.index(k)
    answers = []
    for a0, a1 in t["answers"]:
        toks = [j for j, (a, b) in enumerate(offs) if b > a and a < a1 and b > a0]
        assert toks and toks[0] > 0, "ответ должен начинаться не с первого токена"
        answers.append(toks)
    return dict(ids=np.array(ids, dtype=np.int64), kind=kind, answers=answers)
