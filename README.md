# ALiAS

Линейное внимание с правилом дельты: как дешёвая по памяти запись в состояние забирает часть выигрыша рекурсивного МНК и почему это зависит от формы ключей.

**Статья:** [`papers/anisotropy.pdf`](papers/anisotropy.pdf) — «Key Anisotropy and the Write Rule in Linear Attention: When Cheap Preconditioning Helps the Delta Rule», версия 1.0 (текст на русском, аннотация на русском и английском).

## О чём работа

Правило дельты пишет пару «ключ–значение» вдоль самого ключа и медленно учится вдоль слабых направлений второго момента ключей. Рекурсивный МНК (РМНК) пишет вдоль `P⁻¹k` и от формы ключей не зависит, но хранит матрицу `d_k × d_k` на голову. Между ними — запись вдоль `u = Mk / (kᵀMk)` с дешёвой структурой `M` и шагом от нагрузки ключа `μβg / (1 + μβg)`, `g = kᵀMk`; при точной `M` и `μ = 1` это РМНК.

Выигрыш РМНК над дельтой раскладывается на две части:
- **выравнивание спектра** — путь от дельты до эталона, который пишет вдоль `R⁻¹k` при известном втором моменте `R`;
- **развязка пар** — путь от эталона до РМНК: новая пара не задевает уже записанные.

Дешёвая `M` берёт выравнивание, если её структура совпадает с формой ключей; правило по накопленным суммам с шагом от нагрузки захватывает ещё и часть развязки.

| форма ключей | что в спектре `R` | структура `M` | память сверх состояния, `d_k = 32` |
|---|---|---|---|
| по осям | собственные векторы — оси | диагональ | 32 |
| общая составляющая | один выброс вдоль среднего ключа | диагональ + ранг 1 по среднему (Д15) | 65 |
| несколько сильных направлений | `r₀` равных выбросов | диагональ остатка + ранг `r ≥ r₀` | 164 при `r = 4` |
| окна временного ряда | тёплицева матрица | ДКП + диагональ | 32 |
| произвольный поворот | плавный спектр в своём базисе | дешёвой нет | — |
| ориентир | — | точный РМНК | 528 |

## Главные результаты

- **In-context regression без обучения** (17 форм ключей, `d_k = 32`). Структура, совпавшая с формой ключей, проходит весь путь до эталона и дальше: доля пути 1,06–1,60. Чужая структура даёт мало, но при подобранных параметрах ни в одной из 102 ячеек не хуже дельты больше чем на 5%.

  ![Доля пути по формам ключей и структурам](results/icl_regression/map_f.png)

- **Ключи обученных моделей сильно анизотропны** (медианы по головам):

  | модель | `d_k` | голов | доля среднего ключа в `‖k‖²` | осевость | число обусловленности |
  |---|---|---|---|---|---|
  | DeltaNet 340M | 128 | 192 | 0,32 | 0,75 | 1,1·10⁸ |
  | Qwen3.5-0.8B | 128 | 288 | 0,41 | 0,46 | 4,8·10⁵ |
  | GDN 340M | 256 | 96 | 0,24 | 0,33 | 2,1·10⁷ |

- **Те же правила на ключах обученных моделей.** Лучшая из двух структур с памятью `O(d_k)` (диагональ или Д15) проходит 0,67 [0,65; 0,70] пути до РМНК у DeltaNet 340M, 0,37 у Qwen3.5-0.8B и 0,27 у GDN 340M; подбор выбирает Д15 у 97–100% голов.
- **Обученный однослойный блок** с такой записью снижает риск в 3,5–5,1 раза против такого же блока с правилом дельты. На ключах голов DeltaNet 340M обученный слой с Д15 снижает риск примерно втрое (медиана отношения по головам 0,32).
- **MQAR, малый слой с нуля:** Д15 с шагом от нагрузки сдвигает порог `N90` на 10,8 пары (+14%, три сида из трёх).
- **Языковые модели — выигрыша пока нет.** В готовой DeltaNet 340M новая запись без обучения вредит, после короткого дообучения модель остаётся на дельте. Малая модель с нуля (12,5 млн параметров, PG-19) на повторах с редкой парой лучше дельты на 2,12% [−3,86; +0,13], но на всех токенах хуже на 1,35%; повторный опыт с обучаемым множителем шага (ЯМ2, `results/lm_small2/`) критерий тоже не выполнил: на всех токенах около +0,7%.

Выигрыш наблюдается прежде всего там, где ответ читается из памяти.

## Этапы

У каждого этапа критерий записан до запуска; итог отмечен как есть, в том числе отрицательный.

| этап | вопрос | критерий | данные |
|---|---|---|---|
| РК-А | Какую часть пути от дельты к точному правилу проходят дешёвые структуры при разных формах ключей, без обучения? | выполнен в 3 семействах из 3 | `results/icl_regression/` |
| РК-Б | Сохраняется ли выигрыш в обученном однослойном слое? | выполнен: в 2 семействах из 3 в исходной постановке, в третьем — после её починки | `results/icl_trained_v2/`, `results/icl_trained_v2_qkx/` |
| РК-В | То же на настоящих ключах DeltaNet 340M | выполнен | `results/icl_trained_real/`, `results/icl_trained_real_log/` |
| ПМ, ПМ2 | Прибавляет ли шаг от нагрузки ёмкость слою, обученному с нуля на MQAR? | выполнен: +10,8 пары | `results/precond_mqar/`, `results/precond_mqar2/` |
| ПЗ | Улучшает ли новая запись готовую DeltaNet 340M без обучения? | не выполнен: вредит | `results/precond_deltanet/` |
| ПД | А после короткого дообучения? | не выполнен: модель остаётся на дельте | `results/precond_finetune/` |
| ЯМ, ЯМ2 | Помогает ли шаг от нагрузки малой языковой модели? | не выполнен | `results/lm_small/`, `results/lm_small2/` |

## Сторонняя линия: точный кэш

С этого исследование началось: маленький точный softmax-кэш на `m` пар «ключ–значение» рядом с рекуррентным состоянием Gated DeltaNet, пары из кэша в состояние не пишутся. Черновик статьи — [`papers/cache.pdf`](papers/cache.pdf) (Draft). Коротко:
- выигрыш кэша на голове задаётся хвостом невязок (закон доли хвоста), а на обычном тексте хвост мал — 3–7% энергии в 32 парах;
- на MQAR кэш сдвигает порог ёмкости, но при равной памяти выгоднее больший `d_k`;
- в готовую GDN 1.3B кэш без обучения не встраивается;
- у нагруженных голов ошибка чтения с РМНК в 2–3 раза ниже, чем с дельтой: правило записи важнее правила выбора пар — отсюда основная линия.

Данные — `results/stage1/`, `results/stage4a/`, `results/stage2a/`, `results/audit/`, `results/paper_cache/`.

## Что уже сделано другими

По обзорам литературы 10–12 декабря 2026:
- связка «диагональ + шаг от нагрузки» опубликована в Kalman Delta Networks (arXiv 2609.07816);
- диагональная запись по накопленным квадратам ключей есть в Preconditioned DeltaNet (2604.21100) и IA-DeltaNet (2611.34985);
- матрица «диагональ + ранг 1 по среднему» известна как квазидиагональная метрика (Ollivier, 1303.0818).

Новизну правила проект не заявляет. Его содержание — разложение выигрыша на две части, карта «структура × форма ключей» и проверки: где такая запись помогает (регрессия в контексте, MQAR) и где нет (готовая модель, язык).

## Устройство репозитория

- `papers/` — статьи в PDF: `anisotropy.pdf` (версия 1.0) и `cache.pdf` (черновик). Исходники статей не публикуются.
- `src/exactcache/` — код:
  - `precond.py` — правила записи: предобусловливание, шаг от нагрузки, блочное ядро;
  - `icl.py`, `icl_train.py` — регрессия в контексте: правила без обучения (РК-А) и обучаемый однослойный слой (РК-Б, РК-В);
  - `mqar.py` — MQAR; `lm.py` — малая языковая модель;
  - `gdn.py` — эталонная рекурсия Gated DeltaNet; `models.py` — готовые модели с закреплёнными ревизиями; `compat.py` — совместимость с RTX 50xx;
  - линия кэша: `data.py`, `dump.py`, `sim.py`, `offline.py`, `diagnostics.py`, `cachelayer.py`, `retrofit.py`, `phone.py`, `toy.py`.
- `scripts/` — запуск опытов: `icl_*.py`, `precond_*.py`, `lm_small*.py` — основная линия; `stage*.py` — линия кэша; `paper_*.py` и `figures*.py` — числа и рисунки статей; `audit_*.py`, `explore_*.py`, `bench_*.py` — сверка теории, разведка, замеры скорости.
- `checks/` — численные проверки формул (`check_anisotropy.py`, `check_precond.py` и др.) и сверка чисел статей со сводками (`check_paper_*.py`; сверка с текстом статьи без её исходников пропускается).
- `tools/` — numpy-игрушки линии кэша и их таблицы (`tools/data/`).
- `tests/` — тесты `pytest`.
- `results/` — журнал запусков `experiments.csv`, сводные таблицы этапов и рисунки. Сводки этапов РК-А, РК-Б и РК-В — `summary.md` в их папках.

Выгрузки тензоров и чекпойнты пишутся в `data/` и в репозиторий не входят.

## Как устроена проверка

- **Критерий до запуска.** Отличия от записанного протокола перечислены в сводках этапов и в приложении статьи.
- **Сравнения парные:** на одних и тех же данных, текстах и сидах; значимость — бутстреп по текстам или последовательностям (1000 повторов, 95% ДИ), сид 42.
- **Каждая формула проверена численно** в fp64 до того, как попала в текст (`checks/`).
- **Готовые модели — через перехват ядра** `chunk_gated_delta_rule` (flash-linear-attention): выход слоя пересчитывается по выгрузке с ошибкой ~10⁻³ в fp32.
- **Журнал запусков** — `results/experiments.csv`: один запуск — одна строка.
- **Железо** — один ноутбук: RTX 5070 Laptop, 8 ГБ.

## Воспроизведение

Окружение:

```bash
uv venv .venv --python cpython-3.12.16 --managed-python
uv pip install --python .venv/bin/python torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/bin/python -r requirements.txt
PYTHONPATH=src .venv/bin/python scripts/download_models.py   # модели, ~12 ГБ
.venv/bin/python -m pytest                                    # тесты и проверки формул; долгие — pytest -m slow
```

Числа, рисунки и проверки статьи об анизотропии (на процессоре, нужны выгрузки в `data/`):

```bash
export CUDA_VISIBLE_DEVICES= PYTHONPATH=src
.venv/bin/python scripts/paper_anisotropy.py reference
.venv/bin/python scripts/paper_anisotropy.py all
.venv/bin/python scripts/figures_anisotropy.py
.venv/bin/python -m pytest checks/check_anisotropy.py checks/check_precond.py checks/check_paper_anisotropy.py
```

Опыты основной линии. Ниже — главные команды; полный порядок режимов и ключей описан в начале каждого скрипта.

```bash
# ПЗ: готовая DeltaNet 340M без обучения (около 20 минут)
PYTHONPATH=src .venv/bin/python scripts/precond_deltanet.py run --E 2
PYTHONPATH=src .venv/bin/python scripts/precond_deltanet.py report

# ПД: короткое дообучение (около 2 часов на вариант)
PYTHONPATH=src .venv/bin/python scripts/precond_finetune.py data
PYTHONPATH=src .venv/bin/python scripts/precond_finetune.py train dlr1n
PYTHONPATH=src .venv/bin/python scripts/precond_finetune.py report

# ПМ и ПМ2: слой с нуля на MQAR
PYTHONPATH=src .venv/bin/python scripts/precond_mqar.py grid --rules delta
PYTHONPATH=src:scripts .venv/bin/python scripts/precond_mqar2.py grid --part lr

# ЯМ: малая языковая модель на PG-19
PYTHONPATH=src .venv/bin/python scripts/lm_small.py data
PYTHONPATH=src .venv/bin/python scripts/lm_small.py train delta --seed 42

# РК-А: регрессия в контексте без обучения; настоящие ключи — из выгрузок этапа 1
PYTHONPATH=src .venv/bin/python scripts/icl_regression.py run
PYTHONPATH=src .venv/bin/python scripts/icl_regression.py real --model deltanet-340m
PYTHONPATH=src .venv/bin/python scripts/icl_regression.py report

# РК-Б: обученный слой; --v2 — вопросы только читают, --qkx — ключ и запрос только из x
PYTHONPATH=src .venv/bin/python scripts/icl_trained.py --v2 grid --rules delta
PYTHONPATH=src .venv/bin/python scripts/icl_trained.py --v2 --qkx grid --rules delta
PYTHONPATH=src .venv/bin/python scripts/icl_trained.py --v2 report

# РК-В: обученный слой на ключах DeltaNet 340M; первый запуск — опорные значения и К3, затем перезапуск (--logloss)
PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py reference
PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py pilot
PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py --logloss grid --rules delta
PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py --logloss seeds --rules delta
PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py --logloss grid --rules dlr1
PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py --logloss seeds --rules dlr1
PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py --logloss mix
PYTHONPATH=src .venv/bin/python scripts/icl_trained_real.py --logloss report
```

Линия кэша:

```bash
# этап 1 и сверка теории: выгрузка голов, моделирование правил, закон доли хвоста
PYTHONPATH=src .venv/bin/python scripts/stage1_dump.py gdn-340m
PYTHONPATH=src .venv/bin/python scripts/stage1_sim.py gdn-340m --core
PYTHONPATH=src .venv/bin/python scripts/stage1_report.py gdn-340m
PYTHONPATH=src .venv/bin/python scripts/audit_offline.py gdn-340m
PYTHONPATH=src:scripts .venv/bin/python scripts/audit_report.py

# этап 4а: MQAR (около 7 часов видеокарты на всю сетку)
PYTHONPATH=src .venv/bin/python scripts/stage4a_mqar.py grid --steps 20000 --layers 1
PYTHONPATH=src .venv/bin/python scripts/stage4a_report.py

# этап 2а: кэш в готовой GDN 1.3B (около 10 минут)
PYTHONPATH=src .venv/bin/python scripts/stage2a_phone.py run --E 5
PYTHONPATH=src .venv/bin/python scripts/stage2a_phone.py report
PYTHONPATH=src .venv/bin/python scripts/explore_stage2a_oracle.py

# рисунки линии кэша; с ключом --tables сначала пересчитываются сводные таблицы рисунков из data/
PYTHONPATH=src .venv/bin/python scripts/figures.py
```

## Лицензия

Код и документы — под лицензией MIT (`LICENSE`).
