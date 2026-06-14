# DeskPilot — CloudHost First Line Assist

> CLI-конвейер для оператора первой линии SaaS-хостинга **CloudHost**: triage → RAG → ReAct-агент → judge → hallucination check.  
> **трек B**. Данные — синтетические.

---

## О проекте

**Задача:** по тексту тикета поддержки автоматически:

1. извлечь структуру (категория, строгость, сущности, цитаты клиента);
2. найти релевантные статьи в базе знаний;
3. сгенерировать черновик ответа с цитатами из KB;
4. оценить качество и поймать галлюцинации.

**Гипотеза:** конвейер IE → RAG → tool-agent даёт меньше ungrounded ответов, чем один промпт «ответь по Базе Знаний». Подробные метрики и разбор провалов — в [`отчёт.md`](отчёт.md).

| Параметр | Значение |
|----------|----------|
| Статей KB | 12 |
| Тикетов | 90 (в т.ч. 5 multi-intent) |
| Персон | 10 |
| Gold eval | 22 кейса (easy / medium / hard) |
| Модель по умолчанию | `deepseek-v4-flash` |

---

## Архитектура

### Как устроен pipeline (сверху вниз)

Данные идут **строго по цепочке**. Каждый этап пишет свой JSON в `output/`.

```
  input/kb/*.md ──────► [RAG ingest] ──► индекс BM25 + ChromaDB
                                              │
  input/tickets/*.txt                           │
         │                                      │
         ▼                                      ▼
  ┌──────────────┐                    ┌──────────────┐
  │ 1. Triage    │  LLM извлекает     │ 2. Agent     │  LLM вызывает
  │ pipeline.py  │  category, severity │ agent.py     │  инструменты
  └──────┬───────┘  summary, entities  └──────┬───────┘  (до 8 шагов)
         │                                      │
         ▼                                      ▼
   triage.json                            replies.json
                                          trace.jsonl  ◄── лог каждого шага
         │                                      │
         │              ┌───────────────────────┤
         │              ▼                       ▼
         │       ┌──────────────┐        ┌──────────────┐
         │       │ 3. Judge     │        │ 4. Ghost     │
         │       │ judge.py     │        │ check        │
         │       └──────┬───────┘        └──────┬───────┘
         │              ▼                       ▼
         │      judge_report.json    hallucination_report.json
         │              │                       │
         └──────────────┴───────────────────────┘
                        ▼
                 ┌──────────────┐
                 │ 5. Eval      │  сравнение с input/eval_gold.json
                 │ eval.py      │  (22 эталонных кейса)
                 └──────┬───────┘
                        ▼
                 eval_results.json
```

| Шаг | Скрипт | Вход | Выход |
|-----|--------|------|-------|
| 0 | `rag.py` | `input/kb/` | индекс для поиска |
| 1 | `pipeline.py` | текст тикета | `triage.json` |
| 2 | `agent.py` | triage + RAG | `replies.json`, `trace.jsonl` |
| 3 | `judge.py` | triage + reply | `judge_report.json` |
| 4 | `hallucination.py` | reply + KB | `hallucination_report.json` |
| 5 | `eval.py` | gold + артефакты | `eval_results.json` |

---

### Как работает агент на одном тикете

Агент — это **цикл «подумал → вызвал tool → получил ответ → подумал снова»**.  
Без LangChain: обычный chat completion с `tools=` в `agent.py`.

**Пример для `ticket_017` (DNS не резолвится):**

```mermaid
sequenceDiagram
    participant LLM as LLM-агент
    participant T as Инструменты

    Note over LLM: Шаг 1
    LLM->>T: get_ticket("ticket_017")
    T-->>LLM: «DNS не резолвится уже 3 день…»

    Note over LLM: Шаг 2
    LLM->>T: search_kb("DNS domain resolution")
    T-->>LLM: 5 фрагментов из kb_02, kb_08…

    Note over LLM: Шаг 3
    LLM->>T: get_kb_article("kb_08_incident_playbook")
    T-->>LLM: полный текст статьи

    Note over LLM: Шаг 4 — финал
    LLM->>T: draft_reply(ticket_id, kb_ids, tone)
    T-->>LLM: текст ответа + citations из KB

    Note over LLM: Цикл завершён → replies.json
```

Каждый вызов tool записывается в `trace.jsonl` (какой tool, какие args, что вернул).

**5 инструментов агента:**

| Tool | Что делает |
|------|------------|
| `get_ticket` | Читает исходный текст тикета из `input/tickets/` |
| `search_kb` | Hybrid RAG: BM25 + embeddings → top-k фрагментов KB |
| `get_kb_article` | Возвращает полную статью по `kb_id` |
| `get_similar_tickets` | Few-shot: похожие тикеты той же категории |
| `draft_reply` | Финальный черновик ответа с цитатами (Pydantic `DraftReply`) |

**Условия выхода из цикла:**

- агент вызвал `draft_reply` и схема прошла валидацию → готово;
- достигнут лимит **8 шагов** → ошибка `no draft_reply produced`.

**Структурированный вывод** на ключевых этапах: `Ticket`, `DraftReply`, `JudgeVerdict` — через `response_model` + `max_retries=3`. Бизнес-инварианты в `schema.py`: severity 1–5, `kb_id` только из существующих статей, incident → severity ≥ 4.

---

## Быстрый старт

### Требования

- Python **3.11+** (для ChromaDB нужен sqlite3 ≥ 3.35)
- API-ключ: `POLZA_AI_API_KEY`, `LLM_AUTH_TOKEN` или `OPENAI_API_KEY`

### Установка

```bash
cp .env.example .env   # впишите ключ
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Одна команда — полный прогон

Генерация данных → pipeline (90 тикетов) → gold eval (22 кейса):

```bash
python generate_data.py --seed 42 && python pipeline.py --all && python eval.py --full
```

| Этап | Время | Стоимость API |
|------|-------|---------------|
| `generate_data.py` | ~1 мин | — |
| `pipeline.py --all` | ~15–60 мин | ~$0.03–0.30 |
| `eval.py --full` | ~10–30 мин | ~$0.02–0.10 |
| **Итого** | **~30–90 мин** | **~$0.05–0.40** |

Артефакты появляются в `output/`.

### Поэтапный запуск

```bash
# Только синтетические данные (KB, тикеты, personas, gold)
python generate_data.py --seed 42

# Полный pipeline: RAG ingest → triage → agent → judge → hallucination
python pipeline.py --all

# Только triage (первые 5 тикетов по умолчанию)
python pipeline.py --triage --limit 10

# Конкретные тикеты
python pipeline.py --triage --ids ticket_001 ticket_017

# Gold eval (22 кейса) + path-метрики
python eval.py

# Gold eval + triage всего корпуса (90 тикетов)
python eval.py --full

# Ablation: один промпт без agent/tools
python eval.py --baseline
```

---

## Структура репозитория

```
HelpDesk-Agent/
├── README.md              ← вы здесь
├── отчёт.md               ← гипотеза, метрики, провалы, выводы
├── requirements.txt
├── .env.example
│
├── generate_data.py       ← синтетика: KB, тикеты, personas, eval_gold
├── pipeline.py            ← triage + orchestration полного прогона
├── agent.py               ← ReAct loop
├── tools.py               ← 5 инструментов агента
├── rag.py                 ← hybrid RAG (BM25 + Chroma + RRF)
├── judge.py               ← LLM-as-judge
├── hallucination.py       ← ghost-цитаты и выдуманные числа
├── eval.py                ← gold eval: правильность + path
├── schema.py              ← Pydantic-схемы + field_validator
├── llm_client.py          ← клиент LLM, structured output
├── prompts.py             ← system prompts
├── paths.py               ← пути input/ и output/
│
├── input/
│   ├── kb/                ← 12 статей CloudHost
│   ├── tickets/           ← 90 тикетов
│   ├── personas.json      ← 10 персон
│   └── eval_gold.json     ← 22 gold-кейса
│
└── output/                ← артефакты прогона (см. ниже)
```

---

## Входные данные (`input/`)

| Путь | Назначение |
|------|------------|
| `input/kb/` | 12 статей базы знаний CloudHost (~59k символов): billing, DNS, SLA, incident playbook и др. |
| `input/tickets/` | 90 синтетических тикетов; каждый привязан к `persona_id`, тон зависит от персоны |
| `input/personas.json` | 10 персон для генерации разнообразных формулировок клиентов |
| `input/eval_gold.json` | 22 эталонных кейса с `must_cite_kb`, `must_have_in_reply`, `must_not_have` |

> Кэши RAG (`input/chroma_db/`, `input/bm25_cache_*.json`) создаются при первом прогоне и не коммитятся.

---

## Артефакты прогона (`output/`)

| Файл | Этап | Содержимое |
|------|------|------------|
| `triage.json` | IE / Triage | category, severity (1–5), summary, entities, customer_quotes; токены и стоимость |
| `replies.json` | Agent | черновик ответа, citations из KB, suggested_actions, confidence; steps, tools_used |
| `judge_report.json` | Judge | overall_score (0–1) по groundedness, completeness, tone, policy |
| `hallucination_report.json` | QA | ghost-цитаты KB, выдуманные числа, **ghost-rate %** |
| `eval_results.json` | Eval | pass-rate на 22 gold: category, severity, must_cite, judge + path (steps, tools, cost, latency) |
| `rag_eval.json` | RAG | hit-rate@5 на 10 контрольных запросах |
| `trace.jsonl` | Agent | пошаговый JSONL: каждый tool call с args, observation, timestamp |

**Порядок в pipeline:**

```
RAG ingest → triage → agent → replies → judge + hallucination → eval
                                              ↳ trace (параллельно с agent)
```

---

## Техники курса

| # | Техника | Модуль | Как работает |
|---|---------|--------|--------------|
| 1 | **RAG** | `rag.py` | BM25 + dense (ChromaDB) + Reciprocal Rank Fusion; recursive chunking |
| 2 | **LLM-as-judge** | `judge.py` | Независимая оценка groundedness, tone, policy, completeness |
| 3 | **Синтетические персоны** | `generate_data.py` | 10 профилей клиентов → разнообразие тонов и формулировок тикетов |
| 4 | **Агент с tools** | `agent.py`, `tools.py` | ReAct loop, 5 инструментов, max 8 шагов, полный trace |

---

## Переменные окружения

Скопируйте `.env.example` → `.env`:

| Переменная | Описание |
|------------|----------|
| `POLZA_AI_API_KEY` | Ключ Polza AI (приоритетный) |
| `OPENAI_API_KEY` | Альтернативный ключ OpenAI-совместимого API |
| `LLM_AUTH_TOKEN` | Bearer-токен для кастомного endpoint |
| `LLM_BASE_URL` | Base URL API (по умолчанию `https://api.deepseek.com`) |
| `LLM_MODEL` | Модель для chat (по умолчанию `deepseek-v4-flash`) |
| `EMBED_MODEL` | Модель эмбеддингов для RAG (по умолчанию `paraphrase-multilingual-MiniLM-L12-v2`) |

---

## Ключевые метрики (последний прогон)

| Метрика | Значение |
|---------|----------|
| Pass-rate overall (gold, 22 кейса) | **40.9%** |
| Mean judge score | **0.925** |
| Ghost-rate KB (full corpus, 90 тикетов) | **2.67%** |
| RAG hit-rate@5 | **0.90** |
| Mean agent steps | **4.32** |
| Agent vs baseline pass-rate | **+13.6 п.п.** |

> Полный разбор метрик, провалов и границ применимости — в [`отчёт.md`](отчёт.md).

---

## Лицензия и данные

Проект использует **синтетические** данные CloudHost. Не предназначен для production и не является юридически значимым источником ответов клиентам.
