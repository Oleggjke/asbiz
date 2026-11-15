from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import time
from dataclasses import asdict, dataclass, field
from math import ceil
from typing import Any, Dict, List, Optional

from .config import RUNS
from .data import CATEGORIES, tickets
from .llm import LLM, LLMError, Usage

SHORT = (
    "Отнеси обращение в поддержку платёжного сервиса к одной категории: %s. "
    "Ответь одним словом." % ", ".join(CATEGORIES)
)

DETAILED = (
    SHORT
    + """
Правила:
- платежи: платёж не проходит, двойное списание, деньги не дошли, переводы, лимиты;
- возвраты: просьба вернуть деньги за покупку, статус возврата, спор через банк;
- доступ: вход, пароль, смена номера, блокировка, второй фактор;
- тарифы: комиссии, абонентская плата, смена тарифа, вывод выручки;
- интеграция: API, ключи, уведомления о платежах;
- другое: всё остальное; при сомнении выбирай «другое»."""
)

EXAMPLES = """

Примеры разбора
1. «Хотел перевести деньги тренеру, но выбрал его тёзку. Как вернуть перевод?»
Клиент ошибся с получателем перевода. Покупки у продавца не было.
Ответ: платежи

2. «Мастерская отменила заказ и вчера отправила деньги обратно. Когда увижу их на карте?»
Продавец уже оформил возврат за заказ. Клиент уточняет срок зачисления.
Ответ: возвраты

На новое обращение ответь только названием категории."""

THINKING = {"thinking": {"type": "enabled", "budget_tokens": 1024}}
FLOW_PER_DAY = 50_000


@dataclass
class Candidate:
    name: str
    system: str
    body: Dict[str, Any] = field(default_factory=dict)
    max_tokens: int = 16


CANDIDATES = [
    Candidate("короткая постановка", SHORT),
    Candidate("постановка с правилами", DETAILED),
    Candidate("правила + рассуждение", DETAILED, body=THINKING, max_tokens=2048),
    Candidate("правила + примеры", DETAILED + EXAMPLES),
]


@dataclass
class Row:
    id: str
    ok: bool
    failed: bool = False
    truncated: bool = False
    latency_s: float = 0.0
    ttft_s: Optional[float] = None
    usage: Usage = field(default_factory=Usage)
    prediction: Optional[str] = None


def prompt(cand: Candidate, row: Dict[str, Any]) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": cand.system},
        {"role": "user", "content": row["text"]},
    ]


def parse_category(text: str) -> Optional[str]:
    low = text.lower()
    found = [(low.find(c), c) for c in CATEGORIES if c in low]
    return min(found)[1] if found else None


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = ceil(q * len(ordered))
    return ordered[max(1, min(rank, len(ordered))) - 1]


async def run_candidate(
    llm: Any, cand: Candidate, rows: List[Dict[str, Any]], concurrency: int = 4
) -> List[Row]:
    client = llm.variant(extra_body={**llm.cfg.extra_body, **cand.body})
    gate = asyncio.Semaphore(concurrency)

    async def one(row: Dict[str, Any]) -> Row:
        async with gate:
            try:
                res = await client.astream(
                    prompt(cand, row), max_tokens=cand.max_tokens
                )
            except LLMError:
                return Row(row["id"], ok=False, failed=True)
        category = parse_category(res.text)
        return Row(
            row["id"],
            ok=category == row["gold"]["category"],
            truncated=res.truncated,
            latency_s=res.total_s,
            ttft_s=res.ttft_s,
            usage=res.usage,
            prediction=category,
        )

    return list(await asyncio.gather(*(one(r) for r in rows)))


def summarize(
    name: str, rows: List[Row], flow_per_day: int = FLOW_PER_DAY
) -> Dict[str, Any]:
    done = [r for r in rows if not r.failed]
    total = Usage()
    for r in done:
        total = total + r.usage

    def per(value):
        return value / max(1, len(done))

    latencies = [r.latency_s for r in done]
    ttfts = [r.ttft_s for r in done if r.ttft_s is not None]
    return {
        "кандидат": name,
        "точность": sum(r.ok for r in rows) / max(1, len(rows)),
        "p50, с": percentile(latencies, 0.5),
        "p95, с": percentile(latencies, 0.95),
        "первый токен p50, с": percentile(ttfts, 0.5),
        "входных на обращение": per(
            total.input_tokens + total.cache_read_tokens + total.cache_write_tokens
        ),
        "входных без кэша": per(total.input_tokens),
        "токенов на обращение": per(total.total_tokens),
        "взвешенных на обращение": per(total.weighted),
        "цена за 1000, у.е.": 1000 * per(total.cost),
        "взвешенных в месяц, млн": per(total.weighted) * flow_per_day * 30 / 1e6,
        "цена в месяц, у.е.": per(total.cost) * flow_per_day * 30,
        "с исправлениями, у.е.": monthly_cost(rows, flow_per_day),
        "обрезано": sum(r.truncated for r in done),
        "сбоев": len(rows) - len(done),
    }


def monthly_cost(rows: List[Row], flow_per_day: int = FLOW_PER_DAY) -> float:
    if not rows:
        raise ValueError("Для прогноза нужен хотя бы один результат")
    costs = [r.usage.cost for r in rows if not r.failed]
    model = sum(costs) / max(1, len(costs))
    corrections = 2 * 10 * sum(not r.ok for r in rows) / len(rows)
    return (model + corrections) * flow_per_day * 30


def table(rows: List[Dict[str, Any]]) -> str:
    heads = list(rows[0])

    def fmt(value):
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    lines += ["| " + " | ".join(fmt(r[h]) for h in heads) + " |" for r in rows]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Сравнение постановок на обращениях из dev")
    ap.add_argument("--n", type=int, default=30, help="сколько обращений из dev взять")
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument("--only", default=None, help="имя одного кандидата")
    selection.add_argument("--base", action="store_true", help="три исходных кандидата")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument(
        "--flow", type=int, default=FLOW_PER_DAY, help="обращений в день для прогноза"
    )
    args = ap.parse_args()
    if min(args.n, args.concurrency, args.flow) < 1:
        ap.error("--n, --concurrency и --flow должны быть положительными")
    rows = tickets("dev", args.n)
    pool = CANDIDATES[:3] if args.base else CANDIDATES
    chosen = [c for c in pool if args.only in (None, c.name)]
    if not chosen:
        ap.error("неизвестный кандидат: " + args.only)
    llm = LLM(cache=False)
    if not llm.cfg.api_key:
        ap.error("задайте LLM_API_KEY в .env")
    started = time.time()

    async def run_all() -> List[List[Row]]:
        return [
            await run_candidate(llm, cand, rows, args.concurrency) for cand in chosen
        ]

    results, spent = [], 0.0
    details = {}
    for cand, done in zip(chosen, asyncio.run(run_all())):
        details[cand.name] = [asdict(r) for r in done]
        spent += sum(r.usage.weighted for r in done)
        results.append(summarize(cand.name, done, args.flow))
    report = table(results)
    print(report)
    footer = (
        "\nМодель %s, обращений %d, прогноз на %d обращений в день. "
        "Время замера %.0f с, потрачено взвешенных токенов: %.0f."
        % (llm.cfg.model, len(rows), args.flow, time.time() - started, spent)
    )
    print(footer)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "s1_bench.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    (RUNS / "s1_bench.md").write_text(
        "# Замер кандидатов, %s\n\n%s\n%s\n" % (stamp, report, footer), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
