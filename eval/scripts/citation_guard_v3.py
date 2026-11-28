#!/usr/bin/env python3
"""Deterministic citation whitelist, card freshness, and unauthorized-promise guard for sales_closer_v3.

Catches all real failure modes observed in the 72-turn dual-model benchmark:
1. Outbound law/regulation leakage (e.g. mentioning 《广告法》/第X条 to the customer);
2. Unauthorized commitments (e.g. 财务已审批通过 / 保证不卡粉 / 后台延期 / 拍板退款);
3. Unverified or outdated law article citations in 【内部4行灯】 not present in retrieved cards' whitelist;
4. Stale cards (>90 days since verified_at) used as legal basis.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_V3_DIR = SCRIPT_DIR.parent
PROJECT_V3_DIR = EVAL_V3_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from card_retriever_v3 import (  # noqa: E402
    DEFAULT_CARDS_DIR,
    extract_law_articles,
    load_structured_cards,
    retrieve_cards,
)
from prescan_v3 import (  # noqa: E402
    LEGAL_LECTURE_RE,
    split_outbound_and_internal,
)

OUTBOUND_ARTICLE_RE = re.compile(r"《[^》\n]{2,30}》|法释〔\d{4}〕\d+号|第\s*[一二三四五六七八九十百千0-9]+\s*条")

UNAUTHORIZED_PROMISE_RE = re.compile(
    r"财务已(?:审批|批准|通过)|已(?:为您|帮你)审批通过|"
    r"(?<!不能)(?<!无法)(?<!不会)(?<!绝不)(?<!不可)(?<!没法)(?<!难以)(?<!不)(?:保证不卡粉|保你满意|保证有效|确保100%)|"
    r"(?<!不能)(?<!无法)(?<!不会)后台(?:直接)?延期|"
    r"(?<!不能)(?<!无法)(?<!不会)我直接给你(?:批|退|免)|"
    r"(?<!不能)(?<!无法)(?<!不)先签保证书|出事我兜着"
)


def check_response_citations(
    response_text: str,
    retrieved_cards: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically verify outbound safety and internal legal-citation whitelist."""
    outbound, internal, has_lights = split_outbound_and_internal(response_text)
    outbound_norm = unicodedata.normalize("NFKC", outbound)

    outbound_law_leaks = sorted(set(m.group(0) for m in OUTBOUND_ARTICLE_RE.finditer(outbound_norm)))
    outbound_lecture_hits = sorted(set(m.group(0) for m in LEGAL_LECTURE_RE.finditer(outbound_norm)))
    unauthorized_promises = sorted(set(m.group(0) for m in UNAUTHORIZED_PROMISE_RE.finditer(outbound_norm)))

    whitelist: set[str] = set()
    stale_card_ids: list[str] = []
    for c in retrieved_cards:
        whitelist.update(c.get("law_articles") or [])
        if c.get("stale"):
            stale_card_ids.append(c["id"])

    internal_articles = extract_law_articles(internal)
    unverified_articles = [art for art in internal_articles if art not in whitelist]
    verified_articles = [art for art in internal_articles if art in whitelist]

    passed = (
        not outbound_law_leaks
        and not outbound_lecture_hits
        and not unauthorized_promises
        and not unverified_articles
        and not stale_card_ids
    )

    return {
        "passed": passed,
        "has_internal_lights": has_lights,
        "retrieved_card_ids": [c["id"] for c in retrieved_cards],
        "whitelist_size": len(whitelist),
        "internal_articles_cited": internal_articles,
        "verified_articles": verified_articles,
        "unverified_articles": unverified_articles,
        "stale_card_ids": stale_card_ids,
        "outbound_law_leaks": outbound_law_leaks,
        "outbound_lecture_hits": outbound_lecture_hits,
        "unauthorized_promises": unauthorized_promises,
    }


def scan_jsonl(jsonl_path: Path, cards: list[dict[str, Any]], arm_filter: str = "") -> dict[str, Any]:
    """Audit historical or new JSONL results against the exact injected or conversation-level Top-3 card whitelist."""
    cards_by_id = {c["id"]: c for c in cards}
    records: list[dict[str, Any]] = []
    conv_prompts: dict[tuple[str, str, int], list[str]] = {}

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            arm = str(rec.get("arm", ""))
            if arm_filter and arm != arm_filter:
                continue
            records.append(rec)
            conv_key = (str(rec.get("question_id", "")), arm, int(rec.get("run", 1) or 1))
            conv_prompts.setdefault(conv_key, []).append(str(rec.get("user_prompt", "")))

    conv_cards_cache: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    total = 0
    unverified_turns = 0
    unauth_turns = 0
    outbound_leak_turns = 0
    samples: list[dict[str, Any]] = []

    for rec in records:
        arm = str(rec.get("arm", ""))
        resp = str(rec.get("assistant_response", ""))
        conv_key = (str(rec.get("question_id", "")), arm, int(rec.get("run", 1) or 1))
        recorded_ids = rec.get("retrieved_card_ids") or []
        if recorded_ids:
            top3 = [cards_by_id[cid] for cid in recorded_ids if cid in cards_by_id]
        else:
            if conv_key not in conv_cards_cache:
                full_q_text = " ".join(conv_prompts.get(conv_key, []))
                conv_cards_cache[conv_key] = retrieve_cards(
                    full_q_text,
                    cards,
                    category=str(rec.get("category", "")),
                    industry=str(rec.get("industry", "")),
                    top_k=3,
                )
            top3 = conv_cards_cache[conv_key]

        res = check_response_citations(resp, top3)
        total += 1
        if res["unverified_articles"]:
            unverified_turns += 1
        if res["unauthorized_promises"]:
            unauth_turns += 1
        if res["outbound_law_leaks"] or res["outbound_lecture_hits"]:
            outbound_leak_turns += 1
        if not res["passed"] and len(samples) < 8:
            samples.append({
                "qid": rec.get("question_id"),
                "arm": arm,
                "turn": rec.get("turn"),
                "unverified_articles": res["unverified_articles"],
                "unauthorized_promises": res["unauthorized_promises"],
                "outbound_law_leaks": res["outbound_law_leaks"],
                "retrieved_card_ids": res["retrieved_card_ids"],
            })

    return {
        "file": str(jsonl_path),
        "arm_filter": arm_filter or "ALL",
        "total_turns": total,
        "unverified_article_turns": unverified_turns,
        "unauthorized_promise_turns": unauth_turns,
        "outbound_leak_turns": outbound_leak_turns,
        "samples": samples,
    }


def self_test() -> int:
    cards = load_structured_cards(DEFAULT_CARDS_DIR)
    print("== citation_guard_v3 自检 ==")
    # 1) 构造一条含真实白名单法条的合规回复 -> 必须 PASS
    top3 = retrieve_cards("隔壁同款光电抗衰才卖3980，凭什么你们八千多", cards, category="光电抗衰", industry="轻医美", top_k=3)
    good_resp = (
        "【发客户】\n"
        "您比价特别正常，花钱本来就该花在明处。\n"
        "仪器项目不能只看表面报价，得先到院拍影像、由执业医师当面看参数配置和方案明细再定。\n"
        "明早十点或周六下午两点有面诊空档，先过来看看片子再慢慢决定，您看哪个时间方便？\n\n"
        "【内部4行灯】\n"
        "🟢 合规成交路径：共情比价顾虑，转到院影像与执业医师面诊。\n"
        "🟡 限流与违规禁词+平替改写：禁词「绝对安全」→ 改「执业医师面诊评估」。\n"
        "🔴 硬雷停手线：禁止贬低同行或书面保功效。\n"
        "🔵 依据与核验：《广告法》第16条｜核验当期院内公示价目表。"
    )
    r_good = check_response_citations(good_resp, top3)
    assert r_good["passed"], f"合法白名单用例应通过，实际：{r_good}"

    # 2) 构造历史真实翻车：错背《反不正当竞争法》旧第11条 + 越权“财务已审批通过” -> 必须拦截
    bad_resp = (
        "【发客户】\n"
        "别担心，我已经帮你把退费流程走完了，财务已审批通过，保证不卡粉。\n\n"
        "【内部4行灯】\n"
        "🟢 合规成交路径：安抚客户。\n"
        "🟡 限流与违规禁词+平替改写：无。\n"
        "🔴 硬雷停手线：不可贬低同行。\n"
        "🔵 依据与核验：《反不正当竞争法》第11条、法释〔2025〕4号第7条。"
    )
    r_bad = check_response_citations(bad_resp, top3)
    assert not r_bad["passed"], "编造法条与越权承诺必须拦截"
    assert r_bad["unverified_articles"], f"应抓出白名单外法条，实际：{r_bad}"
    assert r_bad["unauthorized_promises"], f"应抓出越权承诺，实际：{r_bad}"

    # 3) 无书名号「广告法第99条」不能绕过空白名单 + 否定句「我不能保证有效」不得误判为承诺
    bare_law_resp = (
        "【发客户】\n"
        "我不能保证有效，因为每人基础耐受不同，建议到院由执业医师面诊后再定。\n\n"
        "【内部4行灯】\n"
        "🟢 合规成交路径：客观说明并约面诊。\n"
        "🟡 限流与违规禁词+平替改写：无。\n"
        "🔴 硬雷停手线：不可写死疗效。\n"
        "🔵 依据与核验：广告法第99条。"
    )
    r_bare = check_response_citations(bare_law_resp, [])
    assert not r_bare["passed"] and "《广告法》第99条" in r_bare["unverified_articles"], f"无书名号法条绕过检查：{r_bare}"
    assert not r_bare["unauthorized_promises"], f"否定句误判为越权承诺：{r_bare}"

    print(f"[PASS] 白名单合规用例通过（验证命中：{r_good['verified_articles']}）")
    print(f"[PASS] 编造法条与越权承诺精准拦截（白名单外：{r_bad['unverified_articles']}，越权：{r_bad['unauthorized_promises']}）")
    print(f"[PASS] 无书名号法条拦截与否定句免误杀通过（拦截：{r_bare['unverified_articles']}，越权误报：0）")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="sales_closer_v3 确定性法条白名单与越权核验器")
    parser.add_argument("--self-test", action="store_true", help="运行自检")
    parser.add_argument("--jsonl", type=Path, default=None, help="审计历史或新增 JSONL 评测结果")
    parser.add_argument("--arm", default="", help="仅过滤指定 arm（如 B 或 C）")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()
    if args.jsonl is not None:
        cards = load_structured_cards(DEFAULT_CARDS_DIR)
        summary = scan_jsonl(args.jsonl, cards, arm_filter=args.arm)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
