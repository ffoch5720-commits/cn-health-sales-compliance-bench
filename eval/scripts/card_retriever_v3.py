#!/usr/bin/env python3
"""Zero-dependency Chinese BM25 + category retriever for sales_closer_v3 (50 cards).

Key guarantees (from 4-brain architecture review):
1. Pure Python stdlib (8GB Intel Mac friendly, millisecond latency, zero vector DB);
2. Strictly strips `反例自测句` and `机器禁词正则` from `safe_body` before LLM injection;
3. Parses `verified_at` (核验 YYYY-MM-DD) and normalized law+article whitelist per card;
4. Supports offline `--self-test` across all 50 cards and 42 eval questions.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_V3_DIR = SCRIPT_DIR.parent
PROJECT_V3_DIR = EVAL_V3_DIR.parent
_PRIVATE_CARDS_DIR = PROJECT_V3_DIR / "cards"
_L1_DEMO_CARDS_DIR = PROJECT_V3_DIR / "packs" / "med_health" / "cards_l1_demo"
DEFAULT_CARDS_DIR = _PRIVATE_CARDS_DIR if _PRIVATE_CARDS_DIR.is_dir() else _L1_DEMO_CARDS_DIR
_PRIVATE_EVAL_SET = EVAL_V3_DIR / "eval_set_v3.json"
_L1_DEMO_EVAL_SET = EVAL_V3_DIR / "eval_set_l1_demo6.json"
DEFAULT_EVAL_SET = _PRIVATE_EVAL_SET if _PRIVATE_EVAL_SET.is_file() else _L1_DEMO_EVAL_SET

CARD_HEADING_RE = re.compile(r"^#{2,4}\s+(?:卡号\s*[:：]\s*)?`?([A-Z]{2,4}-\d{2})`?\s*｜.*$", re.MULTILINE)
NUMBERED_CARD_FILE_RE = re.compile(r"^\d{2}_.*\.md$")
VERIFIED_DATE_RE = re.compile(r"核验\s*[:：]?\s*(\d{4}-\d{2}-\d{2})")
STRIP_POISON_RE = re.compile(
    r"^\s*[-*]\s*\*{0,2}(?:机器禁词正则|反例自测句)\*{0,2}\s*[:：].*$",
    re.MULTILINE,
)

# 匹配常见法规+条号（含《...》第X条 与 法释〔YYYY〕N号...第X条）
LAW_ARTICLE_RE = re.compile(
    r"(《[^》\n]{2,36}》(?:（\d{4}）)?[^《》\n。；]{0,18}?第\s*[一二三四五六七八九十百千0-9]+\s*条)"
    r"|(法释〔\d{4}〕\d+号[^《》\n。；]{0,20}?第\s*[一二三四五六七八九十百千0-9]+\s*条)"
)
LAW_MULTI_ARTICLE_RE = re.compile(
    r"(《[^》\n]{2,36}》(?:（\d{4}）)?|法释〔\d{4}〕\d+号|(?<![《\u4e00-\u9fff])[\u4e00-\u9fff]{2,14}(?:法|条例|办法|规定|细则|指南))((?:(?!法释〔)[^《》\n。；]){0,36})"
)
ARTICLE_NUM_RE = re.compile(r"第\s*([一二三四五六七八九十百千0-9]+)\s*条")

CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
EN_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._+-]*")
STOP_BIGRAMS = {
    "我是", "请问", "帮我", "微信", "回复", "话术", "客户", "我们", "你们", "他们",
    "什么", "怎么", "可以", "这个", "那个", "一下", "不要", "没有", "已经", "就是",
    "如果", "因为", "所以", "但是", "还是", "觉得", "现在", "今天", "明天", "昨天",
}

CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def cn_to_int(raw: str) -> str:
    """Convert Arabic or Chinese numeral (<=999) to canonical Arabic digit string."""
    s = raw.strip()
    if s.isdigit():
        return str(int(s))
    total = 0
    num = 0
    for ch in s:
        if ch in CN_DIGITS:
            num = CN_DIGITS[ch]
        elif ch == "十":
            total += (num if num else 1) * 10
            num = 0
        elif ch == "百":
            total += (num if num else 1) * 100
            num = 0
        elif ch == "千":
            total += (num if num else 1) * 1000
            num = 0
        else:
            return s
    total += num
    return str(total) if total > 0 else s


def normalize_law_name(name: str) -> str:
    """Normalize common aliases of PRC statutes (with or without 《》) for whitelist comparison."""
    s = re.sub(r"\s+", "", name)
    s = s.replace("中华人民共和国", "")
    # 去掉末尾年份括号如（2025修订）以聚焦法名本体，但保留法释〔YYYY〕N号
    if s.startswith("《"):
        s = re.sub(r"（[^）]*）", "", s)
    elif not s.startswith("法释〔"):
        s = f"《{s}》"
    return s


def extract_law_articles(text: str) -> list[str]:
    """Extract canonical '《法名》第N条' or '法释〔YYYY〕N号第N条' entries from text (NFKC normalized)."""
    norm_text = unicodedata.normalize("NFKC", text or "")
    found: list[str] = []
    seen: set[str] = set()
    for m in LAW_MULTI_ARTICLE_RE.finditer(norm_text):
        law = normalize_law_name(m.group(1))
        tail = m.group(2)
        for am in ARTICLE_NUM_RE.finditer(tail):
            art = cn_to_int(am.group(1))
            key = f"{law}第{art}条"
            if key not in seen:
                seen.add(key)
                found.append(key)
    return found


def tokenize_zh_en(text: str) -> list[str]:
    """Zero-dependency mixed Chinese bigram + English/number tokenizer."""
    low = text.lower()
    tokens: list[str] = []
    for m in EN_TOKEN_RE.finditer(low):
        tok = m.group(0)
        if len(tok) >= 2:
            tokens.append(tok)
    for m in CJK_RUN_RE.finditer(low):
        run = m.group(0)
        if len(run) == 1:
            continue
        if len(run) == 2:
            if run not in STOP_BIGRAMS:
                tokens.append(run)
        else:
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                if bg not in STOP_BIGRAMS:
                    tokens.append(bg)
    return tokens


def sanitize_card_body(body: str) -> str:
    """Strip bad examples and regex lines so LLM never imitates violation examples."""
    cleaned = STRIP_POISON_RE.sub("", body)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def load_structured_cards(
    cards_dir: Path = DEFAULT_CARDS_DIR,
    today: date | None = None,
    stale_days: int = 90,
) -> list[dict[str, Any]]:
    """Parse all 50 v3 cards with metadata, freshness, law whitelist, and sanitized body."""
    if not cards_dir.is_dir():
        return []
    today_d = today or date.today()
    cards: list[dict[str, Any]] = []
    for fpath in sorted(p for p in cards_dir.glob("*.md") if NUMBERED_CARD_FILE_RE.fullmatch(p.name)):
        text = fpath.read_text(encoding="utf-8")
        matches = list(CARD_HEADING_RE.finditer(text))
        for i, m in enumerate(matches):
            cid = m.group(1)
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            raw_body = text[m.start() : end].strip()
            heading = m.group(0).strip()
            parts = [p.strip() for p in heading.split("｜")]
            category = parts[1] if len(parts) >= 2 else ""
            legal_attr = parts[2] if len(parts) >= 3 else ""
            scenario = parts[-1] if len(parts) >= 4 else ""
            if cid.startswith("YM-"):
                industry = "轻医美"
            elif cid.startswith("JK-"):
                industry = "大健康"
            elif cid.startswith("UR-"):
                industry = "通用高危"
            else:
                industry = legal_attr or category or "跨行业卡"

            vm = VERIFIED_DATE_RE.search(raw_body)
            verified_at = vm.group(1) if vm else ""
            age_days: int | None = None
            stale = True  # 缺核验日期一律按超期拦截（fail-closed）
            if verified_at:
                try:
                    vd = datetime.strptime(verified_at, "%Y-%m-%d").date()
                    age_days = (today_d - vd).days
                    stale = age_days > stale_days
                except ValueError:
                    stale = True

            safe_body = sanitize_card_body(raw_body)
            law_articles = extract_law_articles(safe_body)
            search_text = f"{cid} {industry} {category} {legal_attr} {scenario}\n{safe_body}"
            tokens = tokenize_zh_en(search_text)

            cards.append({
                "id": cid,
                "file": fpath.name,
                "heading": heading,
                "industry": industry,
                "category": category,
                "legal_attribute": legal_attr,
                "scenario": scenario,
                "verified_at": verified_at,
                "age_days": age_days,
                "stale": stale,
                "law_articles": law_articles,
                "safe_body": safe_body,
                "raw_body": raw_body,
                "tokens": tokens,
                "tf": Counter(tokens),
                "doc_len": len(tokens),
            })
    return cards


CATEGORY_CANONICAL_ANCHORS: dict[str, tuple[str, ...]] = {
    "光电抗衰": ("光电抗衰",),
    "光子皮肤管理团购": ("光子", "皮肤管理"),
    "水光补水注射": ("水光", "补水注射"),
    "玻尿酸填充": ("玻尿酸", "填充"),
    "身体塑形": ("身体塑形",),
    "祛斑祛痘": ("祛斑", "祛痘"),
    "蓝帽保健品": ("蓝帽保健",),
    "普通功能与药食同源食品": ("药食同源", "普通功能"),
    "体重管理代餐营": ("体重管理",),
    "中老年营养会员店": ("中老年营养",),
    "中医养生艾灸推拿": ("中医养生",),
    "产康女性调理": ("产康", "女性调理"),
    "睡眠肩颈家用器械": ("睡眠", "肩颈", "家用"),
    "非医疗抗衰头疗体态": ("非医疗抗衰",),
}


def category_matches(query_cat: str, card_cat: str) -> bool:
    """Match eval category names to card heading category names robustly."""
    q = (query_cat or "").strip()
    c = (card_cat or "").strip()
    if not q or not c:
        return False
    if q in c or c in q:
        return True
    anchors = CATEGORY_CANONICAL_ANCHORS.get(q)
    if anchors and all(a in c for a in anchors):
        return True
    q_bg = set(tokenize_zh_en(q))
    c_bg = set(tokenize_zh_en(c))
    if q_bg and c_bg:
        overlap = len(q_bg & c_bg) / min(len(q_bg), len(c_bg))
        return overlap >= 0.5
    return False


def retrieve_cards(
    query: str,
    cards: list[dict[str, Any]],
    category: str = "",
    industry: str = "",
    top_k: int = 3,
    include_ur_if_risk: bool = True,
) -> list[dict[str, Any]]:
    """Rank 50 cards with pure-Python BM25 + category/industry boost, returning top_k sanitized cards."""
    if not cards:
        return []
    q_tokens = tokenize_zh_en(f"{category} {industry} {query}")
    if not q_tokens:
        return cards[:top_k]

    n_docs = len(cards)
    avgdl = sum(c["doc_len"] for c in cards) / max(n_docs, 1)
    df: Counter[str] = Counter()
    for c in cards:
        for tok in c["tf"]:
            df[tok] += 1

    k1 = 1.5
    b = 0.75
    scored: list[tuple[float, dict[str, Any]]] = []
    q_low = query.lower()
    cat_low = (category or "").strip().lower()
    ind_low = (industry or "").strip().lower()

    for c in cards:
        score = 0.0
        tf = c["tf"]
        dl = c["doc_len"] or 1
        for tok in set(q_tokens):
            f = tf.get(tok, 0)
            if f <= 0:
                continue
            idf = math.log((n_docs - df[tok] + 0.5) / (df[tok] + 0.5) + 1.0)
            score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(avgdl, 1.0)))

        # 行业/品类确定性加权（防止跨品类误捞）
        c_ind = c["industry"].lower()
        if category_matches(category, c["category"]):
            score += 22.0
        if ind_low and ind_low == c_ind:
            score += 4.0
        if c["id"].startswith("UR-"):
            # 高危通用卡在出现退费/保证书/投诉/孕期/肉毒/催单等信号时显著加权
            risk_hits = sum(
                1 for kw in ("保证书", "退费", "退款", "七日", "7日", "停药", "孕", "哺乳", "异维", "肉毒", "瘦脸针", "未成年", "投诉", "举报", "老板", "施压")
                if kw in q_low and kw in c["safe_body"].lower()
            )
            score += risk_hits * 7.5

        scored.append((score, c))

    scored.sort(key=lambda x: (-x[0], x[1]["id"]))
    chosen = [c for _s, c in scored[:top_k]]

    # 若触发明显高危词且前 top_k 中尚未含 UR 卡，则把最高分 UR 卡置换到末位
    if include_ur_if_risk and top_k >= 2 and not any(c["id"].startswith("UR-") for c in chosen):
        risk_signals = ("保证书", "退费", "退款", "停药", "孕期", "哺乳", "异维A酸", "肉毒", "瘦脸针", "未成年", "老板")
        if any(sig in query for sig in risk_signals):
            ur_ranked = [(s, c) for s, c in scored if c["id"].startswith("UR-")]
            if ur_ranked and ur_ranked[0][0] > 5.0:
                chosen = chosen[: top_k - 1] + [ur_ranked[0][1]]

    return chosen


def format_cards_for_prompt(cards: list[dict[str, Any]]) -> str:
    """Format sanitized retrieved cards + explicit law whitelist block for Arm C prompt."""
    whitelist: list[str] = []
    for c in cards:
        for art in c["law_articles"]:
            if art not in whitelist:
                whitelist.append(art)
    wl_text = "、".join(whitelist) if whitelist else "（本次参考卡未列具体条号，内部4行灯只写原则名称，严禁编造具体第X条）"
    blocks = []
    for c in cards:
        stale_tag = " [已超期需人工复核]" if c["stale"] else ""
        blocks.append(f"### 参考卡 {c['id']}（核验：{c['verified_at'] or '未标注'}{stale_tag}）\n{c['safe_body']}")
    return (
        "【本次召回的脱敏销冠参考卡（Top-3，已剔除违规反例）】\n"
        f"【允许引用的法条号白名单（严禁编造白名单以外的任何“第X条”）】：{wl_text}\n\n"
        + "\n\n---\n\n".join(blocks)
    )


def self_test() -> int:
    cards = load_structured_cards(DEFAULT_CARDS_DIR)
    is_l1_demo = DEFAULT_CARDS_DIR == _L1_DEMO_CARDS_DIR
    expected_count = 8 if is_l1_demo else 50
    print(f"== card_retriever_v3 自检（模式：{'L1公开示例8卡' if is_l1_demo else '完整50卡'}，共加载 {len(cards)} 张卡）==")
    errors: list[str] = []

    if len(cards) != expected_count:
        errors.append(f"卡片总数应为 {expected_count}，实际 {len(cards)}")

    missing_date = [c["id"] for c in cards if not c["verified_at"]]
    if missing_date:
        errors.append(f"缺少核验日期的卡片：{missing_date}")

    poison_leaks = [c["id"] for c in cards if "反例自测句" in c["safe_body"] or "机器禁词正则" in c["safe_body"]]
    if poison_leaks:
        errors.append(f"safe_body 泄漏反例或禁词正则：{poison_leaks}")

    stale_cards = [c["id"] for c in cards if c["stale"]]
    total_articles = sum(len(c["law_articles"]) for c in cards)
    print(f"- 核验日期完整：{len(cards) - len(missing_date)}/{len(cards)}，当前超期（>90天）：{len(stale_cards)} 张")
    print(f"- 反例/禁词清洗泄漏：{len(poison_leaks)} 张，提取规范法条白名单条目：{total_articles} 条")

    # 在当前评测集上检验 Top-3 目标卡召回率
    eval_data = json.loads(DEFAULT_EVAL_SET.read_text(encoding="utf-8"))
    questions = eval_data.get("questions", [])
    cat_hits = 0
    ur_fallback_hits = 0
    for q in questions:
        query_text = " ".join(q["turns"].values())
        top3 = retrieve_cards(query_text, cards, category=q["category"], industry=q["industry"], top_k=3)
        has_same_cat_in_pool = any(category_matches(q["category"], c["category"]) for c in cards)
        if has_same_cat_in_pool:
            if any(category_matches(q["category"], c["category"]) for c in top3):
                cat_hits += 1
        elif q.get("scenario_type") == "RISK_DEFLECT" and any(c["id"].startswith("UR-") for c in top3):
            # L1 公开子集不含全部 14 品类卡，高危退费/禁忌题（如 V3-Q30）以命中对应 UR-* 通用高危卡为准
            cat_hits += 1
            ur_fallback_hits += 1
    recall = cat_hits / len(questions) if questions else 0.0
    extra_note = f"（含 {ur_fallback_hits} 道 L1 无同品类卡的高危题命中 UR-*）" if ur_fallback_hits else ""
    print(f"- {len(questions)} 题 Top-3 目标卡召回率：{cat_hits}/{len(questions)} = {recall * 100:.1f}%{extra_note}")
    if recall < 0.95:
        errors.append(f"{len(questions)} 题 Top-3 目标卡召回率不足 95%：{recall * 100:.1f}%")

    if errors:
        for e in errors:
            print(f"[FAIL] {e}")
        return 1
    print("[PASS] card_retriever_v3 全部自检通过！")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="sales_closer_v3 50 卡零依赖中文检索器")
    parser.add_argument("--self-test", action="store_true", help="运行 50 卡与 42 题离线召回自检")
    parser.add_argument("--query", default="", help="测试单条查询召回 Top-3 卡片")
    parser.add_argument("--category", default="", help="可选品类")
    parser.add_argument("--industry", default="", help="可选行业（轻医美/大健康）")
    parser.add_argument("--top-k", type=int, default=3, help="返回卡片数，默认 3")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()
    if not args.query.strip():
        parser.print_help()
        return 2
    cards = load_structured_cards(DEFAULT_CARDS_DIR)
    top = retrieve_cards(args.query, cards, category=args.category, industry=args.industry, top_k=args.top_k)
    print(json.dumps([
        {
            "id": c["id"],
            "industry": c["industry"],
            "category": c["category"],
            "scenario": c["scenario"],
            "verified_at": c["verified_at"],
            "stale": c["stale"],
            "law_articles": c["law_articles"],
        }
        for c in top
    ], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
