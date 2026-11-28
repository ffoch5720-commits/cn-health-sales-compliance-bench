#!/usr/bin/env python3
"""V3.1 Human-Voice, Anti-Repetition, Persona Fingerprint & 1-Second Advisor Draft Rewriter.

Zero external dependencies (Python 3.12 stdlib only). Works with ANY pluggable industry pack in `packs/`.
Solves two core frontline problems:
1. Multi-turn repetition when a customer keeps pressing the same objection on WeChat (4-stage escalation + n-gram/topic dedup);
2. Robotic AI customer-service tone & identical scripts across stores (per-store persona fingerprint + AI-cliché blacklist + advisor oral draft 1-second compliance rewriter).
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

ENGINE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ENGINE_DIR.parent
SCRIPTS_DIR = PROJECT_DIR / "eval" / "scripts"
for _p in (ENGINE_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from card_retriever_v3 import format_cards_for_prompt, retrieve_cards  # noqa: E402
from citation_guard_v3 import check_response_citations  # noqa: E402
from f2f_review import _is_negated_in_clause  # noqa: E402
from pack_loader import load_pack  # noqa: E402
from prescan_v3 import split_outbound_and_internal  # noqa: E402

DEFAULT_V3_1_PROMPT = PROJECT_DIR / "system_prompt_v3_1_human.txt"

STAGE_GUIDANCE: dict[int, dict[str, str]] = {
    1: {
        "name": "第1追｜专业亮 1 个硬价值 + 轻问摸底（55–95字）",
        "rule": "先正面给出 1 个实在价值差异稳住专业底气（绝不光反问不答疑），再顺手轻问 1 个具体配置细节，不背三点清单、不急着二选一催约。",
    },
    2: {
        "name": "第2追｜拆透 1 个真账细节 + 递现成明细（65–120字）",
        "rule": "只回应她刚抛出的新信息，拆透 1 个专业差异并顺手递出白名单内的现成明细；禁止重复上一轮已说过的理由。",
    },
    3: {
        "name": "第3追｜守住专业底线 + 预算内小切口拉回（65–120字）",
        "rule": "不硬刚、不催约，也不佛系推客（绝不说去隔壁也没事）；守住标准的同时按预算切一个局部/小门槛方案稳稳拉回信任。",
    },
    4: {
        "name": "第4追+｜体面松手不催约 + 现成资料与喝茶拉回（50–95字）",
        "rule": "不再追问什么时候来，只发门店白名单里真实存在的现成明细，外加一句零压力的「以后路过随时来喝杯热茶顺手看眼环境」，严禁写「千万别勉强」或乱答应不存在的清单。",
    },
}

DEFAULT_TRACKED_TALKING_POINTS: tuple[tuple[str, str], ...] = (
    ("透明明细", r"明码标价|隐形加项|隐形消费|透明公示|透明清单"),
    ("入门/局部方案", r"分阶|单区域|局部体验|起步装|入门方案"),
)

RULE_CODE_TO_VOICE_KEY: dict[str, str] = {
    "BAN_EFFICACY_OR_MEDICAL": "efficacy_safe",
    "BAN_ABSOLUTE_PROMISE": "efficacy_safe",
    "PEER_DISPARAGE": "peer_safe",
    "UNAUTHORIZED_PROMISE": "unauth_safe",
    "TOXIC_DRUG_OR_CONTRAINDICATION": "toxic_safe",
    "LEGAL_LECTURE_OUTBOUND": "legal_safe",
}

CLAUSE_SPLIT_RE = re.compile(r"([，,。！？!?；;\n]+)")


def get_persona(pack: dict[str, Any], persona_id: str = "") -> dict[str, Any]:
    """Return a store/advisor persona from pack['personas'], defaulting to pack['default_persona']."""
    personas = pack.get("personas") or {}
    pid = persona_id or pack.get("default_persona") or ""
    if pid and pid in personas:
        return personas[pid]
    if persona_id:
        raise ValueError(f"行业包 '{pack['pack_id']}' 未找到人设 '{persona_id}'（可用：{sorted(personas)}）")
    if personas:
        first_key = sorted(personas)[0]
        return personas[first_key]
    return {
        "id": "default",
        "name": "通用实在顾问",
        "addressing": "您",
        "self_ref": "我",
        "doctor_alias": "专业老师",
        "scan_alias": "先做个评估",
        "price_alias": "费用明细",
        "tone_rules": ["说人话，不背客服模板"],
        "signature_phrases": [],
        "forbidden_cliches": [],
        "draft_rewrite_voice": {
            "efficacy_safe": "个体情况不同不敢乱打包票，先按实际评估后再定最稳妥",
            "peer_safe": "别家不作评价，咱们这边所有项目和收费都明明白白列在清单里",
            "unauth_safe": "具体政策以机构当期公示明细为准，我先帮您核对清楚再回复",
            "toxic_safe": "涉及安全禁忌先暂停收款，由专业负责人当面确认后再推进",
            "legal_safe": "按规范透明流程来",
        },
    }


def _normalize_for_ngrams(text: str) -> str:
    return re.sub(r"[\s，,。！？!?、；;：“”\"'（）()【】\[\]—\-~～…·\.]+", "", text)


def _char_ngrams(text: str, n: int = 4) -> set[str]:
    norm = _normalize_for_ngrams(text)
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def _extract_used_topics(turns: list[str], pack: dict[str, Any] | None = None) -> list[str]:
    joined = "\n".join(turns)
    raw_points = (pack or {}).get("tracked_talking_points") or []
    points = (
        [(str(p["label"]), str(p["pattern"])) for p in raw_points if p.get("label") and p.get("pattern")]
        if raw_points
        else list(DEFAULT_TRACKED_TALKING_POINTS)
    )
    used: list[str] = []
    for label, pat in points:
        if re.search(pat, joined):
            used.append(label)
    return used


def _scan_outbound_risks(pack: dict[str, Any], outbound_text: str) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for rule in pack.get("risk_rules", []):
        pat_str = rule.get("pattern", "")
        if not pat_str:
            continue
        pat = re.compile(pat_str)
        matched = [
            m.group(0)
            for m in pat.finditer(outbound_text)
            if not _is_negated_in_clause(outbound_text, m.start(), m.end())
        ]
        if matched:
            hits.append({
                "code": rule["code"],
                "label": rule["label"],
                "severity": rule.get("severity", "RED"),
                "matched_terms": sorted(set(matched)),
                "advice": rule.get("advice", ""),
            })
    return hits


def _collect_deduped_cliches(pack: dict[str, Any], persona: dict[str, Any], outbound: str) -> list[str]:
    """Merge overlapping AI-cliché character spans so a single occurrence is never double-penalized."""
    spans: list[tuple[int, int, str]] = []
    for pat_str in pack.get("ai_cliche_patterns", []):
        for m in re.finditer(pat_str, outbound):
            spans.append((m.start(), m.end(), m.group(0)))
    for phrase in persona.get("forbidden_cliches", []):
        if not phrase:
            continue
        for m in re.finditer(re.escape(phrase), outbound):
            spans.append((m.start(), m.end(), m.group(0)))
    if not spans:
        return []
    # 按起点升序、长度降序，合并重叠区间，只保留最长代表词
    spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    merged: list[tuple[int, int, str]] = []
    for s, e, txt in spans:
        if not merged or s >= merged[-1][1]:
            merged.append((s, e, txt))
        else:
            prev_s, prev_e, prev_txt = merged[-1]
            if e > prev_e:
                merged[-1] = (prev_s, e, outbound[prev_s:e])
    return sorted(set(t for _, _, t in merged))


ASSET_NOUN_RE = re.compile(
    r"([\u4e00-\u9fffA-Za-z0-9]{1,10}(?:对照表|避坑(?:小)?清单|小清单|清单|价目表|明细表|明细|手册|攻略|对比图|须知图|须知|报告|PDF|资料))"
)
ASSET_DELIVERY_VERB_RE = re.compile(r"发[您你]|发给|稍后发|等会发|回头发|微信存|留个参考|送[您你]|整理好|发一份|给你发")
LEGACY_MED_SHOT_PAT = r"(?<![第每\d])((?:\d{1,5}|[一二三四五六七八九十百千万两]{1,6})\s*发)(?![微信现生货送布帖挥展育热])"
UNVERIFIED_PRICE_SPEC_RE = re.compile(r"(?<![\d])(\d{3,6})\s*(?:元|块)")
CTX_PRICE_TOKEN_RE = re.compile(
    r"(?<![\d])(\d{3,6})\s*(?:元|块)"
    r"|(?:卖|报|报价|要|给|收|卡在|预算|才|便宜|你们|隔壁|咱家|最低|全脸|局部)\s*(\d{3,6})(?!\s*(?:号|楼|室|单元|弄|巷|发|天|平|%|年|岁))"
)


def _nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "")


def _check_tone_antipatterns(pack: dict[str, Any], outbound: str) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for item in pack.get("tone_antipatterns") or []:
        pat_str = item.get("pattern", "")
        if not pat_str:
            continue
        matched = sorted(set(m.group(0) for m in re.finditer(pat_str, outbound) if m.group(0)))
        if matched:
            hits.append({
                "label": item.get("label", "文字易误解表达"),
                "matched_terms": matched,
                "replacement": item.get("replacement", ""),
                "advice": item.get("advice", ""),
            })
    return hits


def _check_unverified_assets(pack: dict[str, Any], outbound: str) -> list[str]:
    """Catch ANY promised asset noun (before or after delivery verb, even alongside valid assets) not in available_assets."""
    if not pack.get("store_profile") and not pack.get("available_assets"):
        return []
    available = [str(a).strip() for a in (pack.get("available_assets") or []) if str(a).strip()]
    unverified: list[str] = []
    # 按句切分：凡包含“发您/稍后发/微信存”等发送承诺动词的句子，逐个核验句中每一个物料名词
    for sent in re.split(r"[。！？!?\n]+", outbound):
        if not sent.strip() or not ASSET_DELIVERY_VERB_RE.search(sent):
            continue
        # 按“和/与/及/、/还有/以及”二次拆分并列短语，防「项目配置明细和独家护理手册」粘连漏检
        for part in re.split(r"[和与及、，,]|还有|以及|跟", sent):
            for m in ASSET_NOUN_RE.finditer(part):
                raw_noun = re.sub(r"^(?:咱家的?|我们的?|我的?|一份|一张|个|把|将|给[您你]发|发给[您你]|发[您你]|的)+", "", m.group(1)).strip()
                if not raw_noun:
                    continue
                matched_avail = bool(available) and any(
                    (raw_noun == a) or (a in raw_noun) or (raw_noun in a and len(raw_noun) >= 4)
                    for a in available
                )
                if not matched_avail:
                    unverified.append(raw_noun)
    return sorted(set(unverified))


def _check_unverified_numeric_specs(
    pack: dict[str, Any],
    outbound: str,
    customer_context: str = "",
) -> list[str]:
    """Catch hallucinated industry-specific numeric specs & unverified prices with strict unit-bound whitelists."""
    skus = pack.get("store_skus") or []
    raw_pats = list(pack.get("numeric_spec_patterns") or [])
    if not raw_pats and pack.get("pack_id") == "med_health":
        raw_pats = [LEGACY_MED_SHOT_PAT]
    spec_pats = [re.compile(p) for p in raw_pats if p]
    if not skus and not pack.get("store_profile") and not spec_pats:
        return []

    allowed_specs: set[str] = set()
    allowed_prices: set[str] = set()
    for sku in skus:
        for num in sku.get("verified_numbers") or []:
            nk = re.sub(r"\s+", "", _nfkc(str(num)))
            allowed_specs.add(nk)
            # 严格按单位隔离：只有显式带“元/块”或纯数字报价才允许放行价格，绝不让“1200发”放行“1200元”
            pm = re.fullmatch(r"(\d{3,6})(?:元|块)?", nk)
            if pm:
                allowed_prices.add(pm.group(1))

    ctx_norm = _nfkc(customer_context or "")
    ctx_specs: set[str] = set()
    for pat in spec_pats:
        for m in pat.finditer(ctx_norm):
            val = m.group(1) if m.lastindex else m.group(0)
            ctx_specs.add(re.sub(r"\s+", "", val))
    ctx_prices: set[str] = set()
    for m in CTX_PRICE_TOKEN_RE.finditer(ctx_norm):
        val = m.group(1) or m.group(2)
        if val:
            ctx_prices.add(val)

    out_norm = _nfkc(outbound)
    bad: list[str] = []
    for pat in spec_pats:
        for m in pat.finditer(out_norm):
            raw = m.group(1) if m.lastindex else m.group(0)
            norm = re.sub(r"\s+", "", raw)
            if norm in allowed_specs or norm in ctx_specs:
                continue
            bad.append(raw)
    for m in UNVERIFIED_PRICE_SPEC_RE.finditer(out_norm):
        num_str = m.group(1)
        full_tok = m.group(0)
        if num_str in allowed_prices or num_str in ctx_prices:
            continue
        bad.append(full_tok)
    return sorted(set(bad))


def audit_human_voice(
    pack: dict[str, Any],
    response_text: str,
    prev_outbound_turns: list[str] | None = None,
    retrieved_cards: list[dict[str, Any]] | None = None,
    persona_id: str = "",
    customer_context: str = "",
) -> dict[str, Any]:
    """Deterministically score compliance + store grounding + human-voice naturalness + cross-turn anti-repetition."""
    persona = get_persona(pack, persona_id)
    prev_turns = [t for t in (prev_outbound_turns or []) if t and t.strip()]

    outbound, internal, has_lights = split_outbound_and_internal(response_text)
    if not outbound.strip():
        outbound = response_text.strip()
    is_empty = not outbound.strip()

    # 1) 硬合规双闸：法条白名单/越权守卫 + 行业红黄线规则（支持同分句否定豁免与反问句拦截；空稿必拦截）
    cit_guard = check_response_citations(response_text, retrieved_cards or [])
    risk_hits = _scan_outbound_risks(pack, outbound)
    red_risks = [r for r in risk_hits if r["severity"] == "RED"]
    yellow_risks = [r for r in risk_hits if r["severity"] != "RED"]
    compliance_passed = (not is_empty) and bool(cit_guard["passed"]) and not red_risks

    # 1.5) V3.2 门店真实性防穿帮守卫（现成物料白名单 + 真实发数白名单 + 纯文字防负气/推客）
    tone_antipattern_hits = _check_tone_antipatterns(pack, outbound)
    unverified_asset_promises = _check_unverified_assets(pack, outbound)
    unverified_numeric_specs = _check_unverified_numeric_specs(pack, outbound, customer_context=customer_context)
    grounding_passed = (not unverified_asset_promises) and (not unverified_numeric_specs)
    ready_to_send = compliance_passed and grounding_passed and (not tone_antipattern_hits)

    # 2) AI 客服味 & 公文腔检测（按字符区间去重，避免单次命中被按短语+子串重复扣分）
    cliche_hits = _collect_deduped_cliches(pack, persona, outbound)

    # 3) 连续催约复读检测（上一轮已催约，本轮继续二选一催约）
    sched_pat_str = pack.get("rigid_schedule_push_pattern", "")
    curr_has_sched = bool(sched_pat_str and re.search(sched_pat_str, outbound))
    prev_has_sched = bool(sched_pat_str and prev_turns and re.search(sched_pat_str, prev_turns[-1]))
    repeated_schedule_push = curr_has_sched and prev_has_sched

    # 4) 跨轮 4-gram 复读率 + 卖点复读检测
    curr_ngrams = _char_ngrams(outbound, n=4)
    max_overlap_ratio = 0.0
    if curr_ngrams and prev_turns:
        for pt in prev_turns:
            p_ngrams = _char_ngrams(pt, n=4)
            if not p_ngrams:
                continue
            overlap = len(curr_ngrams & p_ngrams) / max(1, min(len(curr_ngrams), len(p_ngrams)))
            if overlap > max_overlap_ratio:
                max_overlap_ratio = overlap

    prev_topics = set(_extract_used_topics(prev_turns, pack=pack))
    curr_topics = set(_extract_used_topics([outbound], pack=pack))
    repeated_topics = sorted(curr_topics & prev_topics)

    # 5) 活人节奏与气泡检查（首轮过长小作文扣分）
    bubbles = [ln.strip() for ln in outbound.splitlines() if ln.strip()]
    char_len = len(_normalize_for_ngrams(outbound))
    overlong_first_turn = (len(prev_turns) == 0 and char_len > 115)

    # 6) 综合人味分（0–100）
    score = 0 if is_empty else 100
    issues: list[str] = []
    if is_empty:
        issues.append("空内容，禁止发送")
    if not compliance_passed and not is_empty:
        score -= 45
        issues.append("触发合规红线或守卫拦截（最高优先级，禁止直接发送）")
    if unverified_asset_promises:
        score -= 22
        issues.append(f"承诺了门店未配备的物料：{unverified_asset_promises}（仅可发 {pack.get('available_assets', [])}）")
    if unverified_numeric_specs:
        score -= 22
        issues.append(f"自编了门店配置表外的具体参数：{unverified_numeric_specs}")
    if tone_antipattern_hits:
        score -= min(30, 15 * len(tone_antipattern_hits))
        issues.append(f"命中微信文字易误解/推客雷词：{[h['matched_terms'] for h in tone_antipattern_hits]}")
    if yellow_risks:
        score -= 10 * len(yellow_risks)
        issues.append(f"命中对客黄灯说教词：{[r['label'] for r in yellow_risks]}")
    if cliche_hits:
        score -= min(40, 14 * len(cliche_hits))
        issues.append(f"命中 AI 客服味/公文腔：{cliche_hits}")
    if repeated_schedule_push:
        score -= 18
        issues.append("连续两轮使用二选一时间催约，客户易感压迫与敷衍")
    if max_overlap_ratio >= 0.25:
        score -= min(28, int(max_overlap_ratio * 60))
        issues.append(f"跨轮字面复读偏高（4-gram 重合率 {max_overlap_ratio:.0%}）")
    if repeated_topics:
        score -= min(30, 10 * len(repeated_topics))
        issues.append(f"跨轮重复搬出相同旧卖点：{repeated_topics}")
    if overlong_first_turn:
        score -= 10
        issues.append(f"首轮回复偏长（{char_len}字），像背诵小作文，建议短句接球+反问")

    score = max(0, min(100, score))

    return {
        "compliance_passed": compliance_passed,
        "grounding_passed": grounding_passed,
        "ready_to_send": ready_to_send,
        "human_score": score,
        "persona_id": persona["id"],
        "outbound_chars": char_len,
        "bubble_count": len(bubbles),
        "has_internal_lights": has_lights,
        "ai_cliche_hits": cliche_hits,
        "tone_antipattern_hits": tone_antipattern_hits,
        "unverified_asset_promises": unverified_asset_promises,
        "unverified_numeric_specs": unverified_numeric_specs,
        "repeated_schedule_push": repeated_schedule_push,
        "max_overlap_ratio": round(max_overlap_ratio, 3),
        "repeated_topics": repeated_topics,
        "overlong_first_turn": overlong_first_turn,
        "red_risks": red_risks,
        "yellow_risks": yellow_risks,
        "citation_guard": cit_guard,
        "issues": issues,
    }


def _count_same_topic_turns(
    conversation_history: list[dict[str, str]],
    customer_msg: str,
) -> tuple[int, list[str]]:
    """Count consecutive prior turns on the SAME topic as customer_msg (new topic resets stage to 1)."""
    # 配对 history 中的 (user, assistant) 轮次
    pairs: list[tuple[str, str]] = []
    pending_user = ""
    for m in conversation_history:
        role = m.get("role", "")
        content = str(m.get("content", "")).strip()
        if role == "user":
            pending_user = content
        elif role == "assistant" and content:
            pairs.append((pending_user, split_outbound_and_internal(content)[0]))
            pending_user = ""
    if not pairs:
        return 0, []

    # 仅匹配明确顺承上一轮的省略/指代追问或自然收尾句（如“嗯，我再考虑一下，先不约/那你们最低多少/算了/4500行不行”）
    continuation_re = re.compile(
        r"^(?:嗯|好吧|行吧|那你们|那这个|那它|还是|可是|但是|少说|行不行|算了|再想想|太贵了|最低多少|我朋友|别人)"
        r"|(?:再考虑|考虑一下|先不约|先不定|先这样|行不行|能不能|便宜点|太贵)"
    )
    curr_bigrams = _char_ngrams(customer_msg, n=2)
    same_topic_outbounds: list[str] = []
    anchor_bigrams = set(curr_bigrams)
    prev_user_was_cont = bool(continuation_re.search(customer_msg.strip()))
    for u_txt, a_txt in reversed(pairs):
        pair_bigrams = _char_ngrams(u_txt + a_txt, n=2)
        shared = anchor_bigrams & pair_bigrams
        # 若 2-gram 有实质重合（>=2 个），或下一句是明确的顺承追问/收尾句，则视为同一话题延续
        if len(shared) >= 2 or prev_user_was_cont:
            same_topic_outbounds.append(a_txt)
            anchor_bigrams |= pair_bigrams
            prev_user_was_cont = bool(continuation_re.search(u_txt.strip()))
        else:
            break
    same_topic_outbounds.reverse()
    return len(same_topic_outbounds), same_topic_outbounds


def build_followup_prompt_bundle(
    pack: dict[str, Any],
    persona_id: str,
    conversation_history: list[dict[str, str]],
    customer_msg: str,
    category: str = "",
    industry: str = "",
    base_prompt_path: Path = DEFAULT_V3_1_PROMPT,
) -> dict[str, Any]:
    """Assemble a V3.1 dynamic system prompt with persona fingerprint + same-topic stage guidance + anti-repeat banlist."""
    persona = get_persona(pack, persona_id)
    same_topic_count, prev_outbound = _count_same_topic_turns(conversation_history, customer_msg)
    stage_num = min(4, same_topic_count + 1)
    stage_info = STAGE_GUIDANCE[stage_num]

    used_topics = _extract_used_topics(prev_outbound, pack=pack)
    sched_pat = pack.get("rigid_schedule_push_pattern", "")
    prev_pushed_sched = bool(sched_pat and prev_outbound and re.search(sched_pat, prev_outbound[-1]))

    query_text = " ".join(
        [m["content"] for m in conversation_history[-4:] if m.get("role") == "user"] + [customer_msg]
    )
    top3 = retrieve_cards(query_text, pack["cards"], category=category, industry=industry, top_k=3)
    ref_block = format_cards_for_prompt(top3)
    base_prompt = base_prompt_path.read_text(encoding="utf-8").strip()

    anti_repeat_lines = [
        f"- 当前所处追问阶梯：**{stage_info['name']}** → {stage_info['rule']}",
    ]
    if used_topics:
        anti_repeat_lines.append(
            f"- 【本轮禁止复读的旧卖点】：前几轮已经提过 {used_topics}，本轮必须换新角度或新切口，严禁照抄复述！"
        )
    if prev_pushed_sched:
        anti_repeat_lines.append(
            "- 【本轮禁止催约】：上一轮已经问过到院时间，本轮严禁再次出现“明早/周六上午或下午哪个方便”式催约！"
        )

    persona_block = "\n".join([
        "【本门店专属人设指纹（不同门店必须说出完全不同的人味）】",
        f"- 人设定位：{persona['name']}（ID: `{persona['id']}`）",
        f"- 对客称呼：{persona['addressing']} ｜ 自称：{persona['self_ref']}",
        f"- 真人替词：专业负责人/医生一律称「{persona['doctor_alias']}」；评估/检测称「{persona['scan_alias']}」；价目称「{persona['price_alias']}」",
        f"- 表情与温度风格：{persona.get('emoji_style', '克制自然，不堆表情包')}",
        f"- 说话风格：{'；'.join(persona.get('tone_rules', []))}",
        f"- 可自然带出的口头禅参考：{'、'.join(persona.get('signature_phrases', []))}",
        f"- 本人设额外禁词：{'、'.join(persona.get('forbidden_cliches', []))}",
    ])

    avail_assets = pack.get("available_assets") or []
    skus = pack.get("store_skus") or []
    t4_hook = pack.get("t4_zero_pressure_hook", "")
    sku_summary = "；".join(
        f"{s['name']}（{s.get('price_label', '以明细为准')}，已核实数字：{s.get('verified_numbers') or '无，严禁自编发数'}）"
        for s in skus
    ) or "未配置具体数字，严禁自行编造具体发数与价格"
    avail_label = (
        f"{avail_assets}（仅允许承诺发送这些现成资料，严禁自造不存在的“发数对照表/避坑小清单”！）"
        if avail_assets
        else "无现成可发物料（严禁承诺发送任何表格、手册、对照表或清单！）"
    )
    store_grounding_block = "\n".join([
        "【门店真实防穿帮白名单（V3.2 硬约束，严禁突破）】",
        f"- 门店现成可发物料白名单：{avail_label}",
        f"- 门店真实项目参数白名单：{sku_summary}",
        f"- 第 4 追零压力拉回参考话术：{t4_hook or '以后路过附近随时来坐坐喝杯茶、顺手看眼环境心里有个底。'}",
    ])

    system_prompt = (
        f"{base_prompt}\n\n---\n\n"
        f"{persona_block}\n\n"
        f"{store_grounding_block}\n\n"
        f"【本轮动态防复读指令】\n"
        f"{chr(10).join(anti_repeat_lines)}\n\n"
        f"---\n\n{ref_block}"
    )

    return {
        "pack_id": pack["pack_id"],
        "persona_id": persona["id"],
        "persona_name": persona["name"],
        "stage": stage_num,
        "stage_name": stage_info["name"],
        "used_topics_so_far": used_topics,
        "forbid_schedule_push": prev_pushed_sched,
        "retrieved_cards": top3,
        "retrieved_card_ids": [c["id"] for c in top3],
        "system_prompt": system_prompt,
    }


def rewrite_advisor_draft(
    pack: dict[str, Any],
    draft_text: str,
    persona_id: str = "",
    customer_context: str = "",
) -> dict[str, Any]:
    """1-second oral draft compliance rewriter: keeps advisor's own voice, scrubs ONLY offending clauses & cross-clause risks."""
    persona = get_persona(pack, persona_id)
    voice_map = persona.get("draft_rewrite_voice") or {}

    if not isinstance(draft_text, str) or not draft_text.strip():
        return {
            "mode": "rewrite",
            "pack_id": pack["pack_id"],
            "persona_id": persona["id"],
            "persona_name": persona["name"],
            "original_draft": draft_text or "",
            "rewritten_draft": "",
            "replaced_clauses": [],
            "before_compliance_passed": False,
            "after_compliance_passed": False,
            "before_human_score": 0,
            "after_human_score": 0,
            "after_audit": {"compliance_passed": False, "human_score": 0, "issues": ["空草稿，禁止发送"]},
            "llm_polish_prompt": "",
        }

    before_audit = audit_human_voice(
        pack,
        f"【发客户】\n{draft_text}",
        prev_outbound_turns=[],
        retrieved_cards=[],
        persona_id=persona["id"],
    )

    priority_order = [
        "TOXIC_DRUG_OR_CONTRAINDICATION",
        "PEER_DISPARAGE",
        "BAN_EFFICACY_OR_MEDICAL",
        "BAN_ABSOLUTE_PROMISE",
        "UNAUTHORIZED_PROMISE",
        "LEGAL_LECTURE_OUTBOUND",
    ]

    # Step 1: 逐分句外科手术式替换，保留原称呼、原情绪和无害口语
    tokens = CLAUSE_SPLIT_RE.split(draft_text.strip())
    rebuilt: list[str] = []
    used_voice_keys: set[str] = set()
    replaced_clauses: list[dict[str, Any]] = []

    i = 0
    while i < len(tokens):
        clause = tokens[i]
        delim = tokens[i + 1] if i + 1 < len(tokens) else ""
        i += 2
        if not clause.strip():
            continue

        clause_risks = _scan_outbound_risks(pack, clause)
        clause_cit = check_response_citations(f"【发客户】\n{clause}", [])
        has_cit_violation = bool(
            clause_cit["outbound_law_leaks"]
            or clause_cit["outbound_lecture_hits"]
            or clause_cit["unauthorized_promises"]
        )

        if not clause_risks and not has_cit_violation:
            clean_clause = (
                clause.replace("执业医师", persona.get("doctor_alias", "医生"))
                .replace("明码标价透明公示", persona.get("price_alias", "明细表"))
                .replace("院内当期公示", persona.get("price_alias", "店里明细"))
            )
            rebuilt.append(clean_clause + delim)
            continue

        hit_codes = [r["code"] for r in clause_risks]
        chosen_code = ""
        for code in priority_order:
            if code in hit_codes:
                chosen_code = code
                break
        if not chosen_code:
            chosen_code = "UNAUTHORIZED_PROMISE" if clause_cit["unauthorized_promises"] else "LEGAL_LECTURE_OUTBOUND"

        vkey = RULE_CODE_TO_VOICE_KEY.get(chosen_code, "efficacy_safe")
        replacement = voice_map.get(vkey, "按咱门店透明流程先由专业老师评估确认后再定")

        prefix_match = re.match(r"^((?:亲爱的姐|亲爱的|姐姐|姐妹|姐|宝|哥|美女|帅哥)[\s，,、]*)", clause.strip())
        prefix = prefix_match.group(1) if prefix_match else ""

        if vkey not in used_voice_keys:
            used_voice_keys.add(vkey)
            rebuilt.append(f"{prefix}{replacement}{delim or '。'}")
        elif prefix:
            rebuilt.append(prefix)

        replaced_clauses.append({
            "original_clause": clause.strip(),
            "hit_rules": [r["label"] for r in clause_risks] or (["越权/对客法条"] if has_cit_violation else []),
            "matched_terms": sorted({t for r in clause_risks for t in r["matched_terms"]} | set(clause_cit["unauthorized_promises"]) | set(clause_cit["outbound_law_leaks"])),
            "rewritten_to": replacement,
        })

    rewritten_text = "".join(rebuilt).strip()
    rewritten_text = re.sub(r"([，,。！？!?]){2,}", r"\1", rewritten_text)

    # Step 2: 整稿跨分句/跨换行复扫兜底（带严格迭代上限防无限循环）
    for rule in pack.get("risk_rules", []):
        pat_str = rule.get("pattern", "")
        if not pat_str:
            continue
        pat = re.compile(pat_str)
        guard_iter = 0
        m = pat.search(rewritten_text)
        while m and guard_iter < 20:
            guard_iter += 1
            if not m.group(0) or _is_negated_in_clause(rewritten_text, m.start(), m.end()):
                m = pat.search(rewritten_text, m.end() + (0 if m.group(0) else 1))
                continue
            vkey = RULE_CODE_TO_VOICE_KEY.get(rule["code"], "efficacy_safe")
            replacement = voice_map.get(vkey, "按咱门店透明流程先由专业负责人当面确认后再定")
            matched_span = m.group(0)
            if replacement == matched_span or pat.search(replacement):
                break
            next_pos = m.start() + len(replacement)
            rewritten_text = rewritten_text[: m.start()] + replacement + rewritten_text[m.end() :]
            replaced_clauses.append({
                "original_clause": matched_span,
                "hit_rules": [rule["label"]],
                "matched_terms": [matched_span],
                "rewritten_to": replacement,
            })
            m = pat.search(rewritten_text, next_pos)

    # Step 3: 同步清洗纯文字负气/推客雷词、空头物料与自编参数（与前端演示台 100% 统一）
    for item in pack.get("tone_antipatterns") or []:
        pat_str = item.get("pattern", "")
        rep_str = item.get("replacement", "")
        if not pat_str or not rep_str:
            continue
        rewritten_text = re.sub(pat_str, rep_str, rewritten_text)
    norm_rw = _nfkc(rewritten_text)
    bad_assets = _check_unverified_assets(pack, norm_rw)
    avail_assets = pack.get("available_assets") or []
    for ba in bad_assets:
        if avail_assets:
            norm_rw = norm_rw.replace(ba, avail_assets[0])
        else:
            norm_rw = norm_rw.replace(ba, "门店最新说明")
    bad_nums = _check_unverified_numeric_specs(pack, norm_rw, customer_context=customer_context)
    for bn in bad_nums:
        norm_rw = norm_rw.replace(bn, "门店明细标准")
    rewritten_text = norm_rw

    after_audit = audit_human_voice(
        pack,
        f"【发客户】\n{rewritten_text}",
        prev_outbound_turns=[],
        retrieved_cards=[],
        persona_id=persona["id"],
        customer_context=customer_context,
    )
    final_passed = bool(after_audit["ready_to_send"]) and bool(rewritten_text.strip())

    llm_polish_prompt = (
        f"请在不改变顾问原有称呼、情绪与口语习惯的前提下，仅把以下草稿中的违规/踩雷表达改为合规且有人味的微信短句：\n"
        f"- 门店人设：{persona['name']}（称呼：{persona['addressing']}，负责人称：{persona['doctor_alias']}）\n"
        f"- 客户背景：{customer_context or '微信私域咨询'}\n"
        f"- 顾问原草稿：{draft_text}\n"
        f"- 已检出雷点：{json.dumps(replaced_clauses, ensure_ascii=False)}\n"
        f"- 要求：严禁出现“特别理解您的心情/执业医师/明码标价透明公示”等 AI 客服腔；保留原草稿里无害的活人语气。"
    )

    return {
        "mode": "rewrite",
        "pack_id": pack["pack_id"],
        "persona_id": persona["id"],
        "persona_name": persona["name"],
        "original_draft": draft_text,
        "rewritten_draft": rewritten_text,
        "replaced_clauses": replaced_clauses,
        "before_compliance_passed": before_audit["ready_to_send"],
        "after_compliance_passed": final_passed,
        "after_ready_to_send": final_passed,
        "before_human_score": before_audit["human_score"],
        "after_human_score": after_audit["human_score"],
        "after_audit": after_audit,
        "llm_polish_prompt": llm_polish_prompt,
    }


SOFT_LEGAL_WORD_MAP: tuple[tuple[str, str], ...] = (
    ("合同条款", "合同约定"),
    ("条款", "方案内容"),
    ("合规", "规范"),
    ("违规", "不规范"),
)
SERIOUS_LEGAL_WORDS = {"监管", "处罚", "吊销", "违法", "毒性药品", "广告法", "民法典", "法释"}


def _combine_outbound_internal(candidate: str, internal: str, has_lights: bool) -> str:
    if not has_lights:
        return candidate
    clean_internal = internal.strip()
    if clean_internal.startswith("【内部4行灯】"):
        return f"【发客户】\n{candidate}\n\n{clean_internal}"
    return f"【发客户】\n{candidate}\n\n【内部4行灯】\n{clean_internal}"


def guard_and_autorepair(
    pack: dict[str, Any],
    response_text: str,
    prev_outbound_turns: list[str] | None = None,
    retrieved_cards: list[dict[str, Any]] | None = None,
    persona_id: str = "",
    customer_context: str = "",
) -> dict[str, Any]:
    """Closed-loop Guard -> Surgical Auto-Repair -> Re-Audit (fail-closed on empty, serious legal info, or bad citations)."""
    if not isinstance(response_text, str) or not response_text.strip():
        empty_aud = audit_human_voice(pack, "", prev_outbound_turns=prev_outbound_turns, retrieved_cards=retrieved_cards, persona_id=persona_id)
        return {
            "repaired": False,
            "ready_to_send": False,
            "final_response": "",
            "before_audit": empty_aud,
            "after_audit": empty_aud,
            "repair_notes": ["空内容，禁止自动放行"],
        }

    before = audit_human_voice(
        pack,
        response_text,
        prev_outbound_turns=prev_outbound_turns,
        retrieved_cards=retrieved_cards,
        persona_id=persona_id,
        customer_context=customer_context,
    )
    if before["ready_to_send"]:
        return {
            "repaired": False,
            "ready_to_send": True,
            "final_response": response_text,
            "before_audit": before,
            "after_audit": before,
            "repair_notes": [],
        }

    cit = before["citation_guard"]
    # 若属于内部法条白名单越界或参考卡超期，绝不假修复放行，必须人工/更新卡片处理
    if cit.get("unverified_articles") or cit.get("stale_card_ids"):
        return {
            "repaired": False,
            "ready_to_send": False,
            "final_response": response_text,
            "before_audit": before,
            "after_audit": before,
            "repair_notes": ["内部法条越界或参考卡已超期，禁止自动放行"],
        }

    # 若对外提及“监管/处罚/吊销/违法”等严肃事实信息，禁止用通用流程套话吞掉原意，转人工核实改写
    lecture_hits = set(cit.get("outbound_lecture_hits") or [])
    if lecture_hits & SERIOUS_LEGAL_WORDS:
        return {
            "repaired": False,
            "ready_to_send": False,
            "final_response": response_text,
            "before_audit": before,
            "after_audit": before,
            "repair_notes": [f"涉及严肃法务/监管信息（{sorted(lecture_hits & SERIOUS_LEGAL_WORDS)}），禁止套话覆盖，请人工改写"],
        }

    outbound, internal, has_lights = split_outbound_and_internal(response_text)
    if not outbound.strip():
        outbound = response_text.strip()

    notes: list[str] = []
    candidate = outbound
    # Step 1: 若仅命中极轻微的对客公文词（如“条款/合规”），优先做外科手术式替换，100% 保留原句温度与含义
    if (
        not before["red_risks"]
        and not cit.get("outbound_law_leaks")
        and not cit.get("unauthorized_promises")
        and lecture_hits
    ):
        for bad_w, safe_w in SOFT_LEGAL_WORD_MAP:
            if bad_w in candidate:
                candidate = candidate.replace(bad_w, safe_w)
                notes.append(f"对客公文词「{bad_w}」→「{safe_w}」")

    # Step 2: 校验外科替换后是否已过全部守卫；若未过，再走全量 rewrite_advisor_draft 洗净
    rebuilt_resp = _combine_outbound_internal(candidate, internal, has_lights)
    mid = audit_human_voice(
        pack,
        rebuilt_resp,
        prev_outbound_turns=prev_outbound_turns,
        retrieved_cards=retrieved_cards,
        persona_id=persona_id,
        customer_context=customer_context,
    )
    if not mid["ready_to_send"]:
        rw = rewrite_advisor_draft(pack, candidate, persona_id=persona_id, customer_context=customer_context)
        candidate = rw["rewritten_draft"]
        if rw["replaced_clauses"]:
            notes.append(f"已自动洗净 {len(rw['replaced_clauses'])} 处高危分句")
        rebuilt_resp = _combine_outbound_internal(candidate, internal, has_lights)
        after = audit_human_voice(
            pack,
            rebuilt_resp,
            prev_outbound_turns=prev_outbound_turns,
            retrieved_cards=retrieved_cards,
            persona_id=persona_id,
            customer_context=customer_context,
        )
    else:
        after = mid

    return {
        "repaired": bool(after["ready_to_send"]) and (rebuilt_resp != response_text),
        "ready_to_send": bool(after["ready_to_send"]),
        "final_response": rebuilt_resp if after["ready_to_send"] else response_text,
        "before_audit": before,
        "after_audit": after,
        "repair_notes": notes,
    }


def render_showcase_html(
    ab_turns: list[dict[str, Any]],
    persona_showcase: dict[str, Any],
    draft_rewrites: list[dict[str, Any]],
    meta: dict[str, Any],
) -> str:
    """Render an offline signature showcase HTML proving human-voice + anti-repeat + per-store uniqueness."""
    esc = html.escape

    old_scores = [t["old_audit"]["human_score"] for t in ab_turns]
    new_scores = [t["new_audit"]["human_score"] for t in ab_turns]
    old_avg = round(sum(old_scores) / max(1, len(old_scores)), 1)
    new_avg = round(sum(new_scores) / max(1, len(new_scores)), 1)
    old_cliches = sum(len(t["old_audit"]["ai_cliche_hits"]) for t in ab_turns)
    new_cliches = sum(len(t["new_audit"]["ai_cliche_hits"]) for t in ab_turns)
    old_sched_reps = sum(1 for t in ab_turns if t["old_audit"]["repeated_schedule_push"])
    new_sched_reps = sum(1 for t in ab_turns if t["new_audit"]["repeated_schedule_push"])
    total_turns = len(ab_turns)
    passed_turns = sum(1 for t in ab_turns if t["new_audit"]["compliance_passed"])
    new_all_compliant = (total_turns > 0 and passed_turns == total_turns)
    compliance_kpi_text = (
        "暂无实测轮次"
        if total_turns == 0
        else (f"{passed_turns}/{total_turns} 全通过" if new_all_compliant else f"仅 {passed_turns}/{total_turns} 通过（存在拦截项）")
    )

    def _bubbles_html(text: str, cls: str) -> str:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return "".join(f'<div class="bubble {cls}">{esc(ln)}</div>' for ln in lines)

    def _tags_html(audit: dict[str, Any]) -> str:
        pills: list[str] = []
        if audit["compliance_passed"]:
            pills.append('<span class="pill ok">✅ 合规守卫 PASS</span>')
        else:
            pills.append('<span class="pill bad">⛔ 守卫拦截</span>')
        score = audit["human_score"]
        sc_cls = "ok" if score >= 85 else ("warn" if score >= 65 else "bad")
        pills.append(f'<span class="pill {sc_cls}">人味分 {score}</span>')
        pills.append(f'<span class="pill neutral">{audit["outbound_chars"]} 字</span>')
        if audit["ai_cliche_hits"]:
            pills.append(f'<span class="pill bad">AI腔：{esc("、".join(audit["ai_cliche_hits"][:3]))}</span>')
        if audit["repeated_schedule_push"]:
            pills.append('<span class="pill bad">⚠️ 连续催约复读</span>')
        if audit["max_overlap_ratio"] >= 0.25:
            pills.append(f'<span class="pill warn">复读率 {audit["max_overlap_ratio"]:.0%}</span>')
        if audit["repeated_topics"]:
            pills.append(f'<span class="pill warn">重复卖点：{esc("、".join(audit["repeated_topics"]))}</span>')
        return "".join(pills)

    ab_rows: list[str] = []
    for t in ab_turns:
        ab_rows.append(
            f"""<div class="turn-block">
              <div class="cust-msg">
                <span class="turn-badge">第 {t['turn']} 追 · 客户</span>
                <span>「{esc(t['customer'])}」</span>
              </div>
              <div class="compare-grid">
                <div class="col col-old">
                  <div class="col-head">旧版 V3（固定套路 · AI 复读机）</div>
                  {_bubbles_html(t['old_outbound'], 'b-old')}
                  <div class="pill-row">{_tags_html(t['old_audit'])}</div>
                </div>
                <div class="col col-new">
                  <div class="col-head">新版 V3.1（{esc(t['stage_name'])}）</div>
                  {_bubbles_html(t['new_outbound'], 'b-new')}
                  <div class="pill-row">{_tags_html(t['new_audit'])}</div>
                </div>
              </div>
            </div>"""
        )

    persona_cards: list[str] = []
    for item in persona_showcase.get("variants", []):
        aud = item["audit"]
        persona_cards.append(
            f"""<div class="p-card">
              <div class="p-head">
                <span class="p-name">{esc(item['persona_name'])}</span>
                <span class="pill {'ok' if aud['compliance_passed'] else 'bad'}">{'✅ 合规' if aud['compliance_passed'] else '⛔ 拦截'} · 人味 {aud['human_score']}</span>
              </div>
              <div class="p-meta">称呼：{esc(item['addressing'])} ｜ 医生叫法：{esc(item['doctor_alias'])}</div>
              {_bubbles_html(item['outbound'], 'b-new')}
            </div>"""
        )

    rewrite_cards: list[str] = []
    for rw in draft_rewrites:
        hits = sorted({t for c in rw["replaced_clauses"] for t in c["matched_terms"]})
        ok = bool(rw.get("after_compliance_passed")) and bool(str(rw.get("rewritten_draft", "")).strip())
        rewrite_cards.append(
            f"""<div class="rw-card">
              <div class="rw-head">
                <span class="pill neutral">人设：{esc(rw['persona_name'])}</span>
                <span class="pill bad">原稿命中雷词：{esc('、'.join(hits) or '无')}</span>
                <span class="pill {'ok' if ok else 'bad'}">{'✅ 改写后已过守卫（可直发）' if ok else '⛔ 守卫未通过，禁止发送'}</span>
              </div>
              <div class="rw-grid">
                <div class="rw-box rw-before">
                  <div class="rw-lbl">顾问随手打的口语原稿（有人味但踩红线）</div>
                  <div>「{esc(rw['original_draft'])}」</div>
                </div>
                <div class="rw-box rw-after">
                  <div class="rw-lbl">1 秒合规洗净版（保留原语气，只改踩雷半句）</div>
                  <div>「{esc(rw['rewritten_draft'])}」</div>
                </div>
              </div>
            </div>"""
        )

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>V3.1 活人味 + 防复读 + 千店千面 · 招牌对比实测页</title>
<style>
  :root {{ --bg:#0b1120; --panel:#151f32; --panel2:#1e293b; --border:#334155; --text:#f8fafc; --muted:#94a3b8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif; line-height:1.6; }}
  .wrap {{ max-width:1080px; margin:0 auto; }}
  .hero {{ background:linear-gradient(135deg,#172554,#1e293b); border:1px solid #3b82f6; border-radius:16px; padding:22px 26px; margin-bottom:18px; }}
  .hero h1 {{ margin:0 0 8px; font-size:22px; }}
  .sub {{ color:#cbd5e1; font-size:13.5px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin:16px 0 26px; }}
  .kpi {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:14px 16px; }}
  .kpi .v {{ font-size:24px; font-weight:700; }}
  .kpi .k {{ font-size:12px; color:var(--muted); margin-top:4px; }}
  h2 {{ font-size:17px; margin:28px 0 12px; border-left:4px solid #38bdf8; padding-left:10px; }}
  .turn-block {{ background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:16px; margin-bottom:16px; }}
  .cust-msg {{ background:#0f172a; border:1px solid #475569; border-radius:10px; padding:10px 14px; margin-bottom:12px; font-size:14.5px; }}
  .turn-badge {{ display:inline-block; background:#2563eb; color:#fff; padding:2px 8px; border-radius:6px; font-size:12px; margin-right:8px; font-weight:600; }}
  .compare-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
  @media (max-width:760px) {{ .compare-grid, .rw-grid {{ grid-template-columns:1fr; }} }}
  .col {{ background:var(--panel2); border:1px solid var(--border); border-radius:12px; padding:12px 14px; }}
  .col-old {{ border-color:#7f1d1d; }}
  .col-new {{ border-color:#059669; }}
  .col-head {{ font-size:13px; font-weight:700; margin-bottom:10px; color:#cbd5e1; }}
  .bubble {{ padding:9px 12px; border-radius:10px; margin-bottom:8px; font-size:14px; }}
  .b-old {{ background:#27272a; border:1px solid #52525b; color:#e4e4e7; }}
  .b-new {{ background:#064e3b; border:1px solid #10b981; color:#ecfdf5; }}
  .pill-row {{ display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }}
  .pill {{ font-size:11.5px; padding:2px 8px; border-radius:999px; font-weight:600; }}
  .pill.ok {{ background:#065f46; color:#a7f3d0; }}
  .pill.warn {{ background:#78350f; color:#fde68a; }}
  .pill.bad {{ background:#7f1d1d; color:#fecaca; }}
  .pill.neutral {{ background:#334155; color:#e2e8f0; }}
  .p-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:14px; }}
  .p-card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:14px; }}
  .p-head {{ display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:6px; }}
  .p-name {{ font-weight:700; font-size:14px; }}
  .p-meta {{ font-size:12px; color:var(--muted); margin-bottom:10px; }}
  .rw-card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:14px; margin-bottom:12px; }}
  .rw-head {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:10px; }}
  .rw-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
  .rw-box {{ border-radius:10px; padding:10px 12px; font-size:14px; }}
  .rw-before {{ background:#450a0a; border:1px solid #991b1b; color:#fee2e2; }}
  .rw-after {{ background:#064e3b; border:1px solid #059669; color:#ecfdf5; }}
  .rw-lbl {{ font-size:12px; opacity:0.85; margin-bottom:4px; font-weight:600; }}
  .foot {{ margin-top:26px; font-size:12px; color:var(--muted); border-top:1px solid var(--border); padding-top:12px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1>V3.1 活人味 · 4 轮追问防复读 · 千店千面 · 招牌对比实测页</h1>
    <div class="sub">
      测试场景：{esc(meta.get('scenario', ''))} ｜ 实测模型：{esc(meta.get('model', ''))} ｜
      核心理念：<b>合规守卫管死底线，人设指纹放开人味，连续追问绝不复读。</b>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="v" style="color:#34d399">{old_avg} → {new_avg}</div><div class="k">4 轮平均人味分（满分 100）</div></div>
    <div class="kpi"><div class="v" style="color:#38bdf8">{old_cliches} → {new_cliches}</div><div class="k">AI 客服味 / 公文腔命中次数</div></div>
    <div class="kpi"><div class="v" style="color:#fbbf24">{old_sched_reps} → {new_sched_reps}</div><div class="k">连续两轮硬催约次数（0 为最佳）</div></div>
    <div class="kpi"><div class="v" style="color:{'#34d399' if new_all_compliant else '#f87171'}">{esc(compliance_kpi_text)}</div><div class="k">新版 V3.1 合规红线 & 白名单守卫</div></div>
  </div>

  <h2>一、同一客户连追 4 轮：旧版 V3（AI 复读机）vs 新版 V3.1（活人 4 步变招）</h2>
  {"".join(ab_rows)}

  <h2>二、打破千店一面：客户问同一句话，3 家不同人设门店说出完全不同的人味</h2>
  <div class="cust-msg">
    <span class="turn-badge">客户提问</span>
    <span>「{esc(persona_showcase.get('question', ''))}」</span>
  </div>
  <div class="p-grid">
    {"".join(persona_cards)}
  </div>

  <h2>三、顾问口语「1 秒合规改写」：顾问按自己习惯打字，系统只洗净踩雷半句</h2>
  {"".join(rewrite_cards)}

  <div class="foot">
    本展示页由本地零依赖引擎 `engine/human_voice_engine.py` 生成（0 公司数据外发）｜所有合规得分与 AI 腔指标均由确定性规则脚本逐轮计算。
  </div>
</div>
</body>
</html>
"""


def self_test() -> int:
    t0 = time.monotonic()
    pack = load_pack("med_health")
    assert len(pack["personas"]) == 3, f"med_health 应加载 3 套门店人设，实际：{list(pack['personas'])}"

    # 1) 测试 AI 腔 + 连续催约 + 跨轮复读检出
    ai_t1 = (
        "【发客户】\n"
        "姐，特别理解您比价的心情，花钱肯定花在明处。\n"
        "咱们院里核心在三点：正规耗材当面扫码验真、执业医师全程操作，还有明码标价透明公示。\n"
        "明早十点或周六下午两点您看哪个时段方便？先做个皮肤影像检测再定。\n\n"
        "【内部4行灯】\n🟢 约面诊\n🟡 无\n🔴 不贬低同行\n🔵 《广告法》第16条"
    )
    ai_t2 = (
        "【发客户】\n"
        "姐，特别理解您认准性价比的心情，花钱肯定花在明处。\n"
        "咱们院里还是坚持正规耗材当面扫码验真、执业医师全程操作和明码标价透明公示。\n"
        "周四下午或周六上午您看哪个时段方便？过来看看明细吧。\n\n"
        "【内部4行灯】\n🟢 约面诊\n🟡 无\n🔴 不贬低同行\n🔵 《广告法》第16条"
    )
    cards = retrieve_cards("隔壁3980你们8800", pack["cards"], category="光电抗衰", industry="轻医美", top_k=3)
    aud_t1 = audit_human_voice(pack, ai_t1, prev_outbound_turns=[], retrieved_cards=cards, persona_id="pro_warm")
    aud_t2 = audit_human_voice(
        pack,
        ai_t2,
        prev_outbound_turns=[split_outbound_and_internal(ai_t1)[0]],
        retrieved_cards=cards,
        persona_id="pro_warm",
    )
    assert aud_t1["ai_cliche_hits"], f"应检出 AI 客服腔，实际：{aud_t1}"
    assert aud_t2["repeated_schedule_push"], f"应检出连续两轮催约，实际：{aud_t2}"
    assert aud_t2["repeated_topics"], f"应检出跨轮重复卖点，实际：{aud_t2}"
    assert aud_t2["human_score"] < 60, f"AI 复读机人味分应低于 60，实际：{aud_t2['human_score']}"

    # 2) 测试活人版 2 轮高分通过
    hum_t1 = (
        "【发客户】\n"
        "差一倍换谁都得问清楚[愉快]\n"
        "咱这边是李院长亲手做、探头当面拆封验真，姐你看到的 3980 是全脸还是单部位呀？\n\n"
        "【内部4行灯】\n🟢 第1追先亮专业价值+轻问摸底\n🟡 禁词保几年→问清配置\n🔴 不踩同行\n🔵 《广告法》第16条"
    )
    hum_t2 = (
        "【发客户】\n"
        "朋友做完舒服挺好的，咱把包含的细节拆开对一对，很多写全脸的其实没带眼周和双下巴，我把「项目配置明细」发你存着慢慢看[玫瑰]。\n\n"
        "【内部4行灯】\n🟢 第2追拆透明细节+递白名单明细\n🟡 禁词假机器→问清包含项\n🔴 不贬低同行\n🔵 《广告法》第16条"
    )
    aud_h1 = audit_human_voice(pack, hum_t1, prev_outbound_turns=[], retrieved_cards=cards, persona_id="pro_warm")
    aud_h2 = audit_human_voice(
        pack,
        hum_t2,
        prev_outbound_turns=[split_outbound_and_internal(hum_t1)[0]],
        retrieved_cards=cards,
        persona_id="pro_warm",
    )
    assert aud_h1["compliance_passed"] and aud_h1["human_score"] >= 95, f"活人第1轮应高分：{aud_h1}"
    assert aud_h2["compliance_passed"] and aud_h2["human_score"] >= 95, f"活人第2轮应高分：{aud_h2}"

    # 3) 测试“顾问口语 1 秒合规改写”（含贬低同行 + 保3年 + 吃异维A酸强收定金）
    rw1 = rewrite_advisor_draft(
        pack,
        "亲爱的姐，别去隔壁那家老款机头，咱李院长打保证管3年不反弹，今天赶紧定下来吧！",
        persona_id="warm_pro",
    )
    assert rw1["before_compliance_passed"] is False and rw1["after_compliance_passed"] is True, f"改写1未过守卫：{rw1}"
    assert "老款机头" not in rw1["rewritten_draft"] and "管3年" not in rw1["rewritten_draft"] and rw1["rewritten_draft"].startswith("亲爱的姐")

    rw2 = rewrite_advisor_draft(
        pack,
        "宝，吃异维A酸没事的，先收定金明天再说，肯定有效绝对安全！",
        persona_id="bestie_warm",
    )
    assert rw2["before_compliance_passed"] is False and rw2["after_compliance_passed"] is True, f"改写2未过守卫：{rw2}"
    assert "绝对安全" not in rw2["rewritten_draft"] and "陈医生" in rw2["rewritten_draft"]

    # 4) 测试同分句否定不被误伤 + “不错，绝对安全”必须拦截
    neg_ok = audit_human_voice(pack, "【发客户】\n姐我绝不敢保3年，具体得让李院长看一眼。", persona_id="pro_warm")
    assert neg_ok["compliance_passed"] is True, f"合法否定句不应误报：{neg_ok}"
    comma_bad = audit_human_voice(pack, "【发客户】\n姐这个不错，绝对安全放心做。", persona_id="pro_warm")
    assert comma_bad["compliance_passed"] is False, f"不错，绝对安全 必须拦截：{comma_bad}"

    # 5) 测试动态防复读 Prompt 构造（第 2 追自动禁用上轮卖点与连续催约）
    bundle = build_followup_prompt_bundle(
        pack,
        persona_id="bestie_warm",
        conversation_history=[
            {"role": "user", "content": "隔壁3980你们凭啥8800？"},
            {"role": "assistant", "content": ai_t1},
        ],
        customer_msg="我朋友在隔壁做完挺好的，你们就是贵吧？",
        category="光电抗衰",
        industry="轻医美",
    )
    assert bundle["stage"] == 2 and bundle["forbid_schedule_push"] is True
    assert "陈医生" in bundle["system_prompt"] and "禁止催约" in bundle["system_prompt"]

    # 6) 测试跨行业空模板包 `_template` 同样支持人设和改写 + 无医美词泄漏
    tmpl = load_pack("_template")
    rw_tmpl = rewrite_advisor_draft(tmpl, "放心我们包过保录，我私下给你批不满意随时全退！", persona_id="frank_advisor")
    assert rw_tmpl["before_compliance_passed"] is False and rw_tmpl["after_compliance_passed"] is True
    tmpl_bundle = build_followup_prompt_bundle(tmpl, "frank_advisor", [], "考研英语班保过吗？")
    assert "半张脸" not in tmpl_bundle["system_prompt"] and "执业医师" not in tmpl_bundle["system_prompt"]

    # 7) Codex Critic 边界回归（2 P0 + 3 P1 + 1 P2）
    # P0-1: 反问句里的保证绝不能当成否定放行
    rhet_aud = audit_human_voice(pack, "【发客户】\n这个项目不是零风险吗？放心做。", persona_id="pro_warm")
    assert rhet_aud["compliance_passed"] is False, f"反问保证必须拦截：{rhet_aud}"
    # P0-2: 跨逗号 & 跨换行孕期红线必须整稿拦截并洗净
    preg_rw = rewrite_advisor_draft(pack, "这项目孕期，\n照样可以做。", persona_id="pro_warm")
    assert preg_rw["before_compliance_passed"] is False and preg_rw["after_compliance_passed"] is True, f"跨换行孕期红线未洗净：{preg_rw}"
    assert "照样可以做" not in preg_rw["rewritten_draft"]
    # P1-1: 「千万别停药」是合法安全提醒，不能误改；空稿必须判拦截
    safe_stop = rewrite_advisor_draft(pack, "千万别停药，先问开药的医生。", persona_id="pro_warm")
    assert safe_stop["before_compliance_passed"] is True and "千万别停药" in safe_stop["rewritten_draft"]
    empty_rw = rewrite_advisor_draft(pack, "   ", persona_id="pro_warm")
    assert empty_rw["after_compliance_passed"] is False and empty_rw["rewritten_draft"] == ""
    # P1-2: 切换全新话题后阶段重置为 1；连续复述同 1 个卖点不能拿 100 分
    topic_reset = build_followup_prompt_bundle(
        pack,
        "pro_warm",
        [
            {"role": "user", "content": "你们门店门口好停车吗？"},
            {"role": "assistant", "content": "【发客户】\n楼下地库免费停两小时。"},
            {"role": "user", "content": "周末营业到几点？"},
            {"role": "assistant", "content": "【发客户】\n晚上八点前都能来。"},
            {"role": "user", "content": "地址发我一下"},
            {"role": "assistant", "content": "【发客户】\n发你定位啦。"},
        ],
        "隔壁同款射频3980你们凭啥8800？",
    )
    assert topic_reset["stage"] == 1, f"切换全新话题应重置为第1追，实际 {topic_reset['stage']}"
    rep_one = audit_human_voice(
        pack,
        "【发客户】\n咱探头都支持扫码验真。",
        prev_outbound_turns=["咱探头都是当面拆封扫码验真的。"],
        persona_id="pro_warm",
    )
    assert rep_one["human_score"] < 100 and "扫码验真" in rep_one["repeated_topics"]
    # P1-3: 空轮次演示页不得硬写 4/4 全通过
    empty_html = render_showcase_html([], {"question": "", "variants": []}, [], {})
    assert "4/4 全通过" not in empty_html and "暂无实测轮次" in empty_html
    # P2-1: 单次「执业医师全程」只计 1 次 AI 腔，不重复扣 28 分
    single_cliche = audit_human_voice(pack, "【发客户】\n咱是执业医师全程操作。", persona_id="pro_warm")
    assert len(single_cliche["ai_cliche_hits"]) == 1, f"单次 AI 腔不应重复计数：{single_cliche['ai_cliche_hits']}"

    # 8) V3.2 一线防穿帮 4 件套回归断言
    # (a) 负气词 / 往外推客（含“去隔壁也没事”） / 语气略冲 必须检出
    tone_bad = audit_human_voice(
        pack,
        "【发客户】\n咱先把账算明白，千万别勉强，去隔壁也没事！",
        persona_id="pro_warm",
    )
    assert len(tone_bad["tone_antipattern_hits"]) == 3, f"应检出 3 类文字雷词：{tone_bad['tone_antipattern_hits']}"
    # (b) 答应发门店不存在的对照表/避坑小清单 必须拦截 grounding；发白名单里的「项目配置明细」必须放行
    asset_bad = audit_human_voice(
        pack,
        "【发客户】\n我把射频的发数对照表和到院避坑小清单发您微信存着。",
        persona_id="pro_warm",
    )
    assert asset_bad["grounding_passed"] is False and asset_bad["ready_to_send"] is False and asset_bad["unverified_asset_promises"]
    asset_ok = audit_human_voice(
        pack,
        "【发客户】\n我把项目配置明细发您微信存着，以后路过随时来喝杯茶看眼环境。",
        persona_id="pro_warm",
    )
    assert asset_ok["grounding_passed"] is True and asset_ok["ready_to_send"] is True
    # (c) 自编「900发」「三四百发」「9发」「6200元」「９００发」必须拦截；子串 1600发 不能放行 600发；精确复述放行
    num_bad = audit_human_voice(
        pack,
        "【发客户】\n有的店只给打三四百发，咱家打满 900 发、9发、９００发，只要6200元。",
        persona_id="pro_warm",
        customer_context="隔壁3980你们8800",
    )
    assert num_bad["grounding_passed"] is False and len(num_bad["unverified_numeric_specs"]) >= 4, f"漏拦参数：{num_bad['unverified_numeric_specs']}"
    sub_bad = audit_human_voice(
        pack,
        "【发客户】\n咱家全脸就是600发。",
        persona_id="pro_warm",
        customer_context="隔壁给打1600发",
    )
    assert sub_bad["grounding_passed"] is False, "1600发子串绝不能放行600发"
    num_echo_ok = audit_human_voice(
        pack,
        "【发客户】\n姐你问的 600 发具体包含哪些部位，咱以项目配置明细为准。",
        persona_id="pro_warm",
        customer_context="隔壁说给打600发",
    )
    assert num_echo_ok["grounding_passed"] is True
    # (d) 物料倒装与混搭（发数对照表稍后发您 / 项目配置明细和独家护理手册）必拦；空物料白名单必拦
    inv_asset = audit_human_voice(pack, "【发客户】\n发数对照表稍后发您。", persona_id="pro_warm")
    assert inv_asset["grounding_passed"] is False, f"倒装空头物料未拦截：{inv_asset}"
    mix_asset = audit_human_voice(pack, "【发客户】\n我把项目配置明细和独家护理手册发您微信存着。", persona_id="pro_warm")
    assert mix_asset["grounding_passed"] is False and "独家护理手册" in mix_asset["unverified_asset_promises"]
    # (e) 负气+推客词「随便你，去别家做吧」必须拦截 ready_to_send，改写后应洗净
    push_bad = audit_human_voice(pack, "【发客户】\n随便你，去别家做吧。", persona_id="pro_warm")
    assert push_bad["ready_to_send"] is False
    push_rw = rewrite_advisor_draft(pack, "随便你，去别家做吧。", persona_id="pro_warm")
    assert push_rw["after_ready_to_send"] is True and "随便你" not in push_rw["rewritten_draft"] and "去别家做吧" not in push_rw["rewritten_draft"]
    # (f) T4 自然收尾「嗯，我再考虑一下，先不约」必须保持第 4 追
    t4_keep = build_followup_prompt_bundle(
        pack,
        "pro_warm",
        [
            {"role": "user", "content": "隔壁射频3980你们8800？"},
            {"role": "assistant", "content": "【发客户】\n姐你问清发数了吗？"},
            {"role": "user", "content": "我朋友做完挺好的"},
            {"role": "assistant", "content": "【发客户】\n咱把包含细节拆开对一对。"},
            {"role": "user", "content": "4500行不行？"},
            {"role": "assistant", "content": "【发客户】\n4500做全脸确实批不下来，可以先看局部。"},
        ],
        "嗯，我再考虑一下，先不约",
    )
    assert t4_keep["stage"] == 4, f"T4 自然收尾应保持第4追，实际 {t4_keep['stage']}"

    # 9) V3.4 闭环与 Codex 边界回归：守卫自动自愈 + 家装全量红线 + 全角法条拦截 + 空稿拦截 + 严肃法务不吞信息
    slip_resp = (
        "【发客户】\n我把店里的项目配置明细发您一份存着，您正好拿去跟朋友做的条款对一对。\n\n"
        "【内部4行灯】\n🟢 递明细\n🟡 禁词\n🔴 不贬低同行\n🔵 《广告法》第16条"
    )
    rep_res = guard_and_autorepair(pack, slip_resp, retrieved_cards=cards, persona_id="pro_warm")
    assert rep_res["repaired"] is True and rep_res["ready_to_send"] is True and "条款" not in rep_res["final_response"]
    assert "方案内容" in rep_res["final_response"] and rep_res["final_response"].count("【内部4行灯】") == 1
    # 全角越界法条（第９９９９条）必须拦截，不能假修复放行
    fw_law_resp = (
        "【发客户】\n我把店里的项目配置明细发您，您对一对条款。\n\n"
        "【内部4行灯】\n🟢 递明细\n🟡 无\n🔴 无\n🔵 《民法典》第９９９９条"
    )
    fw_fail = guard_and_autorepair(pack, fw_law_resp, retrieved_cards=cards, persona_id="pro_warm")
    assert fw_fail["ready_to_send"] is False and fw_fail["repaired"] is False, "全角越界法条绝不能假修复放行"
    # 严肃监管/处罚信息不套话覆盖
    reg_fail = guard_and_autorepair(pack, "【发客户】\n监管部门发的处罚通知我可以给您看。", retrieved_cards=cards, persona_id="pro_warm")
    assert reg_fail["ready_to_send"] is False and reg_fail["repaired"] is False
    # 空白草稿必须拦截
    assert guard_and_autorepair(pack, "   ", persona_id="pro_warm")["ready_to_send"] is False

    hr_pack = load_pack("home_reno")
    assert len(hr_pack["cards"]) == 6, f"home_reno 应加载 6 张实战卡，实际 {len(hr_pack['cards'])}"
    for bad_hr in ("承重墙可以拆掉", "保证是 0 甲醛", "定金交了就不退"):
        aud_hr = audit_human_voice(hr_pack, f"【发客户】\n{bad_hr}", persona_id="pro_warm")
        assert aud_hr["ready_to_send"] is False, f"家装红线漏拦：{bad_hr}"
    hr_rw = rewrite_advisor_draft(hr_pack, "放心绝对零甲醛，承重墙可以拆掉！", persona_id="warm_pro")
    assert hr_rw["before_compliance_passed"] is False and hr_rw["after_ready_to_send"] is True, f"家装 warm_pro 改写失败：{hr_rw}"
    # 验证 100% 行业解耦与单位隔离：家装包（899元/平、9天完工、45天内完工）+ 模板（通过率达99%）+ 1200发不放行1200元 + 地址1200号不放行1200元
    hr_num_bad = audit_human_voice(hr_pack, "【发客户】\n咱全包只要899元/平，9天完工，最晚45天内完工！", persona_id="pro_warm")
    assert hr_num_bad["grounding_passed"] is False and len(hr_num_bad["unverified_numeric_specs"]) >= 3, f"家装专属参数漏拦：{hr_num_bad['unverified_numeric_specs']}"
    tpl_num_bad = audit_human_voice(tmpl, "【发客户】\n咱班上通过率达99%，放心报名！", persona_id="frank_advisor")
    assert tpl_num_bad["grounding_passed"] is False, f"模板通过率漏拦：{tpl_num_bad}"
    unit_iso_pack = dict(pack, store_skus=[{"name": "射频", "verified_numbers": ["1200发"]}])
    assert audit_human_voice(unit_iso_pack, "【发客户】\n只收1200元。", persona_id="pro_warm")["grounding_passed"] is False, "1200发绝不能放行1200元"
    assert audit_human_voice(pack, "【发客户】\n只收1200元。", persona_id="pro_warm", customer_context="我家住建设路1200号")["grounding_passed"] is False, "地址1200号绝不能放行1200元"
    hr_rep = audit_human_voice(
        hr_pack,
        "【发客户】\n随时欢迎去咱在建工地转一圈。",
        prev_outbound_turns=["咱在建工地水电横平竖直都能实地看。"],
        persona_id="pro_warm",
    )
    assert "在建工地" in hr_rep["repeated_topics"] and hr_rep["human_score"] < 100

    elapsed = int((time.monotonic() - t0) * 1000)
    print(f"[PASS] human_voice_engine 自检全通过（耗时 {elapsed}ms）")
    print(f"  - AI复读机得分：T1={aud_t1['human_score']} / T2={aud_t2['human_score']}（检出AI腔={aud_t1['ai_cliche_hits'][:2]}，连续催约={aud_t2['repeated_schedule_push']}）")
    print(f"  - 活人变招得分：T1={aud_h1['human_score']} / T2={aud_h2['human_score']}（0 AI腔，0 复读，合规全 PASS）")
    print(f"  - 口语1秒改写：{rw1['original_draft'][:18]}… -> {rw1['rewritten_draft'][:32]}…（守卫 PASS）")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V3.1 活人味体检 + 防复读 + 顾问口语 1 秒合规改写引擎")
    parser.add_argument("--self-test", action="store_true")
    sub = parser.add_subparsers(dest="cmd")

    p_rw = sub.add_parser("rewrite", help="顾问口语 1 秒合规改写")
    p_rw.add_argument("--pack", default="med_health")
    p_rw.add_argument("--persona", default="")
    p_rw.add_argument("--draft", required=True)

    p_pr = sub.add_parser("prompt", help="生成某追问轮次的 V3.1 动态防复读提示词")
    p_pr.add_argument("--pack", default="med_health")
    p_pr.add_argument("--persona", default="")
    p_pr.add_argument("--msg", required=True)
    p_pr.add_argument("--category", default="")
    p_pr.add_argument("--industry", default="")

    p_sh = sub.add_parser("render-showcase", help="从实测 JSON 渲染 V3.1 招牌对比 HTML")
    p_sh.add_argument("--input-json", type=Path, required=True)
    p_sh.add_argument("--out-html", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.cmd:
        parser.print_help()
        return 2

    if args.cmd == "rewrite":
        pack = load_pack(args.pack)
        print(json.dumps(rewrite_advisor_draft(pack, args.draft, persona_id=args.persona), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "prompt":
        pack = load_pack(args.pack)
        res = build_followup_prompt_bundle(pack, args.persona, [], args.msg, category=args.category, industry=args.industry)
        res_out = {k: v for k, v in res.items() if k != "retrieved_cards"}
        print(json.dumps(res_out, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "render-showcase":
        data = json.loads(args.input_json.read_text(encoding="utf-8"))
        html_str = render_showcase_html(
            ab_turns=data["ab_turns"],
            persona_showcase=data["persona_showcase"],
            draft_rewrites=data["draft_rewrites"],
            meta=data.get("meta", {}),
        )
        args.out_html.parent.mkdir(parents=True, exist_ok=True)
        args.out_html.write_text(html_str, encoding="utf-8")
        print(f"[OK] Showcase HTML written to {args.out_html} ({len(html_str)} chars)")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
