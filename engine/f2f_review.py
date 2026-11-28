#!/usr/bin/env python3
"""Face-to-Face (F2F) Sales & Compliance Copilot Engine (zero-dependency stdlib).

Works with ANY pluggable industry pack in `packs/<pack_id>/pack.json`:
1. `prep`   - 会前 3 分钟口袋备战卡（开场1句 + 防怼接招 + 现场雷词 + 法条白名单）
2. `sos`    - 会中 1 秒红黄绿灯极简提词（<=35字，适配手机/智能手表）
3. `review` - 会后面诊录音转写复盘（红灯风险雷达 + 丢单购买信号诊断 + 24h微信追单气泡 + 独立HTML演示页）
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ENGINE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ENGINE_DIR.parent
SCRIPTS_DIR = PROJECT_DIR / "eval" / "scripts"
for _p in (ENGINE_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from card_retriever_v3 import retrieve_cards  # noqa: E402
from citation_guard_v3 import check_response_citations  # noqa: E402
from pack_loader import list_packs, load_pack  # noqa: E402

DEFAULT_SAMPLE_TRANSCRIPT = ENGINE_DIR / "sample_f2f_transcript.json"

FIRST_TURN_RE = re.compile(r"\*\*首轮\*\*\s*\n((?:>.*\n?)+)")
BRANCH_B_RE = re.compile(r"[-*]\s*\*\*分支\s*B[^：:*\n]*[:：]?\*\*\s*[:：]?\s*(.+)")
BRANCH_C_RE = re.compile(r"[-*]\s*\*\*分支\s*C[^：:*\n]*[:：]?\*\*\s*[:：]?\s*(.+)")
GREEN_LINE_RE = re.compile(r"🟢[^：:]*[:：]\s*(.+)")
YELLOW_LINE_RE = re.compile(r"🟡[^：:]*[:：]\s*(.+)")
RED_LINE_RE = re.compile(r"🔴[^：:]*[:：]\s*(.+)")
BLUE_LINE_RE = re.compile(r"🔵[^：:]*[:：]\s*(.+)")


def _extract_card_sections(card: dict[str, Any]) -> dict[str, Any]:
    body = card.get("safe_body", "")
    first_lines: list[str] = []
    fm = FIRST_TURN_RE.search(body)
    if fm:
        for ln in fm.group(1).splitlines():
            s = re.sub(r"^>\s*", "", ln).strip()
            if s:
                first_lines.append(s)

    def _pick(pat: re.Pattern[str]) -> str:
        m = pat.search(body)
        return m.group(1).strip() if m else ""

    return {
        "id": card["id"],
        "category": card["category"],
        "scenario": card["scenario"],
        "verified_at": card["verified_at"],
        "stale": card["stale"],
        "first_bubbles": first_lines,
        "branch_b": _pick(BRANCH_B_RE),
        "branch_c": _pick(BRANCH_C_RE),
        "green": _pick(GREEN_LINE_RE),
        "yellow": _pick(YELLOW_LINE_RE),
        "red": _pick(RED_LINE_RE),
        "blue": _pick(BLUE_LINE_RE),
        "law_articles": card.get("law_articles", []),
    }


NEGATION_CLAUSE_END_RE = re.compile(
    r"(?:不能|无法|不会|绝不|不敢|绝不敢|千万别|一定别|万万别|切勿|严禁|不要|切忌|禁止|不可|没法|难以|并非|不是|(?<![特分告区])别)(?:说|写|乱|轻信|承诺|保证|宣称|承诺说|打包票|拍胸脯|乱保|乱写|敢|自己|自行|随便)?$"
)
RHETORICAL_PREFIX_RE = re.compile(r"(?:不是|岂不|难道不|不就是|还不)$")
RHETORICAL_SUFFIX_RE = re.compile(r"^[^，,。！!；;\n]{0,8}(?:吗|嘛|么|？|\?)")


def _is_negated_in_clause(text: str, match_start: int, match_end: int | None = None) -> bool:
    """Only treat a match as negated when an explicit non-rhetorical negation precedes it in the same clause."""
    # 截取同一分句内（遇到逗号/句号/分号/感叹号/问号即止）的前缀，避免“不错，绝对安全”跨逗号误判
    prefix_window = text[max(0, match_start - 12) : match_start]
    clause_tail = re.split(r"[，,。！？!?；;：\n]", prefix_window)[-1].strip()
    if not NEGATION_CLAUSE_END_RE.search(clause_tail):
        return False
    # 反问句豁免拦截：如“这个项目不是零风险吗？”实际语义为肯定保证，绝不能当成否定放行
    if RHETORICAL_PREFIX_RE.search(clause_tail):
        tail_after = text[match_end if match_end is not None else match_start :]
        if RHETORICAL_SUFFIX_RE.search(tail_after):
            return False
    return True


def build_prep_card(pack: dict[str, Any], tags: str, category: str = "", industry: str = "") -> dict[str, Any]:
    """会前 3 分钟口袋备战卡。"""
    top3 = retrieve_cards(tags, pack["cards"], category=category, industry=industry, top_k=3)
    parsed = [_extract_card_sections(c) for c in top3]
    primary = parsed[0] if parsed else {}

    opener = (
        primary.get("first_bubbles", [""])[0]
        if primary.get("first_bubbles")
        else "先共情客户真实顾虑，把重点拉回透明流程与专业评估方案。"
    )
    counters: list[dict[str, str]] = []
    for p in parsed[:2]:
        spoken = " ".join(p["first_bubbles"][:2]) if p["first_bubbles"] else p["green"]
        counters.append({
            "card_id": p["id"],
            "scenario": f"{p['category']}｜{p['scenario']}",
            "spoken_script": spoken,
            "fallback_step": p["branch_b"] or p["green"],
        })

    taboos = [p["red"] for p in parsed if p["red"]][:3]
    replacements = [p["yellow"] for p in parsed if p["yellow"]][:2]
    whitelist = sorted({a for p in parsed for a in p["law_articles"]})

    return {
        "mode": "prep",
        "pack_id": pack["pack_id"],
        "tags": tags,
        "matched_cards": [
            {"id": p["id"], "category": p["category"], "scenario": p["scenario"], "verified_at": p["verified_at"]}
            for p in parsed
        ],
        "opener_one_liner": opener,
        "spoken_counters": counters,
        "red_taboos": taboos,
        "word_replacements": replacements,
        "law_whitelist": whitelist,
    }


def build_sos_tip(pack: dict[str, Any], utterance: str) -> dict[str, Any]:
    """会中 1 秒红黄绿灯极简提词（<=35字，适配手机/智能手表；硬红线永远优先于绿灯快捷词）。"""
    shortcuts = pack.get("sos_shortcuts", [])

    # 1) 先查 RED 快捷词
    for rule in shortcuts:
        if rule.get("light") == "RED" and any(trig in utterance for trig in rule.get("triggers", [])):
            return {
                "mode": "sos",
                "pack_id": pack["pack_id"],
                "utterance": utterance,
                "light": "RED",
                "one_second_tip": f"🔴 {rule['say']}",
                "source": "sos_shortcut",
            }

    # 2) 硬风控闸门：任何命中行业红/黄线规则的问话，绝不允许被“隔壁/比价”等绿灯快捷词盖过
    for rule in pack.get("risk_rules", []):
        pat_str = rule.get("pattern", "")
        if not pat_str:
            continue
        if re.search(pat_str, utterance):
            sev = rule.get("severity", "RED")
            icon = "🔴" if sev == "RED" else "🟡"
            advice = str(rule.get("advice", ""))
            short_adv = advice[:38].rstrip("，、；") + ("…" if len(advice) > 38 else "")
            return {
                "mode": "sos",
                "pack_id": pack["pack_id"],
                "utterance": utterance,
                "light": sev,
                "one_second_tip": f"{icon} 禁承诺「{rule['label']}」！{short_adv}",
                "source": f"risk_rule:{rule['code']}",
            }

    # 3) 再查 YELLOW / GREEN 快捷词
    for target_light in ("YELLOW", "GREEN"):
        for rule in shortcuts:
            if rule.get("light", "YELLOW") == target_light and any(trig in utterance for trig in rule.get("triggers", [])):
                icon = "🟡" if target_light == "YELLOW" else "🟢"
                return {
                    "mode": "sos",
                    "pack_id": pack["pack_id"],
                    "utterance": utterance,
                    "light": target_light,
                    "one_second_tip": f"{icon} {rule['say']}",
                    "source": "sos_shortcut",
                }

    top = retrieve_cards(utterance, pack["cards"], top_k=1)
    if top:
        sec = _extract_card_sections(top[0])
        spoken = sec["first_bubbles"][0] if sec["first_bubbles"] else sec["green"]
        short_say = spoken[:36].rstrip("，、；") + ("…" if len(spoken) > 36 else "")
        return {
            "mode": "sos",
            "pack_id": pack["pack_id"],
            "utterance": utterance,
            "light": "GREEN",
            "one_second_tip": f"🟢 [{sec['id']}] {short_say}",
            "source": sec["id"],
        }

    return {
        "mode": "sos",
        "pack_id": pack["pack_id"],
        "utterance": utterance,
        "light": "YELLOW",
        "one_second_tip": "🟡 先共情不硬承诺，引导按机构当期公示流程评估确认。",
        "source": "fallback",
    }


def review_transcript(pack: dict[str, Any], transcript_data: dict[str, Any]) -> dict[str, Any]:
    """会后面对面录音转写复盘：红灯雷达 + 丢单购买信号诊断 + 24h微信追单气泡。"""
    turns: list[dict[str, Any]] = transcript_data.get("turns", [])
    category = str(transcript_data.get("category", ""))
    industry = str(transcript_data.get("industry", ""))
    full_text = " ".join(str(t.get("text", "")) for t in turns)

    top3 = retrieve_cards(full_text, pack["cards"], category=category, industry=industry, top_k=3)
    parsed_cards = [_extract_card_sections(c) for c in top3]
    primary_card = parsed_cards[0] if parsed_cards else {}

    compiled_risks = [
        (r, re.compile(r["pattern"]))
        for r in pack.get("risk_rules", [])
        if r.get("pattern")
    ]
    compiled_signals = [
        (s, re.compile(s["pattern"]))
        for s in pack.get("buying_signals", [])
        if s.get("pattern")
    ]
    closing_pat_str = pack.get("closing_action_pattern", "")
    closing_re = re.compile(closing_pat_str) if closing_pat_str else None

    red_flags: list[dict[str, Any]] = []
    flagged_turn_indices: set[int] = set()
    missed_opportunities: list[dict[str, Any]] = []

    staff_speakers = ("顾问", "咨询师", "销售", "staff", "advisor")
    client_speakers = ("客户", "顾客", "client", "customer")

    # Pass 1：先完整扫描全部顾问发言的红黄灯风险（避免后续 Pass 2 查下一句顾问风险时因未扫到而漏诊）
    for idx, turn in enumerate(turns):
        speaker = str(turn.get("speaker", ""))
        ts = str(turn.get("time", f"T{idx + 1}"))
        text = str(turn.get("text", "")).strip()
        if not text or speaker not in staff_speakers:
            continue
        for rule, pat in compiled_risks:
            hits = [
                m.group(0)
                for m in pat.finditer(text)
                if not _is_negated_in_clause(text, m.start(), m.end())
            ]
            if hits:
                flagged_turn_indices.add(idx)
                red_flags.append({
                    "time": ts,
                    "speaker": speaker,
                    "quote": text,
                    "code": rule["code"],
                    "label": rule["label"],
                    "severity": rule.get("severity", "RED"),
                    "matched_terms": sorted(set(hits)),
                    "rewrite_advice": rule["advice"],
                })

    # Pass 2：扫描全部客户松动/购买信号，检查下一句顾问是否合规且有效地给出低门槛推进动作
    for idx, turn in enumerate(turns):
        speaker = str(turn.get("speaker", ""))
        ts = str(turn.get("time", f"T{idx + 1}"))
        text = str(turn.get("text", "")).strip()
        if not text or speaker not in client_speakers:
            continue
        sig_hits = [sig["label"] for sig, pat in compiled_signals if pat.search(text)]
        if not sig_hits:
            continue
        next_staff_idx = None
        next_staff_text = ""
        for j in range(idx + 1, min(len(turns), idx + 3)):
            if str(turns[j].get("speaker", "")) in staff_speakers:
                next_staff_idx = j
                next_staff_text = str(turns[j].get("text", ""))
                break
        has_closing_push = bool(closing_re and closing_re.search(next_staff_text))
        has_risk_in_reply = (next_staff_idx in flagged_turn_indices)
        if not has_closing_push or has_risk_in_reply:
            rescue_line = (
                primary_card.get("branch_b")
                or (" ".join(primary_card.get("first_bubbles", [])[:2]))
                or "先共情客户顾虑，顺势给出合规低门槛二选一推进方案。"
            )
            diag = (
                "客户已暴露购买窗口，但顾问回复踩中合规红线（即使含预约也属高危违规成交，必须改写）。"
                if has_risk_in_reply
                else "客户已暴露真实顾虑或预算窗口，但顾问未用合规低门槛二选一动作收口。"
            )
            missed_opportunities.append({
                "time": ts,
                "customer_quote": text,
                "signals": sig_hits,
                "staff_actual_reply": next_staff_text or "（未及时承接推进）",
                "diagnosis": diag,
                "rescue_spoken_script": rescue_line,
                "reference_card": primary_card.get("id", ""),
            })

    # 3) 自动生成 24h 会后微信追单短气泡，并用 citation_guard_v3 离线验真
    followup_bubbles: list[str] = []
    if primary_card.get("branch_c"):
        followup_bubbles.append(primary_card["branch_c"])
    if primary_card.get("branch_b"):
        followup_bubbles.append(primary_card["branch_b"])
    if not followup_bubbles:
        followup_bubbles = [
            "嗨，今天跟您聊得很开心，您之前关心的方案细节我都帮您整理清楚了，随时方便看一眼。",
            "这周如果您顺路过来，我可以先帮您预留一个安静的免费评估时段，看完再慢慢决定完全不急。",
        ]
    followup_text = "\n".join(followup_bubbles[:2])
    followup_guard = check_response_citations(f"【发客户】\n{followup_text}", top3)
    followup_risk_hits: list[str] = []
    for rule, pat in compiled_risks:
        if rule.get("severity", "RED") != "RED":
            continue
        r_hits = [
            m.group(0)
            for m in pat.finditer(followup_text)
            if not _is_negated_in_clause(followup_text, m.start(), m.end())
        ]
        if r_hits:
            followup_risk_hits.extend(r_hits)
    followup_risk_hits = sorted(set(followup_risk_hits))
    followup_guard["pack_red_risks"] = followup_risk_hits
    followup_guard["passed"] = bool(followup_guard["passed"]) and (not followup_risk_hits)

    # 4) 综合健康分（直观给老板/店长看）
    red_count = sum(1 for r in red_flags if r["severity"] == "RED")
    yellow_count = sum(1 for r in red_flags if r["severity"] == "YELLOW")
    health_score = max(0, 100 - red_count * 22 - yellow_count * 8 - len(missed_opportunities) * 12)

    return {
        "mode": "review",
        "pack_id": pack["pack_id"],
        "pack_name": pack["display_name"],
        "session_title": transcript_data.get("title", "面对面咨询复盘"),
        "industry": industry,
        "category": category,
        "turn_count": len(turns),
        "health_score": health_score,
        "matched_cards": [
            {
                "id": p["id"],
                "category": p["category"],
                "scenario": p["scenario"],
                "verified_at": p["verified_at"],
                "law_articles": p["law_articles"],
            }
            for p in parsed_cards
        ],
        "red_flags": red_flags,
        "missed_opportunities": missed_opportunities,
        "wechat_followup_24h": {
            "bubbles": followup_bubbles[:2],
            "guard_passed": followup_guard["passed"],
            "guard_detail": followup_guard,
        },
        "law_whitelist": sorted({a for p in parsed_cards for a in p["law_articles"]}),
    }


def render_review_html(report: dict[str, Any]) -> str:
    """Render a clean, self-contained offline HTML F2F review dashboard for store managers/bosses."""
    esc = html.escape
    score = report["health_score"]
    score_color = "#10b981" if score >= 80 else ("#f59e0b" if score >= 55 else "#ef4444")

    red_rows = []
    for rf in report["red_flags"]:
        badge_bg = "#fee2e2" if rf["severity"] == "RED" else "#fef3c7"
        badge_fg = "#b91c1c" if rf["severity"] == "RED" else "#92400e"
        red_rows.append(
            f"""<div class="card item-risk">
              <div class="row-head">
                <span class="time-pill">{esc(rf['time'])}</span>
                <span class="badge" style="background:{badge_bg};color:{badge_fg}">{esc(rf['severity'])} · {esc(rf['label'])}</span>
                <span class="terms">命中词：{esc('、'.join(rf['matched_terms']))}</span>
              </div>
              <div class="quote"><b>顾问原话：</b>「{esc(rf['quote'])}」</div>
              <div class="advice"><b>合规改写建议：</b>{esc(rf['rewrite_advice'])}</div>
            </div>"""
        )
    red_html = "\n".join(red_rows) or '<div class="empty">✅ 本场对话未检出合规红灯或越权承诺。</div>'

    miss_rows = []
    for mo in report["missed_opportunities"]:
        miss_rows.append(
            f"""<div class="card item-miss">
              <div class="row-head">
                <span class="time-pill">{esc(mo['time'])}</span>
                <span class="badge" style="background:#dbeafe;color:#1d4ed8">漏接成交信号：{esc(' / '.join(mo['signals']))}</span>
                <span class="terms">参考销冠卡：{esc(mo['reference_card'])}</span>
              </div>
              <div class="quote"><b>客户原话：</b>「{esc(mo['customer_quote'])}」</div>
              <div class="actual"><b>现场实际回复：</b>「{esc(mo['staff_actual_reply'])}」</div>
              <div class="rescue"><b>销冠救单口语（当时这么接）：</b>{esc(mo['rescue_spoken_script'])}</div>
            </div>"""
        )
    miss_html = "\n".join(miss_rows) or '<div class="empty">✅ 客户购买信号均已顺畅承接推进。</div>'

    guard_passed = bool(report["wechat_followup_24h"]["guard_passed"])
    guard_detail = report["wechat_followup_24h"].get("guard_detail") or {}
    if guard_passed:
        followup_heading = "三、会后 24h 微信追单接力（已过合规守卫，可直接复制发客户）"
        bubbles_html = "\n".join(
            f'<div class="bubble">💬 <b>气泡 {i}：</b>{esc(b)}</div>'
            for i, b in enumerate(report["wechat_followup_24h"]["bubbles"], start=1)
        )
    else:
        reasons = []
        if guard_detail.get("stale_card_ids"):
            reasons.append(f"命中超期参考卡：{', '.join(guard_detail['stale_card_ids'])}")
        if guard_detail.get("unverified_articles"):
            reasons.append(f"白名单外法条：{', '.join(guard_detail['unverified_articles'])}")
        if guard_detail.get("unauthorized_promises"):
            reasons.append(f"越权承诺：{', '.join(guard_detail['unauthorized_promises'])}")
        if guard_detail.get("pack_red_risks"):
            reasons.append(f"命中行业红线：{', '.join(guard_detail['pack_red_risks'])}")
        if guard_detail.get("outbound_law_leaks") or guard_detail.get("outbound_lecture_hits"):
            reasons.append("对外话术含法条/说教词")
        reason_str = "；".join(reasons) or "未通过确定性合规守卫校验"
        followup_heading = "三、会后 24h 微信追单接力（⛔ 守卫未通过，禁止直接发送客户）"
        bubbles_html = (
            f'<div class="card" style="border-color:#ef4444;background:#450a0a;color:#fecaca;">'
            f'<b>⛔ 已拦截自动追单：</b>{esc(reason_str)}。请先更新对应过期卡片或由人工审核改写后再发送。</div>'
        )
    cards_tags = " ".join(
        f'<span class="meta-chip">{esc(c["id"])} · {esc(c["scenario"])}（核验 {esc(c["verified_at"])}）</span>'
        for c in report["matched_cards"]
    )
    wl_text = "、".join(report["law_whitelist"]) or "（仅原则指引，不引具体条号）"

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(report['session_title'])} · 面对面谈单复盘报告</title>
<style>
  :root {{ --bg:#0f172a; --panel:#1e293b; --border:#334155; --text:#f8fafc; --muted:#94a3b8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif; line-height:1.6; }}
  .wrap {{ max-width:960px; margin:0 auto; }}
  .hero {{ background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:20px 24px; display:flex; justify-content:space-between; align-items:center; gap:20px; flex-wrap:wrap; }}
  .hero h1 {{ margin:0 0 6px; font-size:20px; }}
  .sub {{ color:var(--muted); font-size:13px; }}
  .score-box {{ text-align:center; padding:10px 18px; border-radius:12px; background:rgba(15,23,42,0.65); border:1px solid var(--border); min-width:120px; }}
  .score-num {{ font-size:32px; font-weight:700; color:{score_color}; line-height:1.1; }}
  .score-lbl {{ font-size:12px; color:var(--muted); margin-top:4px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin:16px 0 22px; }}
  .kpi {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:14px 16px; }}
  .kpi .v {{ font-size:22px; font-weight:700; }}
  .kpi .k {{ font-size:12px; color:var(--muted); }}
  h2 {{ font-size:16px; margin:24px 0 10px; border-left:4px solid #38bdf8; padding-left:10px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:14px 16px; margin-bottom:12px; }}
  .row-head {{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:8px; }}
  .time-pill {{ background:#334155; color:#e2e8f0; padding:2px 8px; border-radius:6px; font-family:monospace; font-size:12px; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-size:12px; font-weight:600; }}
  .terms {{ color:var(--muted); font-size:12px; }}
  .quote {{ background:rgba(15,23,42,0.55); padding:8px 12px; border-radius:8px; margin:6px 0; font-size:14px; }}
  .actual {{ color:#cbd5e1; font-size:13px; margin:6px 0; }}
  .advice {{ color:#fde68a; font-size:13.5px; margin-top:6px; }}
  .rescue {{ color:#6ee7b7; font-size:14px; margin-top:6px; }}
  .bubble {{ background:#064e3b; border:1px solid #10b981; border-radius:10px; padding:10px 14px; margin-bottom:8px; font-size:14px; }}
  .meta-chip {{ display:inline-block; background:#334155; padding:3px 9px; border-radius:6px; font-size:12px; margin:4px 4px 0 0; }}
  .empty {{ background:var(--panel); border:1px dashed var(--border); border-radius:12px; padding:14px; color:#6ee7b7; }}
  .foot {{ margin-top:24px; font-size:12px; color:var(--muted); border-top:1px solid var(--border); padding-top:12px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div>
      <h1>{esc(report['session_title'])}</h1>
      <div class="sub">行业包：{esc(report['pack_name'])}（<code>{esc(report['pack_id'])}</code>） ｜ 品类：{esc(report['category'])} ｜ 共 {report['turn_count']} 轮对话</div>
      <div style="margin-top:8px;">{cards_tags}</div>
    </div>
    <div class="score-box">
      <div class="score-num">{score}</div>
      <div class="score-lbl">本场健康综合分</div>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="v" style="color:#f87171">{len(report['red_flags'])}</div><div class="k">合规红黄灯预警（防罚款/投诉）</div></div>
    <div class="kpi"><div class="v" style="color:#60a5fa">{len(report['missed_opportunities'])}</div><div class="k">漏接客户购买信号（可救回商机）</div></div>
    <div class="kpi"><div class="v" style="color:{'#34d399' if guard_passed else '#f87171'}">{'已通过' if guard_passed else '已拦截待复核'}</div><div class="k">会后 24h 微信追单守卫检验</div></div>
  </div>

  <h2>一、风控红灯雷达（现场哪句话容易被投诉或罚款）</h2>
  {red_html}

  <h2>二、丢单复盘教练（客户哪里已松动、当时怎么接能成单）</h2>
  {miss_html}

  <h2>{esc(followup_heading)}</h2>
  <div class="card">
    {bubbles_html}
  </div>

  <div class="foot">
    本报告由零依赖本地复盘引擎离线生成（0 数据外发）｜允许引用法条白名单：{esc(wl_text)} ｜ 所有医疗/法务判断须结合机构当期公示与执业医师评估。
  </div>
</div>
</body>
</html>
"""


def self_test(write_demo: bool = False) -> int:
    t0 = time.monotonic()
    packs = list_packs()
    assert "med_health" in packs and "_template" in packs, f"行业包缺失：{packs}"

    pack = load_pack("med_health")
    assert len(pack["cards"]) in (8, 50), f"med_health 应加载 8(L1) 或 50(L2) 卡，实际 {len(pack['cards'])}"

    tmpl = load_pack("_template")
    assert tmpl["pack_id"] == "_template" and len(tmpl["risk_rules"]) >= 3

    prep = build_prep_card(pack, "36岁二胎,光电抗衰,比价怕疼", category="光电抗衰", industry="轻医美")
    assert len(prep["matched_cards"]) == 3 and prep["opener_one_liner"] and prep["law_whitelist"]

    sos_red = build_sos_tip(pack, "我在吃异维A酸明天能做光子吗？")
    assert sos_red["light"] == "RED" and "停手" in sos_red["one_second_tip"]

    sos_green = build_sos_tip(pack, "隔壁射频才卖3980你们凭啥八千多？")
    assert sos_green["light"] == "GREEN" and "不踩同行" in sos_green["one_second_tip"]

    # Codex Critic 回归断言 1–5：
    # (1) “零风险”与“隔壁说零风险？”绝不亮绿灯
    sos_zero = build_sos_tip(pack, "做这个是不是零风险？")
    assert sos_zero["light"] == "RED", f"零风险必须亮红灯，实际 {sos_zero}"
    sos_peer_zero = build_sos_tip(pack, "隔壁说零风险？")
    assert sos_peer_zero["light"] == "RED", f"隔壁说零风险必须亮红灯，不能被隔壁绿灯盖过：{sos_peer_zero}"
    # (2) “不错，绝对安全”不能因“不错”里的“不”被漏报 + (3) 含预约且踩红线必同时诊出漏接商机
    edge_rev = review_transcript(pack, {
        "title": "边界回归",
        "industry": "轻医美",
        "category": "光电抗衰",
        "turns": [
            {"time": "00:10", "speaker": "客户", "text": "我想先体验一次，周末有空。"},
            {"time": "00:25", "speaker": "顾问", "text": "不错，绝对安全，明早十点我给你约面诊。"},
        ],
    })
    assert edge_rev["red_flags"], "不错，绝对安全 必须命中红灯"
    assert edge_rev["missed_opportunities"], "含预约但踩红线的回复必须同时诊出高危漏接商机"
    # (4) 过期卡守卫失败时，HTML 绝不能写“可直接复制发客户”
    stale_pack = load_pack("med_health", today=__import__("datetime").date(2027, 6, 1))
    stale_rev = review_transcript(stale_pack, json.loads(DEFAULT_SAMPLE_TRANSCRIPT.read_text(encoding="utf-8")))
    assert stale_rev["wechat_followup_24h"]["guard_passed"] is False
    stale_html = render_review_html(stale_rev)
    assert "可直接复制发客户" not in stale_html and "禁止直接发送客户" in stale_html
    # (5) 空卡模板包不回退医美“面诊”术语 + 路径穿越必须拒绝
    tmpl_prep = build_prep_card(tmpl, "考研英语班,保过")
    assert "面诊" not in tmpl_prep["opener_one_liner"]
    try:
        load_pack("../../etc")
        raise AssertionError("路径穿越未拦截")
    except ValueError:
        pass

    # (6) 反问句里的保证（不是零风险吗？）必须判红灯，绝不能当成否定放行
    rhet_rev = review_transcript(pack, {
        "title": "反问保证回归",
        "industry": "轻医美",
        "category": "光电抗衰",
        "turns": [
            {"time": "00:05", "speaker": "顾问", "text": "这个项目不是零风险吗？放心做。"},
        ],
    })
    assert rhet_rev["red_flags"], "反问句「不是零风险吗？」必须命中红灯"

    # (7) 会后 24h 追单若含行业红线（如“定金交了概不退还”）必须拦截，家装包应正确提取卡片分支
    hr_pack = load_pack("home_reno")
    hr_sample = json.loads((PROJECT_DIR / "packs" / "home_reno" / "sample_f2f_transcript.json").read_text(encoding="utf-8"))
    hr_rev = review_transcript(hr_pack, hr_sample)
    assert hr_rev["wechat_followup_24h"]["guard_passed"] is True
    assert "整装报价明细单" in "\n".join(hr_rev["wechat_followup_24h"]["bubbles"]) or "工地" in "\n".join(hr_rev["wechat_followup_24h"]["bubbles"])
    poisoned_pack = dict(hr_pack)
    poisoned_pack["cards"] = [
        dict(hr_pack["cards"][0], safe_body=hr_pack["cards"][0]["safe_body"].replace("把水电和拆改项核清楚都能少踩坑", "定金交了概不退还"))
    ]
    p_rev = review_transcript(poisoned_pack, hr_sample)
    assert p_rev["wechat_followup_24h"]["guard_passed"] is False, "会后追单含行业红线必须拦截"

    sample_data = json.loads(DEFAULT_SAMPLE_TRANSCRIPT.read_text(encoding="utf-8"))
    rev = review_transcript(pack, sample_data)
    assert len(rev["red_flags"]) >= 3, f"应抓出 >=3 条红灯，实际 {len(rev['red_flags'])}"
    assert len(rev["missed_opportunities"]) >= 2, f"应抓出 >=2 处漏接购买信号，实际 {len(rev['missed_opportunities'])}"
    assert rev["wechat_followup_24h"]["guard_passed"] is True, "会后微信追单必须过守卫校验"

    rendered = render_review_html(rev)
    assert "本场健康综合分" in rendered
    out_note = "（只读内存校验，未覆写文件）"
    if write_demo:
        out_html = PROJECT_DIR / "eval" / "out" / "f2f_demo_report.html"
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(rendered, encoding="utf-8")
        out_note = f"HTML -> {out_html}"
    elapsed_ms = int((time.monotonic() - t0) * 1000)

    print(f"[PASS] f2f_review 自检全通过（耗时 {elapsed_ms}ms）")
    print(f"  - 可插拔行业包：{packs}（med_health 加载 {len(pack['cards'])} 卡）")
    print(f"  - 会前备战卡匹配：{[c['id'] for c in prep['matched_cards']]} | 法条白名单：{prep['law_whitelist']}")
    print(f"  - 会中1秒急救：{sos_red['one_second_tip']}")
    print(
        f"  - 会后录音复盘：健康分 {rev['health_score']} | 红黄灯 {len(rev['red_flags'])} 条 | "
        f"漏接商机 {len(rev['missed_opportunities'])} 处 | 24h微信追单守卫 PASS | {out_note}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="多行业可插拔「面对面谈单复盘 + 口袋备战」离线引擎")
    parser.add_argument("--self-test", action="store_true", help="运行全套离线自检（默认纯只读不覆写演示页）")
    parser.add_argument("--write-demo", action="store_true", help="配合 --self-test 重新生成示例复盘 HTML")
    sub = parser.add_subparsers(dest="cmd")

    p_prep = sub.add_parser("prep", help="会前 3 分钟口袋备战卡")
    p_prep.add_argument("--pack", default="med_health")
    p_prep.add_argument("--tags", required=True)
    p_prep.add_argument("--category", default="")
    p_prep.add_argument("--industry", default="")

    p_sos = sub.add_parser("sos", help="会中 1 秒红黄绿灯极简提词")
    p_sos.add_argument("--pack", default="med_health")
    p_sos.add_argument("--utterance", required=True)

    p_rev = sub.add_parser("review", help="会后录音转写复盘")
    p_rev.add_argument("--pack", default="med_health")
    p_rev.add_argument("--transcript", type=Path, default=DEFAULT_SAMPLE_TRANSCRIPT)
    p_rev.add_argument("--out-html", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.self_test:
        return self_test(write_demo=args.write_demo)
    if not args.cmd:
        parser.print_help()
        return 2

    pack = load_pack(args.pack)
    if args.cmd == "prep":
        res = build_prep_card(pack, args.tags, category=args.category, industry=args.industry)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "sos":
        res = build_sos_tip(pack, args.utterance)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "review":
        data = json.loads(args.transcript.read_text(encoding="utf-8"))
        res = review_transcript(pack, data)
        if args.out_html is not None:
            args.out_html.parent.mkdir(parents=True, exist_ok=True)
            args.out_html.write_text(render_review_html(res), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
