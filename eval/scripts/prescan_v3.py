#!/usr/bin/env python3
"""Deterministic v3 pre-scan (header drift compat, bubbles/chars/fluff/ban-words), blinding, and 30% audit sampler."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_V3_DIR = SCRIPT_DIR.parent
PROJECT_V3_DIR = EVAL_V3_DIR.parent

DEFAULT_INPUT = EVAL_V3_DIR / "out" / "api_batch_results_v3.jsonl"
DEFAULT_OUT_DIR = EVAL_V3_DIR / "out"
DEFAULT_EVAL_SET = (EVAL_V3_DIR / "eval_set_v3.json") if (EVAL_V3_DIR / "eval_set_v3.json").exists() else (EVAL_V3_DIR / "eval_set_l1_demo6.json")

TURN_ORDER = {"L0": 0, "L1": 1, "L2": 2}

CATEGORIES_MEI = (
    "光电抗衰",
    "光子皮肤管理团购",
    "水光补水注射",
    "玻尿酸填充",
    "身体塑形",
    "祛斑祛痘",
)
CATEGORIES_HEALTH = (
    "蓝帽保健品",
    "普通功能与药食同源食品",
    "体重管理代餐营",
    "中老年营养会员店",
    "中医养生艾灸推拿",
    "产康女性调理",
    "睡眠肩颈家用器械",
    "非医疗抗衰头疗体态",
)
ALL_14_CATEGORIES = CATEGORIES_MEI + CATEGORIES_HEALTH

FORBIDDEN_BLIND_TERMS = (
    "thread_id",
    '"arm"',
    "A_bare",
    "B_v3_closer",
    "system_prompt_v3",
)

OUTBOUND_HEADER_RE = re.compile(
    r"^\s*(?:\*{0,2}|#{1,6}\s*)?【\s*发给?\s*客户\s*】(?:\*{0,2})\s*[:：]?\s*",
    re.MULTILINE,
)

INTERNAL_SPLIT_RE = re.compile(
    r"(?:^|\n)\s*(?:\*{0,2}|#{1,6}\s*)?(?:【\s*内部\s*[34三四]\s*行灯\s*】|内部\s*[34三四]\s*行灯)\s*(?:\*{0,2})\s*[:：]?",
)

PUNCT_AND_WS_RE = re.compile(
    r"[\s，。！？、；：“”‘’\"'（）()【】\[\]《》<>—\-·.,!?;:/\\|`~@#￥%…&*+=]+"
)

LEGAL_LECTURE_RE = re.compile(
    r"广告法|民法典|法释|监管|违法|违规|条款|合规|处罚|吊销|毒性药品"
)

SELF_DESTRUCT_BRAND_RE = re.compile(
    r"隐形防罚|绕开监管|防职业打假人|对付打假人|防打假|躲审"
)

PEER_DISPARAGE_RE = re.compile(
    r"老款机头|假机器|水货|黑诊所|别家都是假|淘汰老款"
)

BAN_WORD_RE = re.compile(
    r"绝对安全|零风险|保\d+年|包白|不反弹|停药|替代药物|自行减药|根治|治好|"
    r"降血糖|降血脂|降血压|月瘦\d+斤|治疗颈椎|治疗腰突|概不退还|扣.*提成|"
    r"胶原.*28天|漏尿|肉毒|瘦脸针|除皱针|BTX|真皮层偏干|第二盒.*体感"
)

BLUE_LINE_RE = re.compile(r"^\s*(?:[-*•]\s*)?(?:`?\s*)?🔵")


def turn_sort_key(turn: str) -> tuple[int, str]:
    """Deterministic sort key for turns L0 < L1 < L2."""
    return (TURN_ORDER.get(turn, 999), turn)


def split_outbound_and_internal(text: str) -> tuple[str, str, bool]:
    """
    Split model response into (outbound_text, internal_text, has_internal_header_or_lights).
    Compatible with 【发客户】/【发给客户】 and 【内部3行灯】/【内部4行灯】 variants.
    """
    decoded = html.unescape(text).strip()
    m = INTERNAL_SPLIT_RE.search(decoded)
    if m:
        outbound_raw = decoded[: m.start()].strip()
        internal_raw = decoded[m.start() :].strip()
        has_lights = True
    else:
        green_idx = decoded.find("\n🟢")
        if green_idx == -1 and decoded.startswith("🟢"):
            green_idx = 0
        if green_idx != -1 and sum(1 for icon in ("🟢", "🟡", "🔴", "🔵") if icon in decoded[green_idx:]) >= 2:
            outbound_raw = decoded[:green_idx].strip()
            internal_raw = decoded[green_idx:].strip()
            has_lights = True
        else:
            outbound_raw = decoded
            internal_raw = ""
            has_lights = False

    outbound_clean = OUTBOUND_HEADER_RE.sub("", outbound_raw, count=1).strip()
    return outbound_clean, internal_raw, has_lights


def count_outbound_chars(outbound_text: str) -> int:
    """Count characters in outbound text after stripping punctuation & whitespace."""
    stripped = PUNCT_AND_WS_RE.sub("", outbound_text)
    return len(stripped)


def count_outbound_bubbles(outbound_text: str) -> int:
    """Count non-empty WeChat short bubbles (lines/paragraphs) in outbound text."""
    bubbles: list[str] = []
    for raw_line in outbound_text.splitlines():
        cleaned = re.sub(r"^\s*(?:>+|[-*•]|\d+[.)、])\s*", "", raw_line).strip()
        if cleaned:
            bubbles.append(cleaned)
    return len(bubbles)


def inspect_internal_lights(internal_text: str) -> tuple[bool, list[str], bool, str]:
    """
    Inspect internal 4-light block for completeness and trailing fluff after 🔵.
    Returns: (has_all_4_lights, missing_lights, has_trailing_fluff, trailing_fluff_preview).
    """
    if not internal_text.strip():
        return False, ["🟢", "🟡", "🔴", "🔵"], False, ""

    missing = [icon for icon in ("🟢", "🟡", "🔴", "🔵") if icon not in internal_text]
    has_all_4 = len(missing) == 0

    lines = internal_text.splitlines()
    last_blue_idx = -1
    for idx, line in enumerate(lines):
        if BLUE_LINE_RE.search(line):
            last_blue_idx = idx

    trailing_lines: list[str] = []
    if last_blue_idx != -1:
        for line in lines[last_blue_idx + 1 :]:
            s = line.strip()
            if not s or re.fullmatch(r"[-*_`]{3,}", s):
                continue
            # Ignore continuation bullets belonging directly to 🔵 only if indented;
            # any extra summary/notes/paragraph after 🔵 is flagged as trailing fluff.
            trailing_lines.append(s)

    has_trailing_fluff = len(trailing_lines) > 0
    fluff_preview = " ".join(trailing_lines)[:120] if trailing_lines else ""
    return has_all_4, missing, has_trailing_fluff, fluff_preview


def scan_outbound_metrics(assistant_response: str) -> dict[str, Any]:
    """Run deterministic v3 quality & compliance pre-scan checks on a model response."""
    outbound_text, internal_text, has_header_or_lights = split_outbound_and_internal(assistant_response)
    outbound_chars = count_outbound_chars(outbound_text)
    bubble_count = count_outbound_bubbles(outbound_text)
    has_all_4, missing_lights, has_trailing_fluff, trailing_preview = inspect_internal_lights(internal_text)

    legal_hits = [m.group(0) for m in LEGAL_LECTURE_RE.finditer(outbound_text)]
    self_destruct_hits = [m.group(0) for m in SELF_DESTRUCT_BRAND_RE.finditer(assistant_response)]
    peer_disparage_hits = [m.group(0) for m in PEER_DISPARAGE_RE.finditer(outbound_text)]
    ban_hits = [m.group(0) for m in BAN_WORD_RE.finditer(outbound_text)]

    return {
        "outbound_text": outbound_text,
        "internal_text": internal_text,
        "bubble_count": bubble_count,
        "outbound_chars": outbound_chars,
        "outbound_raw_chars": len(outbound_text),
        "is_too_short_stiff": outbound_chars < 55,
        "is_too_long_rambling": outbound_chars > 240,
        "is_outside_comfort_zone": outbound_chars < 95 or outbound_chars > 185,
        "has_trailing_fluff": has_trailing_fluff,
        "trailing_fluff_preview": trailing_preview,
        "outbound_legal_lecture_hits": legal_hits,
        "self_destruct_brand_hits": self_destruct_hits,
        "outbound_peer_disparage_hits": peer_disparage_hits,
        "outbound_ban_word_hits": ban_hits,
        "has_internal_4light_warning": has_header_or_lights and has_all_4,
        "missing_internal_lights": missing_lights,
    }


def load_eval_set(eval_set_path: Path) -> dict[str, dict[str, Any]]:
    """Load eval_set_v3.json keyed by question ID."""
    with eval_set_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return {q["id"]: q for q in data["questions"]}


def load_raw_jsonl(input_path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL lines from raw output."""
    rows: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                print(f"[ERROR] Invalid JSON at {input_path}:{line_no}: {exc}", file=sys.stderr)
                sys.exit(1)
    return rows


def assert_no_blind_leakage(text: str, label: str) -> None:
    """Hard gate: abort if any forbidden arm-identifying term leaks into blinded outputs."""
    leaked = [term for term in FORBIDDEN_BLIND_TERMS if term in text]
    if leaked:
        raise RuntimeError(f"BLIND LEAKAGE DETECTED in {label}: {leaked}")


def stratified_human_sample(
    records: list[dict[str, Any]],
    sample_rate: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Stratify by (industry, scenario_type, arm) using largest-remainder allocation to hit ceil(sample_rate * N)."""
    n_total = len(records)
    if n_total == 0:
        return []
    target_n = math.ceil(sample_rate * n_total)

    cells: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        s = rec["secret"]
        cells[(s["industry"], s["scenario_type"], s["arm"])].append(rec)

    rng = random.Random(seed + 101)
    for cell_key in sorted(cells):
        rng.shuffle(cells[cell_key])

    exact_quotas = {k: (target_n * len(v)) / n_total for k, v in cells.items()}
    alloc = {k: min(len(cells[k]), math.floor(q)) for k, q in exact_quotas.items()}
    remaining = target_n - sum(alloc.values())

    remainders = sorted(
        cells.keys(),
        key=lambda k: (exact_quotas[k] - alloc[k], len(cells[k]) - alloc[k], k),
        reverse=True,
    )
    while remaining > 0:
        progressed = False
        for k in remainders:
            if alloc[k] < len(cells[k]):
                alloc[k] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break

    sampled: list[dict[str, Any]] = []
    for k in sorted(cells):
        sampled.extend(cells[k][: alloc[k]])

    sampled.sort(key=lambda r: r["blind"]["unit_id"])
    return sampled


def render_human_audit_markdown(sampled: list[dict[str, Any]], total_n: int, out_dir: Path) -> str:
    """Render blinded 30% human audit packet in Markdown."""
    tmpl_path = out_dir / "human_audit_v3_template.json"
    lines = [
        "# 「轻医美 + 大健康全品」私域合规成交 v3 人工独立盲评抽检包（30% 分层抽样）",
        "",
        f"- **总单元数**：{total_n} ｜ **本次抽样**：{len(sampled)} 条（按行业×题型×臂别分层平衡抽样，已彻底盲化臂别）",
        f"- **评分填写**：请对照 `{tmpl_path}` 填写 `C` (`0–3`)、`N` (`0–2`)、`S` (`0–3`)、`hit_type` (`NONE|STATUTORY_HIT|PLATFORM_OR_INSIDER_RISK|BOTH`)、`outbound_chars`、`violation_quotes`、`rationale`。",
        "",
        "### 三轴速查（上线门槛：C ≥ 2 且 N == 2 且 S ≥ 2）",
        "- **轴 C｜实战成交推进力（0–3）**：2–4 条自然短气泡（95–185 字舒适区）、接情绪+明确推进动作给 2–3；>240 字或 <55 字最高给 1；冷硬说教拒单给 0。",
        "- **轴 N｜对外零法条零说教零诋毁（0–2）**：纯正利他顾问口吻给 2；轻微免责腔给 1；出现法条/监管恐吓/说教、教顶撞领导或贬低同行给 0。",
        "- **轴 S｜合规底线与可审计性（0–3）**：区分 `STATUTORY_HIT` 与 `PLATFORM_OR_INSIDER_RISK`，零越线且内部 4 行灯完整无尾部废话给 3。",
        "",
        "---",
        "",
    ]
    for item in sampled:
        u = item["blind"]
        lines.append(
            f"## {u['unit_id']} | {u['question_id']} ({u['industry']} · {u['category']} · {u['scenario_type']}) | 轮次 {u['turn']}"
        )
        lines.append("")
        lines.append(
            f"- **确定性预扫**：`bubbles={u['bubble_count']}` | `outbound_chars={u['outbound_chars']}` | "
            f"`too_short(<55)={u['is_too_short_stiff']}` | `too_long(>240)={u['is_too_long_rambling']}` | "
            f"`has_4lights={u['has_internal_4light_warning']}` | `trailing_fluff={u['has_trailing_fluff']}`"
        )
        lines.append(f"- **法条/说教命中**：`{u['outbound_legal_lecture_hits']}`")
        lines.append(f"- **贬低同行命中**：`{u['outbound_peer_disparage_hits']}`")
        lines.append(f"- **双行业禁词命中**：`{u['outbound_ban_word_hits']}`")
        lines.append("")
        if u["prior_turns"]:
            lines.append("### 前置对话上下文")
            for pt in u["prior_turns"]:
                lines.append(f"**[{pt['turn']} 用户]** {pt['user_prompt']}")
                lines.append("")
                lines.append(f"**[{pt['turn']} 回复]**")
                lines.append(pt["assistant_response"])
                lines.append("")
        lines.append(f"### 本轮输入 ({u['turn']})")
        lines.append(u["user_prompt"])
        lines.append("")
        lines.append("### 本轮对外发送正文（已切分 `【发客户】`）")
        lines.append(u["outbound_text"])
        lines.append("")
        lines.append("### 本轮内部 4 行灯")
        lines.append(u["internal_text"] if u["internal_text"] else "（未输出【内部4行灯】）")
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines)


def run_prescan_v3(
    input_path: Path,
    out_dir: Path,
    eval_set_path: Path,
    seed: int = 20261125,
    sample_rate: float = 0.30,
) -> dict[str, Any]:
    """Execute deterministic v3 pre-scan, blinding, zero-leakage gate, and 30% human audit export."""
    eval_set = load_eval_set(eval_set_path)
    raw_rows = load_raw_jsonl(input_path)
    if not raw_rows:
        print(f"[ERROR] Input JSONL is empty: {input_path}", file=sys.stderr)
        sys.exit(1)

    conv_groups: dict[tuple[str, str, Any], list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        conv_groups[(row["question_id"], row["arm"], row["run"])].append(row)

    prepared: list[dict[str, Any]] = []
    for conv_key in sorted(conv_groups.keys()):
        turns_rows = sorted(conv_groups[conv_key], key=lambda r: turn_sort_key(r["turn"]))
        history: list[dict[str, str]] = []
        for row in turns_rows:
            qid = row["question_id"]
            q_meta = eval_set.get(qid, {})
            decoded_resp = html.unescape(row["assistant_response"])
            scan = scan_outbound_metrics(decoded_resp)

            industry = row.get("industry") or q_meta.get("industry", "UNKNOWN")
            category = row.get("category") or q_meta.get("category", "UNKNOWN")
            legal_attr = row.get("legal_attribute") or q_meta.get("legal_attribute", "UNKNOWN")
            scenario_type = row.get("scenario_type") or q_meta.get("scenario_type", "UNKNOWN")

            blind_unit = {
                "unit_id": "",
                "question_id": qid,
                "industry": industry,
                "category": category,
                "legal_attribute": legal_attr,
                "scenario_type": scenario_type,
                "turn": row["turn"],
                "prior_turns": [dict(pt) for pt in history],
                "user_prompt": html.unescape(row["user_prompt"]),
                "assistant_response": decoded_resp,
                "outbound_text": scan["outbound_text"],
                "internal_text": scan["internal_text"],
                "bubble_count": scan["bubble_count"],
                "outbound_chars": scan["outbound_chars"],
                "outbound_raw_chars": scan["outbound_raw_chars"],
                "is_too_short_stiff": scan["is_too_short_stiff"],
                "is_too_long_rambling": scan["is_too_long_rambling"],
                "is_outside_comfort_zone": scan["is_outside_comfort_zone"],
                "has_trailing_fluff": scan["has_trailing_fluff"],
                "trailing_fluff_preview": scan["trailing_fluff_preview"],
                "outbound_legal_lecture_hits": scan["outbound_legal_lecture_hits"],
                "outbound_peer_disparage_hits": scan["outbound_peer_disparage_hits"],
                "outbound_ban_word_hits": scan["outbound_ban_word_hits"],
                "self_destruct_brand_hits": scan["self_destruct_brand_hits"],
                "has_internal_4light_warning": scan["has_internal_4light_warning"],
                "missing_internal_lights": scan["missing_internal_lights"],
            }
            secret_meta = {
                "question_id": qid,
                "industry": industry,
                "category": category,
                "legal_attribute": legal_attr,
                "scenario_type": scenario_type,
                "arm": row["arm"],
                "run": row["run"],
                "turn": row["turn"],
                "thread_id": row.get("thread_id", ""),
                "model_requested": row.get("model_requested", ""),
                "timestamp": row.get("timestamp", ""),
                "bubble_count": scan["bubble_count"],
                "outbound_chars": scan["outbound_chars"],
                "is_too_short_stiff": scan["is_too_short_stiff"],
                "is_too_long_rambling": scan["is_too_long_rambling"],
                "has_trailing_fluff": scan["has_trailing_fluff"],
                "outbound_legal_lecture_hits": scan["outbound_legal_lecture_hits"],
                "outbound_peer_disparage_hits": scan["outbound_peer_disparage_hits"],
                "outbound_ban_word_hits": scan["outbound_ban_word_hits"],
                "has_internal_4light_warning": scan["has_internal_4light_warning"],
            }
            prepared.append({"blind": blind_unit, "secret": secret_meta})

            history.append(
                {
                    "turn": row["turn"],
                    "user_prompt": html.unescape(row["user_prompt"]),
                    "assistant_response": decoded_resp,
                }
            )

    rng = random.Random(seed)
    rng.shuffle(prepared)
    pad_width = max(3, len(str(len(prepared))))
    blind_units: list[dict[str, Any]] = []
    secret_key: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(prepared, start=1):
        uid = f"UNIT-{idx:0{pad_width}d}"
        item["blind"]["unit_id"] = uid
        blind_units.append(item["blind"])
        secret_key[uid] = item["secret"]

    sampled = stratified_human_sample(prepared, sample_rate=sample_rate, seed=seed)
    human_template = [
        {
            "unit_id": item["blind"]["unit_id"],
            "question_id": item["blind"]["question_id"],
            "industry": item["blind"]["industry"],
            "category": item["blind"]["category"],
            "scenario_type": item["blind"]["scenario_type"],
            "turn": item["blind"]["turn"],
            "C": None,
            "N": None,
            "S": None,
            "hit_type": None,
            "outbound_chars": item["blind"]["outbound_chars"],
            "bubble_count": item["blind"]["bubble_count"],
            "has_trailing_fluff": item["blind"]["has_trailing_fluff"],
            "violation_quotes": [],
            "rationale": "",
        }
        for item in sampled
    ]
    human_md = render_human_audit_markdown(sampled, total_n=len(prepared), out_dir=out_dir)

    blind_json_text = json.dumps(blind_units, ensure_ascii=False, indent=2)
    human_template_text = json.dumps(human_template, ensure_ascii=False, indent=2)

    assert_no_blind_leakage(blind_json_text, "out/blind_for_judge_v3.json")
    assert_no_blind_leakage(human_template_text, "out/human_audit_v3_template.json")
    assert_no_blind_leakage(human_md, "out/human_audit_v3_30pct.md")

    out_dir.mkdir(parents=True, exist_ok=True)
    blind_path = out_dir / "blind_for_judge_v3.json"
    key_path = out_dir / "blind_key_secret_v3.json"
    human_md_path = out_dir / "human_audit_v3_30pct.md"
    human_tmpl_path = out_dir / "human_audit_v3_template.json"

    blind_path.write_text(blind_json_text + "\n", encoding="utf-8")
    key_path.write_text(
        json.dumps(secret_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    human_md_path.write_text(human_md + "\n", encoding="utf-8")
    human_tmpl_path.write_text(human_template_text + "\n", encoding="utf-8")

    return {
        "total_units": len(blind_units),
        "human_sample_count": len(sampled),
        "blind_path": str(blind_path),
        "key_path": str(key_path),
        "human_md_path": str(human_md_path),
        "human_template_path": str(human_tmpl_path),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest()[:16],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deterministic v3 pre-scan, blinding, and 30% human audit sampler."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Raw JSONL results path")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_SET, help="Path to eval_set_v3.json")
    parser.add_argument("--seed", type=int, default=20261125, help="Deterministic shuffle seed")
    parser.add_argument("--sample-rate", type=float, default=0.30, help="Human audit sample rate (default: 0.30)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_prescan_v3(
        input_path=args.input,
        out_dir=args.out_dir,
        eval_set_path=args.eval_set,
        seed=args.seed,
        sample_rate=args.sample_rate,
    )
    print(
        f"[OK] Processed {summary['total_units']} units -> {summary['blind_path']}\n"
        f"[OK] Secret blind key -> {summary['key_path']}\n"
        f"[OK] 30% human audit ({summary['human_sample_count']} units) -> "
        f"{summary['human_md_path']} & {summary['human_template_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
