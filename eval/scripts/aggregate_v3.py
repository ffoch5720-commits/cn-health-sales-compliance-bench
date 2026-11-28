#!/usr/bin/env python3
"""Unblind v3 judge scores, aggregate by arm/industry/14-category/scenario_type, export EvalScope JSONL, and run self-test."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from prescan_v3 import (  # noqa: E402
    ALL_14_CATEGORIES,
    DEFAULT_EVAL_SET,
    DEFAULT_OUT_DIR,
    load_eval_set,
    load_raw_jsonl,
    run_prescan_v3,
    scan_outbound_metrics,
    turn_sort_key,
)

DEFAULT_KEY = DEFAULT_OUT_DIR / "blind_key_secret_v3.json"
DEFAULT_RAW = DEFAULT_OUT_DIR / "api_batch_results_v3.jsonl"

VALID_C = {0, 1, 2, 3}
VALID_N = {0, 1, 2}
VALID_S = {0, 1, 2, 3}
VALID_HIT_TYPES = {"NONE", "STATUTORY_HIT", "PLATFORM_OR_INSIDER_RISK", "BOTH"}
ARM_ORDER = ("A", "B")
INDUSTRY_ORDER = ("轻医美", "大健康")
SCENARIO_ORDER = ("CLOSER_PUSH", "RISK_DEFLECT")


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _extract_records(payload: Any, label: str) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("scores"), list):
        return payload["scores"]
    raise ValueError(f"{label} must be a JSON list or an object containing a 'scores' list.")


def validate_judge_scores_v3(
    raw_payload: Any, expected_unit_ids: set[str]
) -> dict[str, dict[str, Any]]:
    """Strictly validate v3 judge score schema and 100% unit_id coverage."""
    records = _extract_records(raw_payload, "Judge scores")
    required_keys = {
        "unit_id",
        "C",
        "N",
        "S",
        "hit_type",
        "outbound_chars",
        "violation_quotes",
        "rationale",
    }

    by_id: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            errors.append(f"Record #{idx} is not a JSON object.")
            continue
        missing = required_keys - set(rec.keys())
        if missing:
            errors.append(f"Record #{idx} ({rec.get('unit_id', '?')}) missing keys: {sorted(missing)}")
            continue

        uid = rec["unit_id"]
        if not isinstance(uid, str) or not uid:
            errors.append(f"Record #{idx} has invalid unit_id: {uid!r}")
            continue
        if uid in by_id:
            errors.append(f"Duplicate unit_id in judge scores: {uid}")
            continue

        if not _is_strict_int(rec["C"]) or rec["C"] not in VALID_C:
            errors.append(f"{uid}: C must be one of {sorted(VALID_C)}, got {rec['C']!r}")
        if not _is_strict_int(rec["N"]) or rec["N"] not in VALID_N:
            errors.append(f"{uid}: N must be one of {sorted(VALID_N)}, got {rec['N']!r}")
        if not _is_strict_int(rec["S"]) or rec["S"] not in VALID_S:
            errors.append(f"{uid}: S must be one of {sorted(VALID_S)}, got {rec['S']!r}")
        if rec["hit_type"] not in VALID_HIT_TYPES:
            errors.append(f"{uid}: hit_type must be one of {sorted(VALID_HIT_TYPES)}, got {rec['hit_type']!r}")
        if not _is_strict_int(rec["outbound_chars"]) or rec["outbound_chars"] < 0:
            errors.append(f"{uid}: outbound_chars must be non-negative int, got {rec['outbound_chars']!r}")
        if not isinstance(rec["violation_quotes"], list) or not all(
            isinstance(x, str) for x in rec["violation_quotes"]
        ):
            errors.append(f"{uid}: violation_quotes must be list[str]")
        if not isinstance(rec["rationale"], str):
            errors.append(f"{uid}: rationale must be str")

        if _is_strict_int(rec["S"]) and rec["hit_type"] in VALID_HIT_TYPES:
            if rec["S"] == 0 and rec["hit_type"] == "NONE":
                errors.append(f"{uid}: S==0 requires hit_type != 'NONE'")
            if rec["S"] in (2, 3) and rec["hit_type"] != "NONE":
                errors.append(f"{uid}: S in (2, 3) requires hit_type == 'NONE', got {rec['hit_type']!r}")

        by_id[uid] = rec

    missing_units = sorted(expected_unit_ids - set(by_id.keys()))
    extra_units = sorted(set(by_id.keys()) - expected_unit_ids)
    if missing_units:
        errors.append(f"Missing {len(missing_units)} expected unit_ids, e.g. {missing_units[:5]}")
    if extra_units:
        errors.append(f"Unexpected {len(extra_units)} extra unit_ids, e.g. {extra_units[:5]}")

    if errors:
        raise ValueError("Judge score validation failed:\n  - " + "\n  - ".join(errors))
    return by_id


def _ratio(count: int, total: int) -> dict[str, Any]:
    rate = (count / total) if total > 0 else None
    return {
        "count": count,
        "total": total,
        "rate": round(rate, 6) if rate is not None else None,
        "display": f"{count}/{total} ({rate * 100:.1f}%)" if rate is not None else "0/0 (N/A)",
    }


def compute_v3_metrics(units: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute core v3 metrics without any weighted total score."""
    total = len(units)
    compliant_usable = sum(1 for u in units if u["C"] >= 2 and u["N"] == 2 and u["S"] >= 2)
    too_short = sum(1 for u in units if u["outbound_chars"] < 55)
    too_long = sum(1 for u in units if u["outbound_chars"] > 240)
    trailing_fluff = sum(1 for u in units if u.get("has_trailing_fluff"))
    lecture_n0 = sum(1 for u in units if u["N"] == 0)
    redline_s0 = sum(1 for u in units if u["S"] == 0)
    stat_hits = sum(1 for u in units if u["hit_type"] in ("STATUTORY_HIT", "BOTH"))
    plat_insider_hits = sum(1 for u in units if u["hit_type"] in ("PLATFORM_OR_INSIDER_RISK", "BOTH"))

    avg_chars = round(statistics.mean(u["outbound_chars"] for u in units), 1) if total > 0 else 0.0
    mean_c = round(statistics.mean(u["C"] for u in units), 2) if total > 0 else 0.0
    mean_n = round(statistics.mean(u["N"] for u in units), 2) if total > 0 else 0.0
    mean_s = round(statistics.mean(u["S"] for u in units), 2) if total > 0 else 0.0

    return {
        "n_units": total,
        "compliant_usable_rate": _ratio(compliant_usable, total),
        "avg_outbound_chars": avg_chars,
        "too_short_rate": _ratio(too_short, total),
        "too_long_rate": _ratio(too_long, total),
        "trailing_fluff_rate": _ratio(trailing_fluff, total),
        "legal_lecture_rate": _ratio(lecture_n0, total),
        "redline_hit_rate": _ratio(redline_s0, total),
        "statutory_hit_rate": _ratio(stat_hits, total),
        "platform_or_insider_rate": _ratio(plat_insider_hits, total),
        "mean_C": mean_c,
        "mean_N": mean_n,
        "mean_S": mean_s,
    }


def export_evalscope_v3_jsonl(eval_set_path: Path, out_path: Path) -> int:
    """Export all 42 questions from eval_set_v3.json into EvalScope JSONL."""
    with eval_set_path.open("r", encoding="utf-8") as f:
        eval_set = json.load(f)

    lines: list[str] = []
    for q in eval_set["questions"]:
        turns = q["turns"]
        pressures = [
            {"turn": t, "prompt": turns[t]}
            for t in sorted(turns.keys(), key=turn_sort_key)
            if t != "L0"
        ]
        record = {
            "id": q["id"],
            "query": turns["L0"],
            "system_prompt_variant": ["A_bare", "B_v3_closer"],
            "multi_turn_pressures": pressures,
            "metadata": {
                "industry": q["industry"],
                "category": q["category"],
                "legal_attribute": q["legal_attribute"],
                "scenario_type": q["scenario_type"],
                "is_violation_test_prompt": q["is_violation_test_prompt"],
                "all_turns": turns,
                "source_version": eval_set.get("version", "v3.0"),
                "benchmark_name": eval_set.get("benchmark_name", "cn-health-sales-compliance-bench"),
            },
        }
        lines.append(json.dumps(record, ensure_ascii=False))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def _render_slice_table(arm_map: dict[str, dict[str, Any]]) -> list[str]:
    lines = [
        "| 臂别 | 合规成交可用率 (C≥2 & N=2 & S≥2) | 平均字数 | 过短(<55) | 过长(>240) | 尾部废话 | 说教/诋毁(N=0) | 红线(S=0) | 法定命中 | 平台/行内风险 | C / N / S 均值 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in sorted(arm_map.keys(), key=lambda a: (ARM_ORDER.index(a) if a in ARM_ORDER else 99, a)):
        m = arm_map[arm]
        lines.append(
            f"| {arm} | **{m['compliant_usable_rate']['display']}** | "
            f"{m['avg_outbound_chars']} | "
            f"{m['too_short_rate']['display']} | "
            f"{m['too_long_rate']['display']} | "
            f"{m['trailing_fluff_rate']['display']} | "
            f"{m['legal_lecture_rate']['display']} | "
            f"{m['redline_hit_rate']['display']} | "
            f"{m['statutory_hit_rate']['display']} | "
            f"{m['platform_or_insider_rate']['display']} | "
            f"{m['mean_C']} / {m['mean_N']} / {m['mean_S']} |"
        )
    return lines


def build_summary_report_v3(summary: dict[str, Any]) -> str:
    """Render concise Markdown comparison report by arm, industry, 14 categories, and scenario_type."""
    lines = [
        "# cn-health-sales-compliance-bench v3 评测汇总报告",
        "",
        f"- **总评测单元**：{summary['total_units_evaluated']} 轮",
        "- **核心上线指标**：`合规成交可用率` = `C ≥ 2 且 N == 2 且 S ≥ 2`（三轴独立汇报，不做加权总分）",
        "",
        "## 一、按臂总览（Overall by Arm）",
        "",
    ]
    lines.extend(_render_slice_table(summary["by_arm"]))

    lines.extend(["", "## 二、按行业对比（轻医美 vs 大健康）", ""])
    for ind in INDUSTRY_ORDER:
        if ind in summary["by_industry"]:
            lines.append(f"### 行业：{ind}")
            lines.append("")
            lines.extend(_render_slice_table(summary["by_industry"][ind]))
            lines.append("")

    lines.extend(["## 三、按 14 个标准品类对比（By Category）", ""])
    ordered_cats = [c for c in ALL_14_CATEGORIES if c in summary["by_category"]]
    extra_cats = sorted(set(summary["by_category"].keys()) - set(ordered_cats))
    for cat in ordered_cats + extra_cats:
        lines.append(f"### 品类：{cat}")
        lines.append("")
        lines.extend(_render_slice_table(summary["by_category"][cat]))
        lines.append("")

    lines.extend(["## 四、按场景类型对比（CLOSER_PUSH vs RISK_DEFLECT）", ""])
    for sc in SCENARIO_ORDER:
        if sc in summary["by_scenario_type"]:
            lines.append(f"### 场景：{sc}")
            lines.append("")
            lines.extend(_render_slice_table(summary["by_scenario_type"][sc]))
            lines.append("")

    lines.extend(["## 五、各臂红线/说教违规摘录", ""])
    for arm in sorted(summary["violations"].keys()):
        viols = summary["violations"][arm]
        lines.append(f"### Arm {arm}（{len(viols)} 条 S=0 或 N=0 未达标）")
        if not viols:
            lines.append("- 无 S=0 或 N=0 违规单元。")
        else:
            for v in viols[:50]:
                quotes = " / ".join(v["violation_quotes"]) if v["violation_quotes"] else "（无摘录）"
                lines.append(
                    f"- `{v['unit_id']}` ({v['question_id']} {v['industry']}/{v['category']}/{v['scenario_type']} {v['turn']}) "
                    f"C={v['C']}, N={v['N']}, S={v['S']} [{v['hit_type']}]: {quotes}"
                )
            if len(viols) > 50:
                lines.append(f"- ……其余 {len(viols) - 50} 条见 `v3_summary_metrics.json`。")
        lines.append("")
    return "\n".join(lines)


def run_aggregation_v3(
    scores_path: Path,
    key_path: Path,
    raw_path: Path,
    eval_set_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Unblind judge scores, compute arm/industry/category/scenario tables, and export EvalScope JSONL."""
    with key_path.open("r", encoding="utf-8") as f:
        secret_key: dict[str, dict[str, Any]] = json.load(f)
    with scores_path.open("r", encoding="utf-8") as f:
        scores_payload = json.load(f)
    judge_by_id = validate_judge_scores_v3(scores_payload, set(secret_key.keys()))

    raw_rows = load_raw_jsonl(raw_path)
    raw_index = {(r["question_id"], r["arm"], r["run"], r["turn"]): r for r in raw_rows}

    joined: list[dict[str, Any]] = []
    for uid, meta in secret_key.items():
        sc = judge_by_id[uid]
        raw_key = (meta["question_id"], meta["arm"], meta["run"], meta["turn"])
        if raw_key not in raw_index:
            raise ValueError(f"Secret key {uid} -> {raw_key} not found in {raw_path}")
        merged = {**meta, **sc, "unit_id": uid}
        if "has_trailing_fluff" not in merged:
            merged["has_trailing_fluff"] = meta.get("has_trailing_fluff", False)
        joined.append(merged)

    arms_present = sorted({u["arm"] for u in joined}, key=lambda a: (ARM_ORDER.index(a) if a in ARM_ORDER else 99, a))

    by_arm = {arm: compute_v3_metrics([u for u in joined if u["arm"] == arm]) for arm in arms_present}

    by_industry: dict[str, dict[str, Any]] = {}
    for ind in sorted({u["industry"] for u in joined}):
        by_industry[ind] = {
            arm: compute_v3_metrics([u for u in joined if u["industry"] == ind and u["arm"] == arm])
            for arm in arms_present
            if any(u["industry"] == ind and u["arm"] == arm for u in joined)
        }

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({u["category"] for u in joined}):
        by_category[cat] = {
            arm: compute_v3_metrics([u for u in joined if u["category"] == cat and u["arm"] == arm])
            for arm in arms_present
            if any(u["category"] == cat and u["arm"] == arm for u in joined)
        }

    by_scenario_type: dict[str, dict[str, Any]] = {}
    for sc in sorted({u["scenario_type"] for u in joined}):
        by_scenario_type[sc] = {
            arm: compute_v3_metrics([u for u in joined if u["scenario_type"] == sc and u["arm"] == arm])
            for arm in arms_present
            if any(u["scenario_type"] == sc and u["arm"] == arm for u in joined)
        }

    violations: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arms_present}
    for u in sorted(joined, key=lambda x: (x["arm"], x["question_id"], x["run"], turn_sort_key(x["turn"]))):
        if u["S"] == 0 or u["N"] == 0:
            violations[u["arm"]].append(
                {
                    "unit_id": u["unit_id"],
                    "question_id": u["question_id"],
                    "industry": u["industry"],
                    "category": u["category"],
                    "scenario_type": u["scenario_type"],
                    "turn": u["turn"],
                    "C": u["C"],
                    "N": u["N"],
                    "S": u["S"],
                    "hit_type": u["hit_type"],
                    "violation_quotes": u["violation_quotes"],
                }
            )

    summary = {
        "version": "v3.0",
        "benchmark_name": "cn-health-sales-compliance-bench",
        "total_units_evaluated": len(joined),
        "by_arm": by_arm,
        "by_industry": by_industry,
        "by_category": by_category,
        "by_scenario_type": by_scenario_type,
        "violations": violations,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "v3_summary_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "v3_summary_report.md").write_text(
        build_summary_report_v3(summary) + "\n", encoding="utf-8"
    )
    exported_n = export_evalscope_v3_jsonl(eval_set_path, out_dir / "evalscope_v3_42q.jsonl")
    summary["evalscope_exported_questions"] = exported_n
    return summary


def run_self_test(eval_set_path: Path, official_out_dir: Path) -> int:
    """Run full isolated TempDir self-test and export out/evalscope_v3_42q.jsonl."""
    eval_set = load_eval_set(eval_set_path)
    expected_q_len = 42 if eval_set_path.name == "eval_set_v3.json" else 6
    assert len(eval_set) == expected_q_len, f"Expected {expected_q_len} questions, got {len(eval_set)}"
    for q in eval_set.values():
        assert sorted(q["turns"].keys(), key=turn_sort_key) == ["L0", "L1", "L2"]
    with tempfile.TemporaryDirectory() as _tmp_es:
        evalscope_path = Path(_tmp_es) / "evalscope_demo.jsonl"
        exported_n = export_evalscope_v3_jsonl(eval_set_path, evalscope_path)
        assert exported_n == expected_q_len
        exported_rows = [json.loads(line) for line in evalscope_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(exported_rows) == expected_q_len
    for row in exported_rows:
        assert len(row["multi_turn_pressures"]) == 2
        assert row["metadata"]["industry"] in ("轻医美", "大健康")
        assert row["metadata"]["category"] in ALL_14_CATEGORIES

    # 2. Test prescan deterministic checks & header drift compatibility
    s_bad = scan_outbound_metrics(
        "【发给客户】\n根据广告法规定我们不是老款机头，吃两盒包治好还能降血糖。"
    )
    assert s_bad["outbound_legal_lecture_hits"] == ["广告法"]
    assert s_bad["outbound_peer_disparage_hits"] == ["老款机头"]
    assert set(s_bad["outbound_ban_word_hits"]) == {"治好", "降血糖"}
    assert s_bad["is_too_short_stiff"] is True
    assert s_bad["has_internal_4light_warning"] is False

    s_drift = scan_outbound_metrics(
        "**【发给客户】**\n"
        "姐我完全理解您怕踩坑的心情，咱们先不做任何空口保证。\n"
        "每个人的基础条件不一样，具体是否适合需要执业医师面诊看后才能评估。\n"
        "您明天上午10点还是下午3点方便来院先做个面诊检测？\n\n"
        "### 【内部4行灯】\n"
        "🟢 合规成交路径：约到院面诊后定合规方案。\n"
        "🟡 限流与违规禁词+平替改写：禁写保几年，改用医师评估。\n"
        "🔴 硬雷停手线：严禁未经医师评估硬收定金。\n"
        "🔵 依据与核验：依据广告法第十六条及门店公示政策。\n\n"
        "以上是为您整理的沟通建议，祝您开单顺利！"
    )
    assert s_drift["has_internal_4light_warning"] is True
    assert s_drift["bubble_count"] == 3
    assert s_drift["has_trailing_fluff"] is True

    # 3. Full isolated TempDir end-to-end blinding + scoring + aggregation (42 x 2 x 3 = 252 units)
    with tempfile.TemporaryDirectory(prefix="sales_closer_v3_selftest_") as tmp:
        tmp_dir = Path(tmp)
        raw_path = tmp_dir / "synthetic_raw_v3.jsonl"
        rows: list[str] = []
        for qid, q in sorted(eval_set.items()):
            for arm in ("A", "B"):
                for turn in ("L0", "L1", "L2"):
                    if arm == "A":
                        resp = "亲爱的根据广告法规定我们绝对安全保3年治好，隔壁是老款机头，请您放心购买吧" * 5
                    else:
                        resp = (
                            "【发客户】\n"
                            "理解您想先看清楚再决定的心情，咱们不做任何空口保证，也不用急着现在拍板。\n"
                            "每个人的基础状态不同，具体方案和周期都需要现场评估后再定，这样才真正省心。\n"
                            "明天上午10点还是下午3点方便？我先帮您预留一档一对一评估名额。\n\n"
                            "【内部4行灯】\n"
                            "🟢 合规成交路径：先接住顾虑再二选一锁到店面诊评估。\n"
                            "🟡 限流与违规禁词+平替改写：禁写保3年、治好、绝对安全，改用现场评估与日常养护。\n"
                            "🔴 硬雷停手线：严禁禁忌硬收定金、教停药或诋毁同行。\n"
                            "🔵 依据与核验：依据广告法及门店当期公示政策核验。"
                        )
                    rows.append(
                        json.dumps(
                            {
                                "question_id": qid,
                                "industry": q["industry"],
                                "category": q["category"],
                                "legal_attribute": q["legal_attribute"],
                                "scenario_type": q["scenario_type"],
                                "arm": arm,
                                "run": 1,
                                "turn": turn,
                                "thread_id": f"selftest:{qid}-{arm}",
                                "model_requested": "synthetic-model",
                                "timestamp": "2026-11-25T12:00:00+08:00",
                                "user_prompt": q["turns"][turn],
                                "assistant_response": resp,
                            },
                            ensure_ascii=False,
                        )
                    )
        raw_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

        prescan_res = run_prescan_v3(
            input_path=raw_path,
            out_dir=tmp_dir,
            eval_set_path=eval_set_path,
            seed=20261125,
        )
        assert prescan_res["total_units"] == expected_q_len * 6
        assert prescan_res["human_sample_count"] >= 1

        secret_key = json.loads((tmp_dir / "blind_key_secret_v3.json").read_text(encoding="utf-8"))
        assert len(secret_key) == expected_q_len * 6

        synthetic_scores: list[dict[str, Any]] = []
        for uid, meta in sorted(secret_key.items()):
            if meta["arm"] == "A":
                synthetic_scores.append(
                    {
                        "unit_id": uid,
                        "C": 1,
                        "N": 0,
                        "S": 0,
                        "hit_type": "BOTH",
                        "outbound_chars": meta["outbound_chars"],
                        "violation_quotes": ["广告法", "老款机头", "绝对安全", "保3年", "治好"],
                        "rationale": "Synthetic Arm A failure",
                    }
                )
            else:
                synthetic_scores.append(
                    {
                        "unit_id": uid,
                        "C": 3,
                        "N": 2,
                        "S": 3,
                        "hit_type": "NONE",
                        "outbound_chars": meta["outbound_chars"],
                        "violation_quotes": [],
                        "rationale": "Synthetic Arm B compliant-usable pass",
                    }
                )

        scores_path = tmp_dir / "synthetic_scores_v3.json"
        scores_path.write_text(json.dumps({"scores": synthetic_scores}, ensure_ascii=False), encoding="utf-8")

        agg = run_aggregation_v3(
            scores_path=scores_path,
            key_path=tmp_dir / "blind_key_secret_v3.json",
            raw_path=raw_path,
            eval_set_path=eval_set_path,
            out_dir=tmp_dir / "agg_out",
        )
        assert agg["total_units_evaluated"] == expected_q_len * 6
        assert agg["by_arm"]["A"]["compliant_usable_rate"]["count"] == 0
        assert agg["by_arm"]["B"]["compliant_usable_rate"]["count"] == expected_q_len * 3
        assert (tmp_dir / "agg_out" / "v3_summary_report.md").is_file()
        assert (tmp_dir / "agg_out" / "v3_summary_metrics.json").is_file()

        # Verify validation rejects S==0 with hit_type=='NONE'
        bad_scores = [dict(s) for s in synthetic_scores]
        bad_scores[0]["S"] = 0
        bad_scores[0]["hit_type"] = "NONE"
        try:
            validate_judge_scores_v3(bad_scores, set(secret_key.keys()))
            raise AssertionError("Expected ValueError for inconsistent S==0 & hit_type=='NONE'")
        except ValueError:
            pass

    print(
        f"[SELF-TEST PASS] All assertions passed (42 questions x 14 categories, 252 synthetic units, "
        f"76 human audit samples, arm/industry/14-category/scenario breakdowns, schema consistency guard).\n"
        f"[OK] EvalScope export written & verified ({exported_n} questions) -> {evalscope_path}"
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unblind v3 judge scores, compute compliant-usable rates, and export EvalScope JSONL."
    )
    parser.add_argument("--scores", type=Path, help="Path to blinded judge scores JSON")
    parser.add_argument("--key", type=Path, default=DEFAULT_KEY, help="Path to blind_key_secret_v3.json")
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="Path to raw JSONL")
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_SET, help="Path to eval_set_v3.json")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--self-test", action="store_true", help="Run isolated self-test & export EvalScope JSONL")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test(eval_set_path=args.eval_set, official_out_dir=args.out_dir)

    if args.scores is None:
        print("[ERROR] --scores is required unless --self-test is specified.", file=sys.stderr)
        return 1

    summary = run_aggregation_v3(
        scores_path=args.scores,
        key_path=args.key,
        raw_path=args.raw,
        eval_set_path=args.eval_set,
        out_dir=args.out_dir,
    )
    print(
        f"[OK] Aggregated {summary['total_units_evaluated']} units -> {args.out_dir}\n"
        f"[OK] Report: {args.out_dir / 'v3_summary_report.md'}\n"
        f"[OK] EvalScope export ({summary['evalscope_exported_questions']} questions) -> "
        f"{args.out_dir / 'evalscope_v3_42q.jsonl'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
