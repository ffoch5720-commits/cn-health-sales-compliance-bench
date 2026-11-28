#!/usr/bin/env python3
"""Pre-release & external-demo hygiene checker for sales_closer_v3 (zero external deps).

Fail-closed scanner for all public/demo artifacts:
1. Mainland CN mobile (compact/spaced/dashed), ID card, email, explicit WeChat ID;
2. Cloud API keys & tokens (sk-..., AIza..., ghp_..., etc.);
3. Private local paths (/Users/<user>/, /home/<user>/, C:\\Users\\<user>\\) excluding synthetic placeholders;
4. Always masks matched sensitive values in output logs; fails if any target path is missing or 0 files scanned.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent.parent
ENGINE_DIR = PROJECT_DIR / "engine"
for _p in (ENGINE_DIR, SCRIPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from pack_loader import list_packs, load_pack  # noqa: E402

PLACEHOLDER_USERS = {"example", "yourname", "username", "user", "demo", "alice", "bob"}
PLACEHOLDER_EMAIL_DOMAINS = {"example.com", "example.org", "test.local"}

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("API_KEY_SK", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|github_pat)_[A-Za-z0-9_]{20,}\b")),
    ("CN_MOBILE", re.compile(r"(?<!\d)1[3-9]\d[\s-]?\d{4}[\s-]?\d{4}(?!\d)")),
    ("CN_ID_CARD", re.compile(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")),
    ("WECHAT_ID", re.compile(r"(?:微信号|微信|vx|VX|WeChat)\s*[:：]\s*([A-Za-z][A-Za-z0-9_-]{5,19})\b")),
    ("LOCAL_USER_PATH", re.compile(r"(?:/Users/|/home/|[A-Za-z]:\\Users\\)([A-Za-z0-9._-]+)(?:[/\\])")),
]

PUBLIC_SCAN_TARGETS = [
    "README.md",
    "LICENSE",
    "rubric_v3.md",
    "forbidden_categories.md",
    "system_prompt_v3.txt",
    "system_prompt_v3_1_human.txt",
    "engine",
    "eval/scripts",
    "eval/eval_set_l1_demo6.json",
    "eval/out/cross_model_72turn_report.md",
    "packs/_template",
    "packs/home_reno",
    "packs/med_health",
]


def _mask_secret(raw: str) -> str:
    s = raw.strip()
    if len(s) <= 6:
        return "***"
    return f"{s[:3]}***{s[-2:]}(len={len(s)})"


def scan_text_for_leaks(text: str) -> list[tuple[str, str]]:
    """Return list of (code, masked_match) for any sensitive leak found in text."""
    hits: list[tuple[str, str]] = []
    for code, pat in SECRET_PATTERNS:
        for m in pat.finditer(text):
            if code == "LOCAL_USER_PATH" and m.group(1).lower() in PLACEHOLDER_USERS:
                continue
            if code == "EMAIL" and m.group(1).lower() in PLACEHOLDER_EMAIL_DOMAINS:
                continue
            hits.append((code, _mask_secret(m.group(0))))
            break
    return hits


def iter_target_files(targets: list[str] = PUBLIC_SCAN_TARGETS) -> tuple[list[Path], list[str]]:
    files: list[Path] = []
    missing: list[str] = []
    for rel in targets:
        p = PROJECT_DIR / rel
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            found_any = False
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix in {".py", ".json", ".md", ".txt", ".html"}:
                    files.append(child)
                    found_any = True
            if not found_any:
                missing.append(f"{rel}（目录下无有效文件）")
        else:
            missing.append(rel)
    return files, missing


def self_test() -> int:
    # 1) 必须拦住：邮箱、微信号、带空格手机号、Linux/Windows 路径，且日志绝不回显明文
    for sample, expect_code in [
        ("联系我 " + "alice" + "@" + "corp-demo.cn", "EMAIL"),
        ("加我微信号：" + "zhangsan_8899", "WECHAT_ID"),
        ("电话 138 " + "1234 5678", "CN_MOBILE"),
        ("路径 /home/" + "realuser" + "/work/a.py", "LOCAL_USER_PATH"),
        ("路径 C:\\Users\\" + "realuser" + r"\\Desktop\\a.py", "LOCAL_USER_PATH"),
        ("密钥 sk-" + "1234567890abcdef123456", "API_KEY_SK"),
    ]:
        res = scan_text_for_leaks(sample)
        codes = [c for c, _ in res]
        assert expect_code in codes, f"漏拦 {expect_code}：{sample}"
        for _, masked in res:
            assert "1234" not in masked and "zhangsan" not in masked, f"命中值未脱敏：{masked}"
    # 2) 合成占位路径 /Users/example/project 放行
    assert scan_text_for_leaks("示例路径 /Users/example/project/demo.py") == []
    print("[PASS] check_release_hygiene 自检通过（全量敏感模式拦截+脱敏+占位放行）")
    return 0


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if "--self-test" in argv:
        return self_test()

    files, missing = iter_target_files()
    findings: list[str] = []
    for m_rel in missing:
        findings.append(f"[MISSING_TARGET] 目标路径不存在或为空：{m_rel}")
    if not files:
        findings.append("[ZERO_FILES] 扫描文件数为 0，拒绝放行")

    for fpath in files:
        rel = fpath.relative_to(PROJECT_DIR)
        text = fpath.read_text(encoding="utf-8", errors="ignore")
        for code, masked in scan_text_for_leaks(text):
            findings.append(f"[{code}] {rel}: 命中 `{masked}`")

    pack_issues: list[str] = []
    for pid in list_packs():
        pk = load_pack(pid)
        stale_ids = [c["id"] for c in pk["cards"] if c.get("stale")]
        if stale_ids:
            pack_issues.append(f"[STALE_CARDS] pack={pid}: {stale_ids}")
        if not pk.get("personas"):
            pack_issues.append(f"[NO_PERSONAS] pack={pid}")

    print(f"== sales_closer_v3 外发/开源防泄漏体检（扫描 {len(files)} 个文件）==")
    if not findings and not pack_issues:
        print("[PASS] 0 密钥 / 0 手机号 / 0 邮箱 / 0 微信号 / 0 身份证 / 0 敏感路径 / 0 缺失目标 / 0 超期卡！可安全用于外部演示或分层开源。")
        return 0

    for item in findings + pack_issues:
        print("  ⚠️", item)
    print(f"[BLOCK] 共检出 {len(findings) + len(pack_issues)} 项外发前须清理的问题。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
