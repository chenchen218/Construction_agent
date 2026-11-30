#!/usr/bin/env python3
"""Draft pytest cases for a diff with an LLM, run them, and write a review report.

Advisory only: suggestions are written to ``--out-dir`` and never committed.
A human reads the report, keeps what is correct, and adds it to ``tests/``.

    python scripts/suggest_tests.py --base origin/main --out-dir reports/ai
    python scripts/suggest_tests.py --base HEAD~1 --dry-run   # print prompt only

Environment:
    AI_API_KEY   bearer token for an OpenAI-compatible chat completions API
    AI_API_BASE  default https://api.openai.com/v1
    AI_MODEL     default gpt-4.1-mini
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("engine", "workbench")
MAX_DIFF_CHARS = 60_000

SYSTEM_PROMPT = """You write pytest tests for a Python construction-estimating \
engine (packages `engine` and `workbench`). Given a git diff, write focused tests \
for the changed behavior: edge cases, validation errors, unit handling, and \
Hypothesis property tests where an invariant exists. Only use public names that \
appear in the diff or the listed modules. Reply with a single ```python code \
block containing one complete test module and nothing else."""


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout


def build_prompt(base: str) -> str | None:
    diff = git("diff", f"{base}...HEAD", "--", *SOURCE_DIRS, ":(glob)**/*.py")
    if not diff.strip():
        return None
    existing = sorted(p.name for p in (ROOT / "tests").glob("test_*.py"))
    return (
        f"Existing test modules: {', '.join(existing)}\n\n"
        f"Diff against {base}:\n```diff\n{diff[:MAX_DIFF_CHARS]}\n```"
    )


def request_tests(prompt: str) -> str:
    base = os.environ.get("AI_API_BASE", "https://api.openai.com/v1").rstrip("/")
    body = json.dumps(
        {
            "model": os.environ.get("AI_MODEL", "gpt-4.1-mini"),
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
    ).encode()
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {os.environ['AI_API_KEY']}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.load(resp)
    return payload["choices"][0]["message"]["content"]


def extract_code(reply: str) -> str:
    match = re.search(r"```(?:python)?\n(.*?)```", reply, re.DOTALL)
    return (match.group(1) if match else reply).strip() + "\n"


def run_suggested(test_file: Path) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--no-header", str(test_file)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    return proc.returncode, (proc.stdout + proc.stderr)[-8_000:]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "ai")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    prompt = build_prompt(args.base)
    if prompt is None:
        print("No engine/workbench changes; nothing to suggest.")
        return 0
    if args.dry_run:
        print(prompt)
        return 0
    if not os.environ.get("AI_API_KEY"):
        print("AI_API_KEY not set; skipping test suggestions.")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    test_file = args.out_dir / "test_ai_suggested.py"
    test_file.write_text(extract_code(request_tests(prompt)), encoding="utf-8")
    code, output = run_suggested(test_file)

    status = "pass" if code == 0 else "FAIL (review: test bug or real bug?)"
    report = args.out_dir / "report.md"
    report.write_text(
        "## AI-suggested tests (not committed — review before adopting)\n\n"
        f"Base: `{args.base}` · Result: **{status}**\n\n"
        f"```python\n{test_file.read_text(encoding='utf-8')}```\n\n"
        f"<details><summary>pytest output</summary>\n\n```\n{output}\n```\n"
        "</details>\n",
        encoding="utf-8",
    )
    print(report.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
