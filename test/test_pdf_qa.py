"""多轮 PDF 问答冒烟测试。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run import PDFQA

load_dotenv(ROOT / ".env")


def main() -> None:
    pdf_path = ROOT / "data" / "files" / "sample_document.pdf"
    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        raise SystemExit("请先设置环境变量 DASHSCOPE_API_KEY")
    if not pdf_path.exists():
        raise SystemExit(f"示例 PDF 不存在: {pdf_path}")

    qa = PDFQA(str(pdf_path), api_key=api_key)

    questions = [
        "GPT-3的论文链接是什么？",
        "它的Transformer层数有多少层？",  # 依赖上一轮指代
    ]
    for q in questions:
        result = qa.ask(q)
        print(f"Q: {q}")
        print(f"A: {result.get('answer')}\n")


if __name__ == "__main__":
    main()
