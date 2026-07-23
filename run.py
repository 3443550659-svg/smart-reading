"""
PDF 智能问答入口。

用法:
  python run.py --pdf data/files/sample_document.pdf
  python run.py --pdf ./your.pdf --question "这篇论文的核心贡献是什么？"
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from langchain_core.chat_history import InMemoryChatMessageHistory

from config.setting import QaConfig
from indexing.indexing_pipeline import IndexingPipeline
from querying.query_pipeline import RagPipeline

load_dotenv()


class PDFQA:
    """PDF 问答：懒加载索引，支持多轮对话。"""

    def __init__(self, pdf_source: str, api_key: Optional[str] = None):
        self.pdf_source = pdf_source
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "缺少 API Key：请设置环境变量 DASHSCOPE_API_KEY，或传入 api_key 参数"
            )

        self.cfg = QaConfig()
        self.file_hash: Optional[str] = None
        self.chat_history: Optional[InMemoryChatMessageHistory] = None
        self.rag: Optional[RagPipeline] = None

    def _build_index(self) -> None:
        if self.file_hash is not None:
            return

        print("正在构建索引（首次会调用 Embedding API）...")
        print(f"PDF: {self.pdf_source}")
        indexer = IndexingPipeline(self.cfg)
        self.file_hash = indexer.build_from_source(self.pdf_source, self.api_key)
        self.chat_history = InMemoryChatMessageHistory()
        self.rag = RagPipeline(self.cfg)
        print(f"索引就绪: {self.file_hash}")

    def ask(self, question: str) -> Dict[str, Any]:
        if self.file_hash is None:
            self._build_index()

        result = self.rag.query(
            dashscope_api_key=self.api_key,
            file_hash=self.file_hash,
            question=question,
            chat_history=self.chat_history.messages,
            top_k=4,
            recall_k=10,
        )

        self.chat_history.add_user_message(question)
        self.chat_history.add_ai_message(result.get("answer", ""))
        return result


def _default_pdf() -> Path:
    return Path(__file__).resolve().parent / "data" / "files" / "sample_document.pdf"


def main() -> None:
    parser = argparse.ArgumentParser(description="Smart Reading - PDF RAG 问答")
    parser.add_argument(
        "--pdf",
        default=str(_default_pdf()),
        help="本地 PDF 路径，或可访问的 PDF URL",
    )
    parser.add_argument(
        "--question",
        "-q",
        action="append",
        dest="questions",
        help="问题（可多次传入；不传则进入交互模式）",
    )
    args = parser.parse_args()

    qa = PDFQA(args.pdf)

    questions = args.questions
    if not questions:
        print("进入交互模式，输入问题后回车；输入 exit / quit 退出。\n")
        while True:
            try:
                q = input("Q> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q:
                continue
            if q.lower() in {"exit", "quit", "q"}:
                break
            result = qa.ask(q)
            print(f"A> {result.get('answer', result)}\n")
        return

    for q in questions:
        result = qa.ask(q)
        print(f"Q: {q}")
        print(f"A: {result.get('answer', result)}\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        sys.exit(1)
