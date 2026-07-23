"""索引流水线冒烟测试。"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.setting import QaConfig
from indexing.indexing_pipeline import IndexingPipeline

load_dotenv(ROOT / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        raise SystemExit("请先设置环境变量 DASHSCOPE_API_KEY")

    pdf_path = ROOT / "data" / "files" / "sample_document.pdf"
    if not pdf_path.exists():
        raise SystemExit(f"示例 PDF 不存在: {pdf_path}")

    pipeline = IndexingPipeline(QaConfig())
    logger.info("开始构建索引: %s", pdf_path)
    file_hash = pipeline.build_from_source(str(pdf_path), api_key)
    logger.info("索引构建完成: %s", file_hash)


if __name__ == "__main__":
    main()
