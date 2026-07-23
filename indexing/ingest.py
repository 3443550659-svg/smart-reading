"""PDF 加载与切分。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List
from urllib.parse import urlparse

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.setting import QaConfig

logger = logging.getLogger(__name__)


class PdfIngestor:
    """PDF 文档加载与切分。"""

    SEPARATORS = [
        "\n",
        "(?<=。)",
        "(?<=！)",
        "(?<=？)",
        "(?<=；)",
        "(?<=，)",
        " ",
        "",
    ]

    def __init__(self, config: QaConfig) -> None:
        self._config = config
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            is_separator_regex=True,
            separators=self.SEPARATORS,
        )

    def _split_documents(self, documents: List[Document]) -> List[Document]:
        if not documents:
            logger.warning("PDF 文档为空，无法切分")
            return []
        try:
            chunks = self._splitter.split_documents(documents)
            logger.debug("切分完成: %s 页 → %s 块", len(documents), len(chunks))
            return chunks
        except Exception as e:
            raise RuntimeError(f"文档切分失败: {e}") from e

    def ingest(self, pdf_source: str) -> List[Document]:
        """从本地路径或 URL 加载并切分 PDF。"""
        if not pdf_source:
            raise ValueError("pdf_source 不能为空")

        if self._is_url(pdf_source):
            logger.info("从 URL 加载 PDF: %s", pdf_source)
            return self._ingest_from_url(pdf_source)

        logger.info("从本地加载 PDF: %s", pdf_source)
        return self._ingest_from_file(pdf_source)

    def _ingest_from_url(self, url: str) -> List[Document]:
        try:
            documents = PyMuPDFLoader(url).load()
            return self._split_documents(documents)
        except Exception as e:
            raise RuntimeError(f"从 URL 加载 PDF 失败 ({url}): {e}") from e

    def _is_url(self, source: str) -> bool:
        try:
            result = urlparse(source)
            return result.scheme in {"http", "https"} and bool(result.netloc)
        except Exception:
            return False

    def _ingest_from_file(self, file_path: str) -> List[Document]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF 文件不存在: {file_path}")
        if not path.is_file():
            raise ValueError(f"路径不是文件: {file_path}")

        try:
            documents = PyMuPDFLoader(str(path)).load()
            return self._split_documents(documents)
        except Exception as e:
            raise RuntimeError(f"PDF 加载失败 ({file_path}): {e}") from e
