"""索引构建流水线：PDF → 切分 → Embedding → Chroma。"""
from __future__ import annotations

import logging
from urllib.parse import urlparse

import requests
from langchain_community.embeddings import DashScopeEmbeddings

from config.setting import QaConfig
from .ingest import PdfIngestor
from .storage import PdfBytesStore
from .vectorstorage import VectorStoreManager

logger = logging.getLogger(__name__)


class IndexingPipeline:
    """离线索引构建。"""

    def __init__(self, config: QaConfig):
        self._config = config
        self._store = PdfBytesStore()
        self._ingestor = PdfIngestor(self._config)

    def build_from_source(self, pdf_source: str, dashscope_api_key: str) -> str:
        """构建索引，返回文件 MD5。"""
        if not pdf_source:
            raise ValueError("PDF 源不能为空")
        if not dashscope_api_key:
            raise ValueError("DashScope API Key 不能为空")

        file_hash = self._compute_hash(pdf_source)
        logger.info("PDF 哈希: %s", file_hash)

        chunks = self._ingestor.ingest(pdf_source)
        if not chunks:
            raise ValueError("PDF 切分后未生成任何文本块")

        embeddings = DashScopeEmbeddings(
            model=self._config.embedding_model,
            dashscope_api_key=dashscope_api_key,
        )
        VectorStoreManager(self._config, embeddings).load_or_build(file_hash, chunks)

        logger.info("索引构建完成: %s", file_hash)
        return file_hash

    def _compute_hash(self, pdf_source: str) -> str:
        try:
            result = urlparse(pdf_source)
            is_url = result.scheme in {"http", "https"} and bool(result.netloc)
        except Exception:
            is_url = False

        if is_url:
            response = requests.get(pdf_source, timeout=30)
            response.raise_for_status()
            return self._store.compute_hash(response.content)

        return self._store.compute_hash_from_file(pdf_source)
