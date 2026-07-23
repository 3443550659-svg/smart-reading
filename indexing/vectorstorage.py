"""向量库管理。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document

from config.setting import QaConfig

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """按文件哈希加载或新建 Chroma 集合。"""

    def __init__(self, config: QaConfig, embeddings: DashScopeEmbeddings):
        self._config = config
        self._embeddings = embeddings

    def load_or_build(
        self,
        file_hash: str,
        chunks: Optional[List[Document]] = None,
    ) -> Chroma:
        if not file_hash:
            raise ValueError("文件哈希不能为空")

        persist_dir = self._get_persist_dir(file_hash)
        collection_name = self._get_collection_name(file_hash)

        vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=self._embeddings,
            persist_directory=str(persist_dir),
            collection_metadata={"hnsw:space": "cosine"},
        )

        if self._has_data(vector_store):
            logger.info("加载已有向量库: %s", collection_name)
            return vector_store

        if not chunks:
            raise ValueError("向量库不存在且未提供 chunks，无法建库")

        logger.info("新建向量库: %s", collection_name)
        return self._build_vector_store(vector_store, chunks)

    def _has_data(self, vector_store: Chroma) -> bool:
        try:
            return vector_store._collection.count() > 0
        except Exception as e:
            logger.warning("检查向量库数据失败: %s", e)
            return False

    def _build_vector_store(
        self,
        vector_store: Chroma,
        chunks: List[Document],
    ) -> Chroma:
        if not chunks:
            raise ValueError("文档块列表不能为空")

        try:
            vector_store.add_documents(
                documents=chunks,
                ids=[f"doc-{idx}" for idx in range(1, len(chunks) + 1)],
            )
            logger.info("已写入 %s 个文档块", len(chunks))
            return vector_store
        except Exception as e:
            logger.error("构建向量库失败: %s", e)
            raise

    def _get_persist_dir(self, file_hash: str) -> Path:
        persist_dir = Path(self._config.chroma_root_dir) / f"pdf_{file_hash}"
        persist_dir.mkdir(parents=True, exist_ok=True)
        return persist_dir

    def _get_collection_name(self, file_hash: str) -> str:
        return f"{self._config.collection_prefix}_{file_hash}"
