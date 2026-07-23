"""LLM 重排序。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from langchain_community.chat_models import ChatTongyi
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config.setting import QaConfig
from querying.query_prompt import RERANK_PROMPT


@dataclass
class RetrievedEvidence:
    content: str
    source: str
    page: Optional[int]
    score: float
    vector_score: float
    llm_score: Optional[float] = None


class RerankPipeline:
    """预过滤 → LLM 批量精排 → 组装证据上下文。"""

    def __init__(self, config: QaConfig, llm: ChatTongyi) -> None:
        self._config = config
        self._llm = llm
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", RERANK_PROMPT),
                (
                    "human",
                    "问题:{question}\n\n{chunks}\n\n"
                    "请为以上每个候选片段打分（0-10分），按以下格式输出：\n"
                    "候选片段 1: X.X\n候选片段 2: X.X\n...\n分数:",
                ),
            ]
        )
        self._batch_chain = prompt | self._llm | StrOutputParser()

    def rerank(
        self,
        query: str,
        recalled_docs: List[Document],
        vec_scores: List[float],
        final_top_n: int = 4,
    ) -> Tuple[List[RetrievedEvidence], str]:
        pre_docs = self._filter(recalled_docs)
        score_map = {doc.page_content: s for doc, s in zip(recalled_docs, vec_scores)}
        final_docs, llm_scores = self._llm_rerank_batch(
            query, pre_docs, top_n=final_top_n
        )

        evidence_list: List[RetrievedEvidence] = []
        for i, doc in enumerate(final_docs):
            meta = doc.metadata or {}
            evidence_list.append(
                RetrievedEvidence(
                    content=doc.page_content,
                    source=meta.get("source", "Unknown"),
                    page=meta.get("page"),
                    score=llm_scores[i],
                    vector_score=score_map.get(doc.page_content, 0.0),
                    llm_score=llm_scores[i],
                )
            )

        context_lines = []
        for idx, ev in enumerate(evidence_list, 1):
            page_str = f"第{ev.page + 1}页" if ev.page is not None else "未知页"
            context_lines.append(
                f"[证据{idx} | 来源：{ev.source} | {page_str}]\n{ev.content}"
            )
        return evidence_list, "\n\n".join(context_lines)

    def _filter(
        self,
        docs: List[Document],
        min_len: int = 40,
        max_len: int = 2000,
    ) -> List[Document]:
        filtered = [
            doc for doc in docs if min_len <= len(doc.page_content) <= max_len
        ]
        seen = set()
        kept: List[Document] = []
        for doc in filtered:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                kept.append(doc)
        return kept

    def _llm_rerank_batch(
        self,
        question: str,
        documents: List[Document],
        top_n: int = 4,
    ) -> Tuple[List[Document], List[float]]:
        if not documents:
            return [], []

        chunks_text = "\n\n".join(
            f"候选片段 {idx}:\n{doc.page_content[:1000]}"
            for idx, doc in enumerate(documents, 1)
        )

        try:
            result_text = self._batch_chain.invoke(
                {"question": question, "chunks": chunks_text}
            )
            scores = self._parse_batch_scores(result_text, len(documents))
            scores = [max(0.0, min(10.0, s)) for s in scores]

            scored = sorted(zip(scores, documents), key=lambda x: x[0], reverse=True)
            docs = [d for _, d in scored[:top_n]]
            final_scores = [s for s, _ in scored[:top_n]]
            return docs, final_scores
        except Exception as e:
            print(f"批量打分失败: {e}")
            return [], []

    def _parse_batch_scores(self, text: str, expected_count: int) -> List[float]:
        pattern = r"候选片段\s*(\d+)[:：]\s*(\d+(?:\.\d+)?)"
        matches = re.findall(pattern, text)
        if not matches:
            return [0.0] * expected_count

        score_dict = {int(idx): float(score) for idx, score in matches}
        return [score_dict.get(i + 1, 0.0) for i in range(expected_count)]
