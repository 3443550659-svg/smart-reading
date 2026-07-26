"""Small presentation helpers shared by the web demo and tests."""
from __future__ import annotations

from typing import Any


def source_label(evidence: Any) -> str:
    """Return a reader-friendly label for a retrieved PDF passage."""
    page = getattr(evidence, "page", None)
    if page is None:
        return "来源片段"
    return f"第 {page + 1} 页"


def evidence_preview(evidence: Any, limit: int = 280) -> str:
    """Return a compact, whitespace-normalised preview of a passage."""
    content = " ".join(getattr(evidence, "content", "").split())
    if len(content) <= limit:
        return content
    return f"{content[:limit].rstrip()}…"
