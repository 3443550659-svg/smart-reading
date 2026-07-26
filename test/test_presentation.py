from types import SimpleNamespace

from presentation import evidence_preview, source_label


def test_source_label_uses_one_based_page_numbers():
    assert source_label(SimpleNamespace(page=0)) == "第 1 页"
    assert source_label(SimpleNamespace(page=None)) == "来源片段"


def test_evidence_preview_normalises_and_truncates_text():
    evidence = SimpleNamespace(content="一段\n  带有   空格的内容")
    assert evidence_preview(evidence) == "一段 带有 空格的内容"
    assert evidence_preview(evidence, limit=5) == "一段 带有…"
