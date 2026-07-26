"""A gentle, reader-first web demo for Smart Reading.

Run with: streamlit run app.py
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st

from presentation import evidence_preview, source_label
from run import PDFQA


PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_PDF = PROJECT_ROOT / "data" / "files" / "sample_document.pdf"


def _reset_conversation() -> None:
    temp_path = st.session_state.pop("uploaded_pdf_path", None)
    if temp_path:
        Path(temp_path).unlink(missing_ok=True)
    st.session_state.pop("qa", None)
    st.session_state.pop("messages", None)
    st.session_state.pop("active_source", None)
    st.session_state.pop("uploaded_file_name", None)


def _save_uploaded_pdf(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.getvalue())
        return temp_file.name


def _get_pdf_qa(source: str, api_key: str) -> PDFQA:
    if st.session_state.get("active_source") != source:
        st.session_state["qa"] = PDFQA(source, api_key=api_key)
        st.session_state["active_source"] = source
        st.session_state["messages"] = []
    return st.session_state["qa"]


def main() -> None:
    st.set_page_config(page_title="Smart Reading", page_icon="📖", layout="wide")
    st.title("Smart Reading")
    st.caption("把一份 PDF 变成可以慢慢追问的阅读伙伴。")

    with st.sidebar:
        st.header("开始阅读")
        source_choice = st.radio("文档来源", ("示例文档", "上传 PDF"))
        uploaded_file = None
        if source_choice == "上传 PDF":
            uploaded_file = st.file_uploader("选择 PDF", type=["pdf"])
        api_key = st.text_input(
            "DashScope API Key",
            value=os.getenv("DASHSCOPE_API_KEY", ""),
            type="password",
            help="仅在本次会话中使用，不会写入文件。",
        )
        if st.button("开始新的阅读", use_container_width=True):
            _reset_conversation()
            st.rerun()
        st.divider()
        st.caption("首次提问会建立索引，耗时和 API 用量取决于文档长度。")

    if source_choice == "示例文档":
        source = str(SAMPLE_PDF)
        document_name = "示例文档"
    elif uploaded_file is not None:
        previous_name = st.session_state.get("uploaded_file_name")
        if previous_name != uploaded_file.name:
            old_path = st.session_state.get("uploaded_pdf_path")
            if old_path:
                Path(old_path).unlink(missing_ok=True)
            st.session_state["uploaded_pdf_path"] = _save_uploaded_pdf(uploaded_file)
            st.session_state["uploaded_file_name"] = uploaded_file.name
            st.session_state.pop("qa", None)
            st.session_state.pop("active_source", None)
            st.session_state["messages"] = []
        source = st.session_state["uploaded_pdf_path"]
        document_name = uploaded_file.name
    else:
        st.info("在左侧上传一份 PDF，或直接使用示例文档开始。")
        return

    st.markdown(f"正在阅读：**{document_name}**")
    if not api_key:
        st.warning("请在左侧填写 DashScope API Key 后开始提问。")
        return

    for message in st.session_state.get("messages", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            for evidence in message.get("evidence", []):
                with st.expander(source_label(evidence)):
                    st.write(evidence_preview(evidence))

    question = st.chat_input("试着问：这份文档的核心观点是什么？")
    if not question:
        return

    st.session_state.setdefault("messages", []).append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("正在查找和整理相关内容…"):
            qa = _get_pdf_qa(source, api_key)
            result = qa.ask(question)
        answer = result.get("answer", "暂时没有得到答案。")
        st.markdown(answer)
        evidence = result.get("evidence", [])
        if evidence:
            st.caption("回答依据")
            for item in evidence:
                with st.expander(source_label(item)):
                    st.write(evidence_preview(item))
        if result.get("error"):
            st.error(result["error"])

    st.session_state["messages"].append(
        {"role": "assistant", "content": answer, "evidence": evidence}
    )


if __name__ == "__main__":
    main()
