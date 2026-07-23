"""基于检索上下文生成最终答案。"""
from __future__ import annotations

from typing import List

from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from .query_prompt import READING_HELPER_PROMPT


class AnswerGenerator:
    def __init__(self, llm: ChatTongyi):
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", READING_HELPER_PROMPT),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        self._chain = prompt | llm | StrOutputParser()

    def generate(
        self,
        question: str,
        chat_history: List[BaseMessage],
        context: str,
    ) -> str:
        return self._chain.invoke(
            {
                "input": question,
                "chat_history": chat_history,
                "context": context,
            }
        )
