"""04 - 多轮对话记忆：RunnableWithMessageHistory（LCEL）与 MemorySaver（LangGraph）。"""

from __future__ import annotations

import sys
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langgraph.checkpoint.memory import MemorySaver

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_chat_model


def demo_lcel_message_history() -> None:
    """方式 1：用 InMemoryChatMessageHistory + RunnableWithMessageHistory 管理按 session_id 隔离的记忆。"""
    model = get_chat_model(temperature=0.0)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "你是一个记忆准确、回答简练的助手。"),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ]
    )
    chain = prompt | model

    session_store: dict[str, InMemoryChatMessageHistory] = {}

    def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in session_store:
            session_store[session_id] = InMemoryChatMessageHistory()
        return session_store[session_id]

    with_history = RunnableWithMessageHistory(
        chain,  # type: ignore[arg-type]
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    config = {"configurable": {"session_id": "user_001"}}
    print("=== 1. RunnableWithMessageHistory 多轮对话 ===")
    for turn in ["小明有1只猫", "小刚有2只狗", "小明和小刚一共有几只宠物？"]:
        reply = with_history.invoke({"input": turn}, config=config)
        print(f"用户: {turn}\n助手: {reply.text}\n")


def demo_langgraph_checkpointer() -> None:
    """方式 2：在 create_agent 中通过 MemorySaver 按 thread_id 持久化对话状态。"""
    model = get_chat_model(temperature=0.0)
    memory = MemorySaver()
    agent = create_agent(
        model=model,
        tools=[],
        system_prompt="你是一个简练的中文助手。",
        checkpointer=memory,
    )

    config = {"configurable": {"thread_id": "thread_demo_01"}}
    print("=== 2. LangGraph MemorySaver 多轮状态记忆 ===")
    for turn in ["我叫阿强，喜欢 Python。", "我刚才说我叫什么名字、喜欢什么语言？"]:
        res = agent.invoke({"messages": [{"role": "user", "content": turn}]}, config=config)
        print(f"用户: {turn}\n助手: {res['messages'][-1].text}\n")


if __name__ == "__main__":
    demo_lcel_message_history()
    demo_langgraph_checkpointer()
