"""01 - 模型基础：OllamaLLM vs ChatOllama，以及 invoke / stream / batch 调用方式。"""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_chat_model, get_llm


def demo_llm_vs_chat() -> None:
    """对比纯文本补全接口 OllamaLLM 与对话接口 ChatOllama。"""
    print("=== 1. OllamaLLM（输入字符串 -> 返回字符串） ===")
    llm = get_llm(temperature=0.0)
    text_reply = llm.invoke("用一句话介绍什么是 LangChain。")
    print("返回类型:", type(text_reply).__name__)
    print("输出内容:", text_reply)

    print("\n=== 2. ChatOllama（输入消息列表 -> 返回 AIMessage） ===")
    chat = get_chat_model(temperature=0.3)
    messages = [
        SystemMessage(content="你是一个简洁准确的 Python 架构师。"),
        HumanMessage(content="用两句话对比 OllamaLLM 和 ChatOllama 的使用场景。"),
    ]
    ai_msg = chat.invoke(messages)
    print("返回类型:", type(ai_msg).__name__)
    print("输出内容:", ai_msg.text)


def demo_stream_and_batch() -> None:
    """演示流式输出 stream 与批量并发调用 batch。"""
    chat = get_chat_model(temperature=0.5)

    print("\n=== 3. 流式输出 stream（适合前端实时打字效果） ===")
    for chunk in chat.stream("写一首关于秋天的五言绝句，只输出诗句。"):
        print(chunk.text, end="", flush=True)
    print()

    print("\n=== 4. 批量调用 batch（一次处理多个问题） ===")
    questions = ["1+1等于几？只回答数字。", "Python 中列表和元组的核心区别是什么？一句话回答。"]
    results = chat.batch(questions)
    for q, r in zip(questions, results):
        print(f"Q: {q}\nA: {r.text}\n")


if __name__ == "__main__":
    demo_llm_vs_chat()
    demo_stream_and_batch()
