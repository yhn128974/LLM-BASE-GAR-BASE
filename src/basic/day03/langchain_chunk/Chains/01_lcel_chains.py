"""03 - LCEL 链式编排：管道符 |、顺序多步链与 RunnableParallel 并行扇出。"""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnableParallel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_chat_model


def demo_sequential_chain() -> None:
    """顺序多步链：起正式名字 -> 根据正式名字起小名（替代 0.x SimpleSequentialChain）。"""
    model = get_chat_model(temperature=0.5)
    parser = StrOutputParser()

    first_prompt = PromptTemplate.from_template(
        "我的邻居姓{lastname}，生了个儿子，请只给出 1 个两字或三字的中文全名，不要多余解释。"
    )
    first_chain = first_prompt | model | parser

    second_prompt = PromptTemplate.from_template(
        "邻居的儿子大名叫「{child_name}」，请根据这个名字起 1 个亲切的小名并说明原因（30字以内）。"
    )
    second_chain = second_prompt | model | parser

    # 将 first_chain 的输出绑定到键 "child_name"，再交给 second_chain
    overall_chain = RunnableParallel(child_name=first_chain) | second_chain

    print("=== 1. LCEL 顺序多步链 ===")
    print("链结构:", type(overall_chain).__name__)
    result = overall_chain.invoke({"lastname": "王"})
    print("最终输出:", result)


def demo_parallel_chain() -> None:
    """并行扇出链：对同一段内容同时生成「一句话总结」和「关键词」。"""
    model = get_chat_model(temperature=0.0)
    parser = StrOutputParser()

    summary_chain = (
        ChatPromptTemplate.from_template("用不超过 25 字总结这段话：{text}")
        | model
        | parser
    )
    keywords_chain = (
        ChatPromptTemplate.from_template("提取 3 个核心关键词（逗号分隔）：{text}")
        | model
        | parser
    )

    parallel_chain = RunnableParallel(summary=summary_chain, keywords=keywords_chain)

    sample_text = (
        "检索增强生成（RAG）将外部向量知识库与大语言模型结合，"
        "先检索最新或私域文档片段，再交给模型生成有依据的回答，可有效降低幻觉。"
    )
    print("\n=== 2. LCEL 并行链 ===")
    output = parallel_chain.invoke({"text": sample_text})
    print("总结:", output["summary"])
    print("关键词:", output["keywords"])


if __name__ == "__main__":
    demo_sequential_chain()
    # demo_parallel_chain()
