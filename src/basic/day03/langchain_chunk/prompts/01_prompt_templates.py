"""02 - 提示词工程：PromptTemplate、ChatPromptTemplate、FewShot 与结构化输出。"""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotPromptTemplate,
    PromptTemplate,
)
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import get_chat_model


class ClothingSummary(BaseModel):
    """用于演示大模型结构化输出的 Pydantic 模型。"""

    category: str = Field(description="服装类别，例如 外套/衬衫/裤子")
    season: str = Field(description="适用季节")
    material: str = Field(description="主要材质成分")
    colors: list[str] = Field(description="可选颜色列表")


def demo_zero_shot_prompt() -> None:
    """1. Zero-shot：基础 PromptTemplate 与 ChatPromptTemplate。"""
    model = get_chat_model(temperature=0.3)

    # 字符串模板（适合单轮简单指令）
    str_prompt = PromptTemplate.from_template(
        "我的邻居姓{lastname}，他生了个儿子，请推荐 2 个有寓意的名字并简述理由。"
    )
    print("=== 1A. PromptTemplate ===")
    print("格式化结果:", str_prompt.format(lastname="王"))
    print((str_prompt | model).invoke({"lastname": "王"}).text)

    # 对话角色模板（推荐，区分 system 与 human）
    chat_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "你是专注于 {domain} 的资深顾问，回答简明扼要。"),
            ("human", "请解释什么是 {concept}？不超过 50 字。"),
        ]
    )
    print("\n=== 1B. ChatPromptTemplate ===")
    print((chat_prompt | model).invoke({"domain": "大模型应用", "concept": "RAG"}).text)


def demo_few_shot_prompt() -> None:
    """2. Few-shot：通过少量示例规范模型输出格式。"""
    model = get_chat_model(temperature=0.0)
    examples = [
        {"word": "开心", "antonym": "难过"},
        {"word": "高", "antonym": "矮"},
    ]
    example_prompt = PromptTemplate.from_template("词语: {word}\n反义词: {antonym}")
    few_shot_prompt = FewShotPromptTemplate(
        examples=examples,
        example_prompt=example_prompt,
        prefix="请严格按示例格式给出指定词语的反义词：",
        suffix="词语: {input_word}\n反义词:",
        input_variables=["input_word"],
        example_separator="\n\n",
    )
    print("\n=== 2. FewShotPromptTemplate ===")
    print((few_shot_prompt | model).invoke({"input_word": "宽敞"}).text)


def demo_structured_output() -> None:
    """3. 结构化输出：直接让模型返回强类型 Pydantic 对象（信息抽取核心）。"""
    model = get_chat_model(temperature=0.0)
    structured_llm = model.with_structured_output(ClothingSummary)

    raw_text = (
        "这款秋季新款男装衬衫采用棉100%免烫面料，版型宽松，"
        "提供黑色、卡其色、杏色三种选择。"
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "从商品描述中准确抽取结构化字段，不要编造未提及信息。"),
            ("human", "{description}"),
        ]
    )
    result = (prompt | structured_llm).invoke({"description": raw_text})
    print("\n=== 3. with_structured_output 结构化抽取 ===")
    print("对象类型:", type(result).__name__)
    print("JSON 结果:", result.model_dump_json(indent=2, ensure_ascii=False))


if __name__ == "__main__":
    demo_zero_shot_prompt()
    demo_few_shot_prompt()
    demo_structured_output()
