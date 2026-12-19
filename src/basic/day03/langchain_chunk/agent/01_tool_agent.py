"""06 - 工具代理（Agent）：LangChain 1.x create_agent + @tool + MemorySaver 多轮对话。"""

from __future__ import annotations

import ast
import operator
import sys
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_DIR, get_chat_model

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"不支持的表达式节点: {type(node).__name__}")


@tool
def calculator(expression: str) -> str:
    """计算四则或幂运算数学表达式，例如 '3 * 3 + 4 * (3 + 2) - 84'。"""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        return str(_eval_node(tree))
    except Exception as exc:
        return f"计算失败: {exc}"


@tool
def query_clothing_info(keyword: str) -> str:
    """从本地商品档案（衣服属性.txt）中检索包含指定关键词（如 尺码、颜色、材质、L码）的记录。"""
    text = (DATA_DIR / "衣服属性.txt").read_text(encoding="utf-8")
    matched = [
        line.strip() for line in text.splitlines() if keyword in line and line.strip()
    ]
    if not matched:
        return f"未找到包含 '{keyword}' 的属性记录。完整档案如下：\n{text}"
    return "\n".join(matched)


def demo_tool_agent() -> None:
    model = get_chat_model(temperature=0.0)
    memory = MemorySaver()

    agent = create_agent(
        model=model,
        tools=[calculator, query_clothing_info],
        system_prompt=(
            "你是一个实用助手，拥有数学计算器 calculator 和服装档案查询 query_clothing_info 两个工具。"
            "涉及数值计算或商品属性查询时请调用工具并基于工具结果准确回答。"
        ),
        checkpointer=memory,
    )

    config = {"configurable": {"thread_id": "agent_demo_01"}}

    questions = [
        "解一下方程：3x + 4(x + 2) - 84 = y，当 x = 3 时 y 是多少？",
        "我身高 172cm、体重 138 斤，查一下商品档案推荐什么尺码？有哪些颜色可选？",
    ]

    for q in questions:
        print(f"用户: {q}")
        res = agent.invoke(
            {"messages": [{"role": "user", "content": q}]}, config=config
        )
        print(f"助手: {res['messages'][-1].text}\n" + "-" * 60)


if __name__ == "__main__":
    demo_tool_agent()
