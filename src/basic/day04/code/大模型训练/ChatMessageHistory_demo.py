import json
from pathlib import Path
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    messages_from_dict,
    messages_to_dict,
)

# 当前脚本所在目录下的 history.json
json_path = Path(__file__).resolve().parent / "history.json"


def demo01():
    # 1. LangChain 1.6.4+ 已弃用 ChatMessageHistory / InMemoryChatMessageHistory：
    #    - 仅做消息存储与序列化时，直接用 list[BaseMessage] + HumanMessage / AIMessage 即可
    #    - 多轮 Agent 对话记忆则推荐使用 LangGraph 的 InMemorySaver（checkpointer）
    messages: list[BaseMessage] = []
    # 添加用户消息
    messages.append(HumanMessage(content="在吗？"))
    # 添加大模型消息
    messages.append(AIMessage(content="在"))
    # 打印所有消息
    print(f"messages-->{messages}")

    # 2. 将消息列表转换成字典列表，方便保存到文件或数据库
    # 2.1 messages_to_dict() 将 BaseMessage 列表转换成字典列表
    dicts = messages_to_dict(messages)
    print(f"dicts-->{dicts}")

    # 2.2 将 dicts 保存到 JSON 文件中
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dicts, f, indent=2, ensure_ascii=False)

    # 3. 从文件中读取字典，再还原成消息对象
    # 3.1 读取文件
    with open(json_path, "r", encoding="utf-8") as f:
        loaded_dicts = json.load(f)
    # 3.2 将字典列表转换回 BaseMessage 列表
    chat_messages = messages_from_dict(loaded_dicts)
    print(f"chat_messages-->{chat_messages}")


if __name__ == "__main__":
    demo01()
