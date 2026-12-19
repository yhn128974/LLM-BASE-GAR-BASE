"""05 - 文本切分（Text Splitter）：对比 CharacterTextSplitter 与 RecursiveCharacterTextSplitter。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_DIR  # noqa: E402

from langchain_community.document_loaders import TextLoader  # noqa: E402
from langchain_text_splitters import (  # noqa: E402
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)


def demo_basic_character_splitter() -> None:
    """1. 固定分隔符切分（适合规则极其简单的短文本）。"""
    splitter = CharacterTextSplitter(separator=" ", chunk_size=5, chunk_overlap=0)
    print("=== 1A. split_text（纯文本列表） ===")
    print(splitter.split_text("a b c d e f"))

    print("\n=== 1B. create_documents（生成 Document 列表） ===")
    docs = splitter.create_documents(["a b c d e f", "e f g h"])
    for doc in docs:
        print(doc)


def demo_recursive_splitter_on_pku() -> None:
    """2. 递归字符切分器（RAG 实战主力，优先按段落/句子自然边界切分）。"""
    loader = TextLoader(str(DATA_DIR / "pku.txt"), encoding="utf-8")
    docs = loader.load()

    # 中文文档建议把中文句号/感叹号/问号也纳入分隔符列表
    recursive_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "。", "！", "？", " ", ""],
        chunk_size=150,
        chunk_overlap=30,
    )
    chunks = recursive_splitter.split_documents(docs)

    print(f"\n=== 2. RecursiveCharacterTextSplitter 切分 pku.txt（共 {len(chunks)} 块） ===")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i} (len={len(chunk.page_content)}) ---")
        print(chunk.page_content)


if __name__ == "__main__":
    demo_basic_character_splitter()
    demo_recursive_splitter_on_pku()
