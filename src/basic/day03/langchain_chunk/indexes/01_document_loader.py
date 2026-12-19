"""05 - 文档加载（Document Loader）：加载本地文本并检查 Document 结构。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_DIR  # noqa: E402

from langchain_community.document_loaders import TextLoader  # noqa: E402


def load_and_inspect(filename: str) -> None:
    """加载单个文本文件并打印其 Document 数量、元数据与前 80 字预览。"""
    file_path = DATA_DIR / filename
    loader = TextLoader(str(file_path), encoding="utf-8")
    docs = loader.load()

    print(f"=== 文件: {filename} ===")
    print(f"Document 数量: {len(docs)}")
    for idx, doc in enumerate(docs):
        print(f"[{idx}] metadata={doc.metadata}")
        print(f"[{idx}] 总字符数={len(doc.page_content)}")
        preview = doc.page_content[:80].replace("\n", "\\n")
        print(f"[{idx}] 内容预览: {preview}...\n")


if __name__ == "__main__":
    load_and_inspect("衣服属性.txt")
    load_and_inspect("pku.txt")
