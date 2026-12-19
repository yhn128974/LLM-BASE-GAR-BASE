"""01 - 向量模型（Embedding）：文本向量化与余弦相似度计算。

运行前需先拉取本地向量模型：
    ollama pull mxbai-embed-large
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_embeddings


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """计算两个向量的余弦相似度（范围 [-1, 1]，越接近 1 语义越相似）。"""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def demo_embedding() -> None:
    embeddings = get_embeddings()

    # 1. 单条查询向量化（检索阶段通常对用户问题调用 embed_query）
    query = "北京大学成立于哪一年？"
    query_vec = embeddings.embed_query(query)
    print(f"单句向量维度: {len(query_vec)}, 前 5 维: {query_vec[:5]}")

    # 2. 批量文档向量化（入库阶段通常对文档块调用 embed_documents）
    docs = [
        "北京大学创立于1898年，初名京师大学堂。",
        "今天北京晴朗，最高气温 12 摄氏度。",
        "1937年七七事变后，北大、清华、南开南迁组成西南联大。",
    ]
    doc_vecs = embeddings.embed_documents(docs)
    print(f"批量文档数量: {len(doc_vecs)}")

    # 3. 对比语义相近与无关句子的余弦相似度
    print("\n=== 查询与各文档的余弦相似度 ===")
    for doc, vec in zip(docs, doc_vecs):
        score = cosine_similarity(query_vec, vec)
        print(f"[{score:.4f}] {doc}")


if __name__ == "__main__":
    demo_embedding()
