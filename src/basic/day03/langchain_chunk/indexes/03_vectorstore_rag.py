"""05 - 向量数据库与完整 RAG 检索问答闭环（Chroma + OllamaEmbeddings + LCEL）。

运行前需确保本地已拉取对话与向量模型：
    ollama pull qwen3.5:4b
    ollama pull mxbai-embed-large
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (  # noqa: E402
    CHROMA_DIR,
    DATA_DIR,
    get_chat_model,
    get_embeddings,
)

from langchain_chroma import Chroma  # noqa: E402
from langchain_community.document_loaders import TextLoader  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from langchain_core.output_parsers import StrOutputParser  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langchain_core.runnables import RunnablePassthrough  # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402


def build_or_load_vectorstore() -> Chroma:
    """加载或首次构建本地 Chroma 向量数据库（避免重复运行导致文档重复入库）。"""
    embeddings = get_embeddings()
    if (CHROMA_DIR / "chroma.sqlite3").exists():
        print(f"检测到已有向量库，直接加载: {CHROMA_DIR}")
        return Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embeddings)

    # 1. 加载文档
    docs = TextLoader(str(DATA_DIR / "pku.txt"), encoding="utf-8").load()

    # 2. 切分文档
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "。", " ", ""],
        chunk_size=180,
        chunk_overlap=30,
    )
    split_docs = splitter.split_documents(docs)
    print(f"首次构建向量库，切分得到 {len(split_docs)} 个文本块...")

    # 3. 向量化并持久化到 Chroma
    return Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
    )


def format_docs(docs: list[Document]) -> str:
    """将检索出的多个文档块拼接为上下文字符串。"""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def demo_rag_pipeline() -> None:
    vectorstore = build_or_load_vectorstore()
    query = "1937年北京大学发生了什么？"

    # 4A. 直接相似度检索（带距离分数，L2 距离越小越相似）
    print(f"\n=== 1. 相似度检索结果（问题：{query}） ===")
    scored_docs = vectorstore.similarity_search_with_score(query, k=2)
    for idx, (doc, score) in enumerate(scored_docs):
        print(f"[Top {idx + 1} | score={score:.4f}] {doc.page_content}\n")

    # 4B. 组装为 LCEL RAG 问答链：检索 -> 拼接上下文 -> 模型严格基于上下文作答
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "请严格根据以下检索到的参考资料回答问题；若资料中未提及，请直接回答不知道，不要编造。\n\n"
                "参考资料：\n{context}",
            ),
            ("human", "{question}"),
        ]
    )
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | get_chat_model(temperature=0.0)
        | StrOutputParser()
    )

    print("=== 2. RAG 检索增强生成回答 ===")
    answer = rag_chain.invoke(query)
    print(answer)


if __name__ == "__main__":
    demo_rag_pipeline()
