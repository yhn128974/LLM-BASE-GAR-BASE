"""langchain_chunk 教程共享配置与工厂函数。"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_ollama import ChatOllama, OllamaEmbeddings, OllamaLLM


def configure_local_no_proxy() -> None:
    """确保访问本地 Ollama (127.0.0.1 / localhost) 时不被系统代理拦截。"""
    no_proxy = os.environ.get("NO_PROXY", "")
    for host in ("127.0.0.1", "localhost"):
        if host not in no_proxy:
            no_proxy = f"{no_proxy},{host}" if no_proxy else host
    os.environ["NO_PROXY"] = no_proxy


def skip_sentence_transformers_preload() -> None:
    """跳过 langchain_text_splitters 初始化时预加载 sentence_transformers。

    在仅使用文本加载或字符切分器时可显著加快启动，并避免触发 TF/Keras/datasets 依赖冲突。
    """
    sys.modules.setdefault("sentence_transformers", None)  # type: ignore[arg-type]


configure_local_no_proxy()
skip_sentence_transformers_preload()

CHUNK_ROOT = Path(__file__).resolve().parent
DATA_DIR = CHUNK_ROOT.parent / "data"
CHROMA_DIR = CHUNK_ROOT / "indexes" / "chroma_db"

OLLAMA_BASE_URL = "http://127.0.0.1:11434"
CHAT_MODEL = "qwen3.5:4b"
EMBED_MODEL = "mxbai-embed-large"


def get_llm(temperature: float = 0.0, model: str = CHAT_MODEL) -> OllamaLLM:
    """创建文本补全风格的 OllamaLLM 实例。"""
    from langchain_ollama import OllamaLLM

    return OllamaLLM(base_url=OLLAMA_BASE_URL, model=model, temperature=temperature)


def get_chat_model(temperature: float = 0.0, model: str = CHAT_MODEL) -> ChatOllama:
    """创建对话风格的 ChatOllama 实例（支持消息角色、结构化输出与工具调用）。"""
    from langchain_ollama import ChatOllama

    return ChatOllama(base_url=OLLAMA_BASE_URL, model=model, temperature=temperature)


def get_embeddings(model: str = EMBED_MODEL) -> OllamaEmbeddings:
    """创建本地 Ollama 向量嵌入模型（需先执行 `ollama pull mxbai-embed-large`）。"""
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(base_url=OLLAMA_BASE_URL, model=model)
