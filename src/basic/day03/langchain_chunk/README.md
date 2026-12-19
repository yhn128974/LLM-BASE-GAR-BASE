# LangChain 1.x 核心模块实战教程（`langchain_chunk`）

本目录已全面重构为 **LangChain 1.x（`langchain 1.2+` / `langchain-core 1.7+`）** 标准写法，彻底移除已废弃的 0.x 接口，按从底层模型到完整 RAG 与 Agent 的顺序编排。

---

## 一、运行前准备

1. 确保 Conda 激活环境为 `dl_project`。
2. 确保本机 Ollama 服务已启动，并拉取好对话模型与向量模型：
   ```powershell
   ollama pull qwen3.5:4b
   ollama pull mxbai-embed-large
   ```
   > 说明：`models/02_embedding.py` 与 `indexes/03_vectorstore_rag.py` 依赖 `mxbai-embed-large`；其余脚本只需 `qwen3.5:4b`（文档加载与切分脚本无需模型即可运行）。
3. 本教程共享配置统一放在 [`common.py`](./common.py) 中（已自动配置 `NO_PROXY="127.0.0.1,localhost"`，避免本机代理干扰 Ollama）。

---

## 二、推荐学习路线（01 → 06）

| 阶段 | 文件 | 核心知识点 |
| --- | --- | --- |
| 01 模型基础 | `models/01_llm_and_chat.py` | `OllamaLLM` vs `ChatOllama`、`SystemMessage`/`HumanMessage`、`invoke`/`stream`/`batch` |
| 01 向量模型 | `models/02_embedding.py` | `OllamaEmbeddings`、`embed_query` vs `embed_documents`、向量维度与余弦相似度计算 |
| 02 提示工程 | `prompts/01_prompt_templates.py` | `PromptTemplate`、`ChatPromptTemplate`、`FewShotPromptTemplate`、`with_structured_output` 结构化输出 |
| 03 LCEL 链 | `Chains/01_lcel_chains.py` | 管道符 `\|`、`StrOutputParser`、顺序多步链（`RunnableParallel` 传参）、并行扇出 |
| 04 多轮记忆 | `Memory/01_memory_chat.py` | `InMemoryChatMessageHistory + RunnableWithMessageHistory`（按 `session_id` 隔离）与 `MemorySaver` |
| 05 文档加载 | `indexes/01_document_loader.py` | `TextLoader` 加载 `data/衣服属性.txt` 与 `data/pku.txt`，查看 `Document` 结构 |
| 05 文本切分 | `indexes/02_text_splitter.py` | `CharacterTextSplitter` vs `RecursiveCharacterTextSplitter`、`chunk_size` 与 `chunk_overlap` |
| 05 向量 RAG | `indexes/03_vectorstore_rag.py` | 加载 → 切分 → 向量化 → `Chroma` 持久化 → `similarity_search_with_score` → LCEL 检索增强问答 |
| 06 工具代理 | `agent/01_tool_agent.py` | `create_agent` + `MemorySaver` + `@tool`（安全 AST 计算器 + 商品属性查询）多轮工具调用 |

---

## 三、LangChain 0.x → 1.x 核心变更速查

| 废弃的 0.x 写法 | 现代 1.x 标准写法 |
| --- | --- |
| `from langchain_community.llms import Ollama` | `from langchain_ollama import OllamaLLM` |
| `from langchain_community.chat_models import ChatOllama` | `from langchain_ollama import ChatOllama` |
| `from langchain_community.embeddings import OllamaEmbeddings` | `from langchain_ollama import OllamaEmbeddings` |
| `from langchain import PromptTemplate` | `from langchain_core.prompts import PromptTemplate` |
| `from langchain.text_splitter import ...` | `from langchain_text_splitters import ...` |
| `model(prompt)` / `chain.run(...)` | `model.invoke(...)` / `chain.invoke({...})` |
| `LLMChain` + `SimpleSequentialChain` | LCEL：`prompt \| model \| StrOutputParser()` / `RunnableParallel` |
| `ConversationChain` + `ConversationBufferMemory` | `RunnableWithMessageHistory` 或 `MemorySaver`（LangGraph） |
| `load_tools` + `initialize_agent` + `AgentType` | `from langchain.agents import create_agent` + `@tool` |

---

## 四、运行示例

在项目根目录或任意目录运行均可（每个脚本都已处理好导入路径与数据路径）：

```powershell
python src/dev/day03/langchain_chunk/indexes/01_document_loader.py
python src/dev/day03/langchain_chunk/indexes/02_text_splitter.py
python src/dev/day03/langchain_chunk/Chains/01_lcel_chains.py
```
