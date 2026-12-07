# 个人学习周报

**周期**：2026年11月30日 至 2026年12月7日
**学习主题**：NLP 阶段全量收官——工业级文本分类项目、模型轻量化压缩与前沿文献精读

---

### 一、 本周核心学习成果

1. **端到端工业级项目实战：海量新闻文本分类系统**：

   - 完成大规模业务文本数据清洗、特征构建与多阶段模型迭代闭环。
   - **多基线与预训练微调对比**：先后搭建基于随机森林的基线模型 1.0 与基于 FastText 的基线模型 2.0，验证业务数据链路与推理效率；在此基础上引入 BERT 预训练模型开展迁移学习微调优化，显著提升短文本多类别分类的准确率与 F1 指标。
2. **深度学习模型轻量化与推理压缩技术**：

   - **模型量化（Quantization）**：掌握大模型权重与激活值的低比特量化原理与实操，对比量化前后模型体积、推理延迟与精度损耗。
   - **模型剪枝（Pruning）**：深入理解结构化与非结构化剪枝策略，完成特定网络模块剪枝、多参数模块剪枝及全局剪枝实操，有效削减冗余参数。
   - **知识蒸馏（Knowledge Distillation）**：掌握“教师模型（Teacher）—学生模型（Student）”软标签知识迁移原理，完成蒸馏模型搭建与性能对比验证，实现高精度与高推理吞吐的平衡。
3. **经典与前沿文献精读**：

   - **经典架构精读**：精读 Devlin et al. (2018) 《BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding》，从双向 Transformer 编码器结构、掩码语言模型（MLM）与下一句预测（NSP）预训练机制层面完成理论闭环。
   - **前沿文献精读**：精读 Lee et al. (2026) 《Visual RAG for Automated Question Answering over Large-Scale Bridge Inspection Reports》，掌握面向大规模图文混合工程报告的多模态视觉检索增强生成（Visual RAG）切分、跨模态检索与问答推理架构。

---

### 二、 下周学习计划

正式迈入 **大模型智能体开发（板块四）——RAG 检索增强生成与 LangGraph Agent**：

1. **RAG 核心架构与 LangChain 生态**：学习检索增强生成（RAG）底层原理与标准开发流程，掌握 LangChain 核心组件（Models、Prompts、Chains、Document Loaders 与 Text Splitters）及本地/云端大模型集成。
2. **向量数据库与检索增强进阶**：掌握 Embedding 文本向量化技术与主流向量数据库（Milvus、Chroma、Faiss）索引构建与相似度检索；深入学习文档智能切片（Chunking）、Query 改写、混合多路召回与重排模型（Reranker）优化策略。
3. **前沿文献精读**：精读 Lewis et al. (2020) 《Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks》，深入理解参数化记忆与非参数化外部向量知识库联合概率建模的理论基础。
