# 📘 企业知识库问答系统（RAG）

> 基于 **LangChain 1.1+** + Chroma + LCEL 构建的本地检索增强生成（RAG）系统，支持从 PDF 自动构建可问答的知识库。

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)]()
[![LangChain](https://img.shields.io/badge/LangChain-v1.1.3-green)]()
[![Chroma](https://img.shields.io/badge/VectorDB-Chroma-orange)]()

---

## ✨ 项目亮点

- **全链路 RAG 实现**：PDF 加载 → 智能切分 → 向量化存储 → 语义检索 → LLM 生成答案  
- **零 API Key 依赖**：默认使用开源嵌入模型（`bge-small-zh-v1.5`）+ Ollama 本地大模型  
- **基于 LCEL（LangChain Expression Language）**：采用 LangChain 1.x 官方推荐的声明式链构建方式，支持流式输出、异步、可观测性  
- **严格遵循 LangChain 1.1+ 最佳实践**：使用 `langchain-community` 加载器、`langchain-chroma` 集成  
- **可复现 & 面试友好**：完整依赖锁定、模块化设计、含效果验证报告  

---

## 🛠 技术栈

| 组件 | 版本/选型                                                  |
|------|--------------------------------------------------------|
| Python | 3.11+                                                  |
| LangChain | `1.1.3`（含 `langchain-core`, `langchain-community`）     |
| 向量数据库 | Chroma (`1.3.5`)                                       |
| 文本嵌入 | `sentence-transformers/bge-small-zh-v1.5`（HuggingFace） |
| 大语言模型 | Ollama (Qwen:0.5b) / OpenAI / 通义千问（可插拔）                |
| 文档加载 | `PyPDFLoader`（来自 `langchain-community`）                |
| 编程范式 | LCEL（Runnable 链式组合）                                    |

---

## 🚀 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 准备文档
将你的 PDF 放入 `docs/` 目录（默认使用 `docs/example.pdf`）

### 3. 构建向量知识库
```bash
python create_vectorstore.py
```
> ⏱ 首次运行会自动下载 embedding 模型（约 500MB）

### 4. 启动问答交互
```bash
python rag_qa.py
```

### 示例输出
```text
❓ 问题: 项目的主要目标是什么？
🤖 回答: 本文档旨在设计一个基于AI的智能知识管理系统，以提高企业内部知识检索效率...
```

---

## 🔧 LLM 后端切换（LangChain 1.1 兼容）

LangChain 1.1 使用统一的 `ChatModel` 接口，只需替换 `llm` 实例：

### ✅ 方案 1：Ollama（本地，推荐）
```python
from langchain_ollama import ChatOllama
llm = ChatOllama(model="qwen:0.5b", temperature=0)
```

### ✅ 方案 2：OpenAI
```python
from langchain_openai import ChatOpenAI
os.environ["OPENAI_API_KEY"] = "your-key"
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
```

### ✅ 方案 3：通义千问（DashScope）
```python
from langchain_community.chat_models import ChatTongyi
os.environ["DASHSCOPE_API_KEY"] = "your-key"
llm = ChatTongyi(model="qwen-plus", temperature=0)
```

> 💡 **LCEL 链逻辑完全不变**，仅需更换 `llm` 对象！

---

## 🧪 效果验证

运行测试脚本评估检索质量：
```bash
python test_retrieval.py
```

结果保存为：
```
retrieval_test_report.json  # 包含问题、召回片段、关键词匹配分析
```
> ✅ 所有组件均通过 **LangChain 1.1.3 官方生态**集成，无废弃 API。