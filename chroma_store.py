from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os

# === Step 1: 加载并切分文档（复用前两天代码）===
pdf_path = "xwz.pdf"
loader = PyPDFLoader(pdf_path)
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
split_docs = text_splitter.split_documents(docs)

print(f"共切分出 {len(split_docs)} 个文本片段")

# === Step 2: 初始化 Embedding 模型 ===
local_model_path = "./moudle/Baai"
embeddings = HuggingFaceEmbeddings(
    model_name=local_model_path,  # 关键：直接传本地路径
    model_kwargs={"device": "cpu"},  # 可选：指定 CPU/GPU
    encode_kwargs={"normalize_embeddings": True}#向量统一化
)

# === Step 3: 创建 Chroma 向量数据库（自动嵌入 + 存储）===
persist_directory = "./chroma_db"

vectorstore = Chroma.from_documents(
    documents=split_docs, #split_docs存入向量数据库
    embedding=embeddings, #在内部对每个document.page_content调用1次embedding接口生成固定维度向量
    persist_directory=persist_directory  # 持久化到本地
)

reloaded_vectorstore = Chroma(
    persist_directory=persist_directory,
    embedding_function=embeddings
)

test_embedding = embeddings.embed_query("你好，世界！")
print("嵌入向量维度:", len(test_embedding))
print("前5个值:", test_embedding[:5])
# 简单查询测试（不关心结果，只看是否报错）
#会将query转换成向量并在向量数据库中查找最相似的片段返回这些最相关的document对象
#这里的query可以是问题或关键词 k是返回多少个相似片段且这个方法不生成答案，只负责找出相关上下文
test_results = reloaded_vectorstore.similarity_search("示例查询", k=1)
print("🔍 测试查询成功！数据库可正常读取。")
if test_results:
    print("返回片段预览:", test_results[0].page_content[:200] + "...")