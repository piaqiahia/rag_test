import chromadb
from chromadb.utils import embedding_functions
import os

# 配置路径（必须和你存 Chroma 时一致）
persist_directory = "./chroma_db"
collection_name = "langchain"  # LangChain 默认 collection 名

# 初始化客户端（持久化模式）
client = chromadb.PersistentClient(path=persist_directory)

# 获取集合（注意：不要重新指定 embedding function，否则可能报错）
collection = client.get_collection(name=collection_name)

# 获取所有数据
all_data = collection.get()

# 解析结果
ids = all_data['ids']
documents = all_data['documents']
metadatas = all_data['metadatas']

print(f"✅ 共找到 {len(ids)} 个文档片段\n")

for i in range(len(ids)):
    print(f"--- 文档 {i+1} (ID: {ids[i]}) ---")
    print(f"来源页码: {metadatas[i].get('page', 'N/A')}")
    print(f"内容预览: {documents[i][:500]}...")
    print()