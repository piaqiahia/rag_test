from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import os

#加载数据库
persist_directory = "./chroma_db"
#选择本地模型
local_model_path = "./moudle/Baai"
#初始化embeddings
embeddings = HuggingFaceEmbeddings(
    model_name=local_model_path,  # 关键：直接传本地路径
    model_kwargs={"device": "cpu"},  # 可选：指定 CPU/GPU
    encode_kwargs={"normalize_embeddings": True}#向量统一化
)
#重载向量数据库
vectorstore = Chroma(
    persist_directory = persist_directory,
    embedding_function = embeddings#放入embedings模型 后续新增文档的格式依据
)
#为vectorstore创建Retriever
retriever = vectorstore.as_retriever(
    search_type = "similarity",
    search_kwargs = {"k" : 3}
)
#模拟用户提问并检索
def ask_question(question : str):
    print(f"用户提问：{question}\n")
    docs = retriever.invoke(question, k = 3)
    for i,doc in enumerate(docs):
        print(f"[参考答案：{i+1}(页码：{doc.metadata.get('page', '?')})")
        print(f"{doc.page_content[:250]}...\n")
    return docs

if __name__ == '__main__':
    ask_question("小王子说了什么")