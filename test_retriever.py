from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import os
import json
import jieba

#加载向量数据库
persist_directory = './chroma_db'

local_model_path = "./moudle/Baai"
#初始化嵌入向量模型
embeddings = HuggingFaceEmbeddings(
    model_name = local_model_path,
    model_kwargs = {"device" : "cpu"},
    encode_kwargs = {"normalize_embeddings" : True}
)
#将嵌入向量模型导入chroma
vectorstore = Chroma(
    persist_directory = persist_directory,
    embedding_function = embeddings
)
retriever = vectorstore.as_retriever(
    search_type = "similarity",
    search_kwargs = {"k" : 3}
)
#读取测试问题
with open('./test_question.txt', 'r', encoding = "utf-8") as f:
    question = [i.strip() for i in f if i.strip()]

#测试每个问题
result = []
for i,question in enumerate(question):
    print("-" * 50)
    print(f"测试{i}/{len(question)}")
    #检索
    retrieved = retriever.invoke(question)
    #简单评估结果
    relevant = []
    for j,doc in enumerate(retrieved):
        #按 .split()按空格区分词语只要有词语在里面就返回，中文需要手动在词语中间加入空格
        words = jieba.lcut(question)
        keywords = [w for w in words if len(w) > 1 and not w.isspace()]
        matched_keywords = []
        for kw in keywords:
            if kw in doc.page_content:
                matched_keywords.append(kw)
        contains_keyword = len(matched_keywords) > 0

        relevant.append({
            "page" : doc.metadata.get("page", "N/A"),
            "content_preview" : doc.page_content[:150] + "..." if len(doc.page_content) > 150 else doc.page_content,
            "matched_keywords": matched_keywords,
            "contains_keyword" : contains_keyword
        })
        print(f"[{len(relevant)}] 页码: {doc.metadata.get('page', 'N/A')} | 匹配: {matched_keywords}")
    result.append({
        "quesion": question,
        "relevant": relevant,
        "overall_relevance": any(item["contains_keyword"] for item in relevant)  # 生成器表达式
    })  # all表示检查所有是否都为True

    print("检索结果：")
    for j, item in enumerate(relevant, 1):
        print(f"[{j}]页码：{item['page']} | 是否包含关键词：{item['contains_keyword']},具体有：{item['matched_keywords']}")
        print(f"    {item['content_preview']}")

with open("test_retriever_result.json", 'w', encoding = 'utf-8') as f:
    json.dump(result, f, ensure_ascii = False, indent = 2)
print("\n 测试完成！结果已保存到 'retrieval_test_report.json'")