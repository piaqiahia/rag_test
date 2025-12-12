from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from operator import itemgetter

vectorstore = Chroma(
    persist_directory = './chroma_db',
    embedding_function = HuggingFaceEmbeddings(
        model_name = './moudle/Baai',
        model_kwargs = {"device" : "cpu"},
        encode_kwargs = {"normalize_embeddings" : True}
    )
)

retriever = vectorstore.as_retriever(search_kwargs = {"k" : 3})

llm = ChatOllama(model = "qwen:0.5b", temperature = 0.7)

prompt = PromptTemplate.from_template(
"""使用以下上下文回答问题。如果不知道，请说“根据提供的资料无法回答”。

上下文:
{context}

问题:
{question}

答案:"""
)
#构建 RAG 链（LCEL 风格）
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

'''
rag_chain参数详情：
RunnablePassthrough() → 把原始问题原样传下去
先用 retriever 根据问题查向量库，得到文档列表（List[Document]）
再用 format_docs 函数把文档列表转成一个字符串（拼接所有 .page_content）
llm将提示文本发送给大模型（如 GPT-3.5），获得模型的响应（通常是 AIMessage 对象）。
StrOutputParser()从 LLM 的响应中提取纯文本字符串（去掉元数据、消息类型等），最终输出一个干净的 str。
'''
rag_chain = (
    {
        "context": itemgetter("question") | retriever | format_docs,
        "question": itemgetter("question")
    }
    | prompt
    | llm
    | StrOutputParser()
)#

if __name__ == "__main__":
    questions = [
        "这份文档的主人公是谁？",
        "这份文档的主人公为什么离开他的星球？",
        "这份文档的主人公在哪遇到了飞行员？"
    ]

    for q in questions:
        print(f"\n问题: {q}")
        res = rag_chain.invoke({"question": q})
        print(f"回答:{res}")
        print("\n" + "=" * 60)