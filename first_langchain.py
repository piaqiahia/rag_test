from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate

# 初始化模型
llm = ChatOllama(model="qwen:0.5b", temperature=0.7)

# 构造 prompt
prompt = PromptTemplate.from_template("请用一句话解释什么是人工智能：")

# 构建 chain 并调用
chain = prompt | llm
response = chain.invoke({})

print("模型回答：", response.content)