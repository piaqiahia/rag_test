from langchain_community.document_loaders import PyPDFLoader

#pdf路径
pdf_path = "./docs/xwz.pdf"
#PDF加载器
loader = PyPDFLoader(pdf_path)
#加载文档
docs = loader.load()
#打印加载结果
print(f"成功加载 {len(docs)} 个文档片段")
print("\n文档内容预览:")
print(docs[0].page_content[:500] + "...\n")  # 打印前500个字符
#打印文档元数据
print("文档元数据:")
print(docs[0].metadata)

for i,doc in enumerate(docs):
    print(f"第{i+1}页内容（前100字符：)")
    print(doc.page_content[:100])
    print("-" * 50)