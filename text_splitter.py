from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

#1: 加载PDF
pdf_path = './docs/xwz.pdf'
loader = PyPDFLoader(pdf_path)
docs = loader.load()

print(f"原始文档页数：{len(docs)}")

#2.创建文本分割器
#chunk_size: 每个文本块的最大 token 数（或字符数）
#chunk_overlap: 相邻块之间的重叠 token 数，防止语义断裂
#separators指定分隔符切分文本（尽量在语义边界处分割），每次超过chunk_size就用下一个分割符切割直到不超过
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,#每个片段的长度
    chunk_overlap = 50,#重叠，保持上下文连贯性
    separators=["\n\n", "\n", "。", "！", "？", " ", ""]
)

#3: 对文档进行切分
split_doc = text_splitter.split_documents(docs)

print(f"切分后的页数：{len(split_doc)}")
print("\n第一个切分片段预览:")
print(split_doc[0].page_content)
print("\n元数据：",split_doc[0].metadata)
for i,doc in enumerate(split_doc):
    print(f"第{i}页内容：")
    print(split_doc[i].page_content[:100])
    print('-'*50)
lengths = [len(doc.page_content) for doc in split_doc]
print("片段长度统计（前10个）:", lengths[:10])
print("平均长度:", sum(lengths) / len(lengths))