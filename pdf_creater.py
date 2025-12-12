from reportlab.pdfgen import canvas

# 创建测试PDF
def create_test_pdf(filename="test.pdf"):
    c = canvas.Canvas(filename)
    c.drawString(100, 750, "测试PDF文件 - LangChain文档加载测试")
    c.drawString(100, 730, "这是用于LangChain文档加载的测试文件")
    c.drawString(100, 710, "包含多行文本和简单格式")
    c.drawString(100, 690, "用于验证PDF加载器是否能正确处理")
    c.drawString(100, 670, "特殊字符：@#$%^&*()_+")
    c.drawString(100, 650, "多页测试：这是第一页")
    c.showPage()  # 新页面
    c.drawString(100, 750, "这是第二页")
    c.drawString(100, 730, "用于测试多页PDF加载")
    c.drawString(100, 710, "文档分割和元数据处理")
    c.save()
    print(f"已创建测试PDF: {filename}")

create_test_pdf()