"""从 Zotero 提取三篇关键论文的 PDF 全文，重点关注 Literature Review / Introduction 部分"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

from pyzotero import zotero
import os
import tempfile

API_KEY = "O6zC4ciC6WO3kc1NWFgGwNhi"
USER_ID = "18990115"

zot = zotero.Zotero(USER_ID, "user", API_KEY)

# 三篇目标论文的关键词
target_titles = [
    "Building thermal load prediction through shallow machine learning and deep learning",
    "A short-term building cooling load prediction method using deep learning algorithms",
    "Building thermal load prediction using deep learning method considering time-shifting correlation"
]

COLLECTION_ID = "XEX35A2R"
items = zot.collection_items(COLLECTION_ID, limit=50)

# 找到这三篇论文
found_items = []
for item in items:
    title = item['data'].get('title', '')
    for target in target_titles:
        if target.lower()[:40] in title.lower():
            found_items.append(item)
            print(f"找到: {title}")
            break

print(f"\n共找到 {len(found_items)} 篇目标论文")

# 提取每篇的 PDF 附件并读取全文
output_dir = os.path.join(os.path.dirname(__file__), "paper_texts")
os.makedirs(output_dir, exist_ok=True)

for item in found_items:
    title = item['data'].get('title', '未知')
    key = item['key']
    
    # 获取子条目（附件）
    children = zot.children(key)
    pdf_child = None
    for child in children:
        if child['data'].get('contentType') == 'application/pdf':
            pdf_child = child
            break
    
    if not pdf_child:
        print(f"[!] '{title[:50]}' 没有 PDF 附件")
        continue
    
    pdf_key = pdf_child['key']
    safe_title = "".join(c if c.isalnum() or c in (' ', '-', '_') else '_' for c in title[:60])
    pdf_path = os.path.join(output_dir, f"{safe_title}.pdf")
    
    # 下载 PDF
    try:
        pdf_content = zot.file(pdf_key)
        with open(pdf_path, 'wb') as f:
            f.write(pdf_content)
        print(f"[OK] 已下载: {pdf_path}")
        
        # 用 pymupdf 提取文本
        import pymupdf
        doc = pymupdf.open(pdf_path)
        full_text = ""
        for page in doc:
            full_text += page.get_text()
        doc.close()
        
        # 保存提取的文本
        txt_path = os.path.join(output_dir, f"{safe_title}.txt")
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(full_text)
        print(f"[OK] 文本已提取: {txt_path} ({len(full_text)} 字符)")
        
    except Exception as e:
        print(f"[!] 处理 '{title[:50]}' 失败: {e}")
