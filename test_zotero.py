"""测试 Zotero API 连接"""
from pyzotero import zotero

API_KEY = "O6zC4ciC6WO3kc1NWFgGwNhi"
USER_ID = "18990115"

try:
    zot = zotero.Zotero(USER_ID, "user", API_KEY)
    num = zot.num_items()
    print(f"连接成功! 你的 Zotero 文献库共有 {num} 篇文献")
    
    items = zot.top(limit=10)
    print("\n--- 最新 10 篇文献 ---")
    for i, item in enumerate(items):
        title = item["data"].get("title", "无标题")
        item_type = item["data"].get("itemType", "")
        creators = item["data"].get("creators", [])
        author = creators[0].get("lastName", "") if creators else ""
        year = item["data"].get("date", "")[:4]
        print(f"  {i+1}. [{item_type}] {title} - {author} ({year})")
    
    # 检查是否有 PDF 附件
    print("\n--- 检查 PDF 附件 ---")
    for item in items[:3]:
        key = item["key"]
        children = zot.children(key)
        pdfs = [c for c in children if c["data"].get("contentType") == "application/pdf"]
        if pdfs:
            print(f"  '{item['data'].get('title', '')[:50]}' 有 {len(pdfs)} 个 PDF")
        else:
            print(f"  '{item['data'].get('title', '')[:50]}' 无 PDF 附件")
            
except Exception as e:
    print(f"连接失败: {e}")
