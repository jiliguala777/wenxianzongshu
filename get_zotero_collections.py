from pyzotero import zotero

API_KEY = "O6zC4ciC6WO3kc1NWFgGwNhi"
USER_ID = "18990115"

zot = zotero.Zotero(USER_ID, "user", API_KEY)

collections = zot.collections()
target_collection_id = None

import sys

with open("zotero_output.txt", "w", encoding="utf-8") as f:
    f.write("=== 你的所有分组 ===\n")
    for c in collections:
        name = c['data']['name']
        f.write(f"- {name} (ID: {c['key']})\n")
        if "文献综述" in name or "综述" in name:
            target_collection_id = c['key']

    if target_collection_id:
        f.write(f"\n=== 找到目标分组！ID: {target_collection_id} ===\n")
        items = zot.collection_items(target_collection_id, limit=20)
        f.write("--- 该分组下的文献 ---\n")
        for i, item in enumerate(items):
            data = item['data']
            if 'title' in data:
                title = data.get('title', '无标题')
                item_type = data.get('itemType', '')
                creators = data.get('creators', [])
                author = creators[0].get('lastName', '') if creators else ''
                year = data.get('date', '')[:4]
                abstract = data.get('abstractNote', '')[:300] + "..." if data.get('abstractNote') else "无摘要"
                f.write(f"\n{i+1}. [{item_type}] {title} - {author} ({year})\n")
                f.write(f"   摘要摘录: {abstract}\n")
    else:
        f.write("\n没有找到名字包含'文献综述'或'综述'的分组。\n")

