"""批量提取文献综述分组中所有论文的摘要和关键信息，写入一个汇总文件"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

from pyzotero import zotero

API_KEY = "O6zC4ciC6WO3kc1NWFgGwNhi"
USER_ID = "18990115"
COLLECTION_ID = "XEX35A2R"

zot = zotero.Zotero(USER_ID, "user", API_KEY)

# 获取分组下所有条目
items = zot.collection_items(COLLECTION_ID, limit=100)

papers = []
for item in items:
    d = item['data']
    if d.get('itemType') in ('journalArticle',):
        papers.append({
            'title': d.get('title', ''),
            'authors': ', '.join([
                f"{c.get('lastName','')}" for c in d.get('creators', [])
            ]),
            'year': d.get('date', '')[:4],
            'journal': d.get('publicationTitle', ''),
            'abstract': d.get('abstractNote', ''),
            'doi': d.get('DOI', ''),
        })

print(f"共找到 {len(papers)} 篇期刊文章")

with open("all_papers_summary.txt", "w", encoding="utf-8") as f:
    for i, p in enumerate(papers):
        f.write(f"{'='*80}\n")
        f.write(f"[{i+1}] {p['title']}\n")
        f.write(f"    Authors: {p['authors']}\n")
        f.write(f"    Year: {p['year']}\n")
        f.write(f"    Journal: {p['journal']}\n")
        f.write(f"    DOI: {p['doi']}\n")
        f.write(f"    Abstract: {p['abstract'][:600]}\n\n")

print("已保存到 all_papers_summary.txt")
