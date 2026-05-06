import requests
import time
import json
import sys
from pyzotero import zotero

# 强制输出为 utf-8，避免 gbk 报错
sys.stdout.reconfigure(encoding='utf-8')

API_KEY = "O6zC4ciC6WO3kc1NWFgGwNhi"
USER_ID = "18990115"
COLLECTION_ID = "XEX35A2R"  # 文献综述分组

zot = zotero.Zotero(USER_ID, "user", API_KEY)

# 我们只关注这些领域的顶刊 (一区/二区常见期刊)
TOP_JOURNALS = [
    "building and environment",
    "applied energy",
    "energy",
    "energy and buildings",
    "renewable energy",
    "sustainable cities and society",
    "energy conversion and management",
    "ieee transactions",
    "journal of building engineering",
    "journal of cleaner production"
]

def is_top_journal(venue):
    if not venue:
        return False
    v = venue.lower()
    return any(j in v for j in TOP_JOURNALS)

print("正在获取你现有文献的 DOI...")
items = zot.collection_items(COLLECTION_ID)
existing_dois = set()
for item in items:
    doi = item['data'].get('DOI', '')
    if doi:
        existing_dois.add(doi.lower())

print(f"找到 {len(existing_dois)} 个现有文献的 DOI。")

if not existing_dois:
    print("没有找到带有 DOI 的文献，请确保文献条目包含 DOI。")
    sys.exit()

new_papers_to_add = []

print("\n开始通过 Semantic Scholar 获取参考文献...")
for doi in list(existing_dois)[:15]:  # 查询 15 篇文章的参考文献
    url = f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}?fields=references.title,references.authors,references.year,references.venue,references.externalIds"
    try:
        res = requests.get(url, timeout=15)
        if res.status_code == 200:
            data = res.json()
            refs = data.get('references') or []
            print(f"从文献 {doi} 中提取到 {len(refs)} 篇参考文献。")
            
            for ref in refs:
                venue = ref.get('venue', '')
                ref_doi = ref.get('externalIds', {}).get('DOI', '')
                title = ref.get('title', '')
                year = ref.get('year')
                
                # 过滤：有DOI，不在现有库中，年份较新(>=2018)，且是顶刊
                if ref_doi and ref_doi.lower() not in existing_dois:
                    if year and year >= 2018 and is_top_journal(venue):
                        new_papers_to_add.append({
                            'doi': ref_doi,
                            'title': title,
                            'venue': venue,
                            'year': year
                        })
        time.sleep(1) # 避免请求过快
    except Exception as e:
        print(f"查询 {doi} 失败: {e}")

# 去重
unique_papers = {p['doi'].lower(): p for p in new_papers_to_add}.values()
papers_list = list(unique_papers)

print(f"\n经过顶刊和年份(>=2018)过滤，筛选出 {len(papers_list)} 篇高质量参考文献。")

# 限制添加数量，比如一次最多加 20 篇
papers_to_add = papers_list[:20]
added_count = 0

print("开始将高质量文献导入 Zotero...")
for p in papers_to_add:
    try:
        # 使用 Crossref 获取准确元数据
        doi_url = f"https://api.crossref.org/works/{p['doi']}"
        doi_res = requests.get(doi_url, timeout=10)
        if doi_res.status_code != 200:
            continue
            
        item_info = doi_res.json()['message']
        template = zot.item_template('journalArticle')
        template['title'] = item_info.get('title', [p['title']])[0]
        template['DOI'] = p['doi']
        template['publicationTitle'] = item_info.get('container-title', [p['venue']])[0]
        
        creators = []
        for author in item_info.get('author', []):
            creators.append({
                'creatorType': 'author',
                'firstName': author.get('given', ''),
                'lastName': author.get('family', '')
            })
        template['creators'] = creators
        
        try:
            template['date'] = str(item_info['published-print']['date-parts'][0][0])
        except:
            template['date'] = str(p['year']) if p['year'] else ""

        resp = zot.create_items([template])
        if resp.get('successful'):
            item_key = list(resp['successful'].values())[0]['key']
            zot.addto_collection(COLLECTION_ID, zot.item(item_key))
            print(f"[+] 成功添加: {template['title'][:50]}... ({template['publicationTitle']})")
            added_count += 1
            existing_dois.add(p['doi'].lower())
        time.sleep(0.5)
    except Exception as e:
        print(f"[-] 添加失败 {p['doi']}: {str(e)[:50]}")

print(f"\n处理完成！成功扩展了 {added_count} 篇一区/二区高质量文献。")
