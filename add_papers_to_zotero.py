import requests
from pyzotero import zotero

API_KEY = "O6zC4ciC6WO3kc1NWFgGwNhi"
USER_ID = "18990115"
COLLECTION_ID = "XEX35A2R"  # 文献综述分组

zot = zotero.Zotero(USER_ID, "user", API_KEY)

queries = [
    "building heating load prediction deep learning tree model",
    "air source heat pump residential energy consumption prediction",
    "multi-step time series forecasting building energy"
]

dois_to_add = []

for q in queries:
    url = f"https://api.crossref.org/works?query={requests.utils.quote(q)}&select=DOI,title,abstract&rows=3&sort=relevance"
    try:
        res = requests.get(url, timeout=10)
        data = res.json()
        for item in data['message']['items']:
            doi = item.get('DOI')
            title = item.get('title', [''])[0]
            if doi and title:
                dois_to_add.append((doi, title))
    except Exception as e:
        print(f"Error querying {q}: {e}")

# 去重
dois_to_add = list(set(dois_to_add))
print(f"找到 {len(dois_to_add)} 篇相关文献的 DOI。准备添加到 Zotero...")

added_count = 0
for doi, title in dois_to_add[:5]: # 只添加前5篇最相关的
    try:
        # 使用 pyzotero 根据 DOI 抓取元数据
        template = zot.item_template('journalArticle')
        # 获取DOI信息
        doi_url = f"https://api.crossref.org/works/{doi}"
        doi_res = requests.get(doi_url, timeout=10).json()
        item_info = doi_res['message']
        
        template['title'] = item_info.get('title', [''])[0]
        template['DOI'] = doi
        
        # 添加作者
        creators = []
        for author in item_info.get('author', []):
            creators.append({
                'creatorType': 'author',
                'firstName': author.get('given', ''),
                'lastName': author.get('family', '')
            })
        template['creators'] = creators
        
        # 添加出版年
        try:
            template['date'] = str(item_info['published-print']['date-parts'][0][0])
        except:
            pass
            
        template['publicationTitle'] = item_info.get('container-title', [''])[0]
        
        # 创建条目
        resp = zot.create_items([template])
        if resp.get('successful'):
            item_key = list(resp['successful'].values())[0]['key']
            # 将条目移动到"文献综述"集合
            zot.addto_collection(COLLECTION_ID, zot.item(item_key))
            print(f"✅ 成功添加并移动到分组: {template['title']}")
            added_count += 1
    except Exception as e:
        print(f"❌ 添加失败 DOI={doi}: {e}")

print(f"处理完成，共添加了 {added_count} 篇文献。")
