"""通过 Zotero 本地 API 读取 PDF 文件路径，然后直接从本地提取文本"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

import requests
import os
import json

# Zotero 7 本地 API 默认端口
LOCAL_API = "http://localhost:23119/api"

# 先测试本地 API 是否可用
try:
    r = requests.get(f"{LOCAL_API}/users/0/items?limit=1", timeout=5)
    print(f"本地 API 连接状态: {r.status_code}")
except:
    print("本地 API 无法连接！请确保：")
    print("1. Zotero 7 桌面端已打开")
    print("2. 编辑 > 首选项 > 高级 > 勾选'允许其他应用程序与 Zotero 通信'")
    sys.exit(1)

# 搜索三篇目标论文
target_keywords = [
    "shallow machine learning and deep learning",
    "short-term building cooling load prediction",
    "time-shifting correlation"
]

output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_texts")
os.makedirs(output_dir, exist_ok=True)

# 获取所有条目
r = requests.get(f"{LOCAL_API}/users/0/items?limit=100", timeout=10)
all_items = r.json()

found = []
for item in all_items:
    data = item.get('data', {})
    title = data.get('title', '')
    for kw in target_keywords:
        if kw.lower() in title.lower():
            found.append(item)
            print(f"找到: {title}")
            break

print(f"\n共找到 {len(found)} 篇目标论文\n")

# 对每篇找到的论文，获取其 PDF 附件
for item in found:
    title = item['data'].get('title', '')
    key = item['key']
    
    # 获取子条目
    r2 = requests.get(f"{LOCAL_API}/users/0/items/{key}/children", timeout=10)
    children = r2.json()
    
    for child in children:
        cdata = child.get('data', {})
        if cdata.get('contentType') == 'application/pdf':
            # 获取文件路径
            path = cdata.get('path', '')
            filename = cdata.get('filename', '')
            print(f"  PDF 附件: {filename}")
            print(f"  路径: {path}")
            
            # Zotero 7 存储路径通常在 storage 目录下
            # 尝试直接读取
            if path and os.path.exists(path):
                pdf_path = path
            else:
                # Zotero 数据目录下的 storage
                child_key = child['key']
                possible_paths = [
                    os.path.join(os.environ.get('USERPROFILE', ''), 'Zotero', 'storage', child_key, filename),
                    os.path.join(os.environ.get('APPDATA', ''), 'Zotero', 'storage', child_key, filename),
                    os.path.join('C:\\Users\\Lenovo\\Zotero\\storage', child_key, filename),
                ]
                pdf_path = None
                for p in possible_paths:
                    if os.path.exists(p):
                        pdf_path = p
                        break
            
            if pdf_path and os.path.exists(pdf_path):
                print(f"  找到本地文件: {pdf_path}")
                try:
                    import pymupdf
                    doc = pymupdf.open(pdf_path)
                    full_text = ""
                    for page in doc:
                        full_text += page.get_text()
                    doc.close()
                    
                    safe_title = "".join(c if c.isalnum() or c in (' ', '-', '_') else '_' for c in title[:60])
                    txt_path = os.path.join(output_dir, f"{safe_title}.txt")
                    with open(txt_path, 'w', encoding='utf-8') as f:
                        f.write(full_text)
                    print(f"  文本已提取: {txt_path} ({len(full_text)} 字符)\n")
                except Exception as e:
                    print(f"  提取文本失败: {e}\n")
            else:
                print(f"  本地文件未找到，尝试过的路径:")
                for p in possible_paths:
                    print(f"    {p} (存在: {os.path.exists(p)})")
                print()
