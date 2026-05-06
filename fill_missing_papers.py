"""补充没有PDF的论文的信息，通过Semantic Scholar API获取摘要"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import openpyxl
import requests
import re
import time

wb = openpyxl.load_workbook('literature_summary.xlsx')
ws = wb.active

def search_paper_info(title, doi):
    """通过Semantic Scholar获取论文详细信息"""
    try:
        if doi:
            url = f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}?fields=abstract,tldr"
        else:
            url = f"https://api.semanticscholar.org/graph/v1/paper/search?query={requests.utils.quote(title[:80])}&limit=1&fields=abstract,tldr"
        
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            data = r.json()
            if 'data' in data and data['data']:
                data = data['data'][0]
            abstract = data.get('abstract', '')
            tldr = data.get('tldr', {})
            tldr_text = tldr.get('text', '') if tldr else ''
            return abstract, tldr_text
    except:
        pass
    return '', ''

# 需要从关键词推断方法
def infer_methods(title, abstract):
    method_keywords = [
        'LSTM', 'GRU', 'CNN', 'Bi-LSTM', 'Bi-GRU', 'RNN',
        'XGBoost', 'LightGBM', 'CatBoost', 'GBDT', 'Random Forest',
        'SVR', 'SVM', 'ANN', 'MLP', 'ELM', 'TabNet',
        'Transformer', 'attention', 'encoder-decoder',
        'CNN-LSTM', 'CNN-GRU', 'LSTM-GRU',
        'Bayesian', 'stacking', 'ensemble',
        'PCA', 'wavelet', 'ARIMA', 'regression',
    ]
    text = (title + ' ' + abstract).lower()
    found = []
    for kw in method_keywords:
        if kw.lower() in text:
            found.append(kw)
    return ', '.join(found) if found else 'N/A'

updated = 0
for row in range(2, ws.max_row + 1):
    methods = ws.cell(row, 7).value
    title = ws.cell(row, 2).value or ''
    doi = ws.cell(row, 6).value or ''
    
    # 只补充缺失数据的行
    if not methods or str(methods) == 'None' or str(methods) == 'N/A':
        print(f"补充 [{row-1}] {title[:50]}...")
        abstract, tldr = search_paper_info(title, doi)
        
        if abstract or tldr:
            inferred_methods = infer_methods(title, abstract)
            ws.cell(row, 7).value = inferred_methods
            
            summary = tldr if tldr else abstract[:500]
            ws.cell(row, 9).value = summary
            
            # 提取指标
            metric_patterns = [
                r'(?:RMSE|rmse)\s*(?:of|=|is|was|:)?\s*([\d.]+)',
                r'(?:MAE|mae)\s*(?:of|=|is|was|:)?\s*([\d.]+)',
                r'(?:MAPE|mape)\s*(?:of|=|is|was|:)?\s*([\d.]+)',
                r'(?:R2|R²)\s*(?:of|=|is|was|:)?\s*([\d.]+)',
                r'([\d.]+)\s*%\s*(?:accuracy|error|reduction|improvement)',
            ]
            metrics_found = []
            search_text = abstract + ' ' + tldr
            for pattern in metric_patterns:
                matches = re.findall(pattern, search_text, re.IGNORECASE)
                metrics_found.extend(matches[:2])
            if metrics_found:
                ws.cell(row, 8).value = '; '.join(metrics_found[:6])
            
            updated += 1
        
        time.sleep(1)

wb.save('literature_summary.xlsx')
print(f"\n补充完成! 更新了 {updated} 篇论文的信息。")
