"""认真读取每篇论文的全文，重点关注 Conclusion / Results 部分，提取核心方法、关键数据和结论"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

import os
import re
import requests
from pyzotero import zotero
import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side

API_KEY = "O6zC4ciC6WO3kc1NWFgGwNhi"
USER_ID = "18990115"
COLLECTION_ID = "XEX35A2R"
LOCAL_API = "http://localhost:23119/api"

zot = zotero.Zotero(USER_ID, "user", API_KEY)
items = zot.collection_items(COLLECTION_ID, limit=100)

papers = []
for item in items:
    d = item['data']
    if d.get('itemType') == 'journalArticle':
        papers.append({
            'key': item['key'],
            'title': d.get('title', ''),
            'authors': ', '.join([c.get('lastName', '') for c in d.get('creators', [])]),
            'year': d.get('date', '')[:4],
            'journal': d.get('publicationTitle', ''),
            'abstract': d.get('abstractNote', ''),
            'doi': d.get('DOI', ''),
        })

print(f"共 {len(papers)} 篇论文\n")


def get_full_text(item_key):
    """通过本地API获取PDF全文"""
    try:
        r = requests.get(f"{LOCAL_API}/users/0/items/{item_key}/children", timeout=10)
        children = r.json()
        for child in children:
            cdata = child.get('data', {})
            if cdata.get('contentType') == 'application/pdf':
                child_key = child['key']
                filename = cdata.get('filename', '')
                pdf_path = os.path.join('C:\\Users\\Lenovo\\Zotero\\storage', child_key, filename)
                if os.path.exists(pdf_path):
                    import pymupdf
                    doc = pymupdf.open(pdf_path)
                    text = ""
                    for page in doc:
                        text += page.get_text()
                    doc.close()
                    return text
    except:
        pass
    return None


def extract_section(text, section_name, max_len=3000):
    """提取特定章节的内容"""
    patterns = [
        rf'(?:^|\n)\s*\d*\.?\s*{section_name}s?\s*\n',  # "5. Conclusions\n"
        rf'(?:^|\n)\s*{section_name}s?\s*\n',             # "Conclusions\n"
        rf'(?:^|\n)\s*\d+\.\s*{section_name}',            # "5. Conclusion"
    ]
    
    for pat in patterns:
        match = re.search(pat, text, re.IGNORECASE | re.MULTILINE)
        if match:
            start = match.start()
            # 找到下一个主要章节的开头作为结束
            remaining = text[start + len(match.group()):]
            # 找"References"或"Acknowledgment"或下一个编号章节
            end_patterns = [
                r'\n\s*(?:References|Acknowledgment|Declaration|CRediT|Appendix)',
                r'\n\s*\d+\.\s+[A-Z]',  # 下一个编号章节
            ]
            end_pos = len(remaining)
            for ep in end_patterns:
                em = re.search(ep, remaining)
                if em:
                    end_pos = min(end_pos, em.start())
            
            section_text = remaining[:end_pos].strip()
            # 清理
            section_text = re.sub(r'\s+', ' ', section_text)
            return section_text[:max_len]
    return None


def extract_detailed_info(full_text, abstract, title):
    """从论文全文中仔细提取详细信息"""
    result = {
        'methods_detail': '',
        'key_metrics': '',
        'conclusion_summary': '',
        'limitations': '',
    }
    
    if not full_text:
        # 没有PDF，只能用摘要
        if abstract:
            result['conclusion_summary'] = f"[仅有摘要] {abstract[:400]}"
            # 从摘要推断方法
            methods = infer_methods(title + ' ' + abstract)
            result['methods_detail'] = methods
        return result
    
    # 1. 提取结论部分
    conclusion = extract_section(full_text, 'Conclusion')
    if not conclusion:
        conclusion = extract_section(full_text, 'Concluding')
    if not conclusion:
        conclusion = extract_section(full_text, 'Summary')
    
    if conclusion:
        result['conclusion_summary'] = conclusion[:1200]
    elif abstract:
        result['conclusion_summary'] = f"[未找到结论章节] {abstract[:400]}"
    
    # 2. 提取结果/讨论部分的关键数据
    results_section = extract_section(full_text, 'Result')
    discussion = extract_section(full_text, 'Discussion')
    
    # 3. 提取所有具体的性能指标
    search_text = (conclusion or '') + ' ' + (results_section or '') + ' ' + (discussion or '')
    
    metric_entries = []
    # RMSE
    for m in re.finditer(r'RMSE\s*(?:of|=|is|was|:|\()?\s*([\d.]+)\s*(%|kW|W|°C|℃)?', search_text, re.IGNORECASE):
        metric_entries.append(f"RMSE={m.group(1)}{m.group(2) or ''}")
    # MAE
    for m in re.finditer(r'MAE\s*(?:of|=|is|was|:|\()?\s*([\d.]+)\s*(%|kW|W|°C|℃)?', search_text, re.IGNORECASE):
        metric_entries.append(f"MAE={m.group(1)}{m.group(2) or ''}")
    # MAPE
    for m in re.finditer(r'MAPE\s*(?:of|=|is|was|:|\()?\s*([\d.]+)\s*%?', search_text, re.IGNORECASE):
        metric_entries.append(f"MAPE={m.group(1)}%")
    # R2
    for m in re.finditer(r'(?:R2|R²|R\s*2)\s*(?:of|=|is|was|:|\()?\s*(0\.\d+)', search_text):
        metric_entries.append(f"R²={m.group(1)}")
    # CV-RMSE
    for m in re.finditer(r'CV[\s-]*RMSE\s*(?:of|=|is|was|:|\()?\s*([\d.]+)\s*%?', search_text, re.IGNORECASE):
        metric_entries.append(f"CV-RMSE={m.group(1)}%")
    # 百分比改进
    for m in re.finditer(r'(?:improve|reduc|decreas|lower)\w*\s+(?:by|of)\s+([\d.]+)\s*%', search_text, re.IGNORECASE):
        metric_entries.append(f"改进{m.group(1)}%")
    
    # 去重并限制数量
    seen = set()
    unique_metrics = []
    for entry in metric_entries:
        if entry not in seen:
            seen.add(entry)
            unique_metrics.append(entry)
    result['key_metrics'] = '; '.join(unique_metrics[:10])
    
    # 4. 提取方法
    result['methods_detail'] = infer_methods(full_text[:5000])
    
    # 5. 提取局限性和展望
    lim = extract_section(full_text, 'Limitation')
    future = extract_section(full_text, 'Future')
    if lim:
        result['limitations'] = lim[:500]
    elif future:
        result['limitations'] = future[:500]
    else:
        # 从结论末尾找
        if conclusion:
            future_match = re.search(r'(?:future|further|limitation|however|nonetheless)', conclusion, re.IGNORECASE)
            if future_match:
                result['limitations'] = conclusion[future_match.start():][:500]
    
    return result


def infer_methods(text):
    """从文本推断使用的方法"""
    kw_list = [
        ('CNN-LSTM', r'CNN[\s-]*LSTM'),
        ('CNN-GRU', r'CNN[\s-]*GRU'),
        ('LSTM-GRU', r'LSTM[\s-]*GRU'),
        ('Bi-LSTM', r'Bi[\s-]*LSTM|bidirectional\s+LSTM'),
        ('Bi-GRU', r'Bi[\s-]*GRU|bidirectional\s+GRU'),
        ('LSTM', r'\bLSTM\b'),
        ('GRU', r'\bGRU\b'),
        ('CNN', r'\bCNN\b|convolutional neural'),
        ('RNN', r'\bRNN\b|recurrent neural'),
        ('Transformer', r'\btransformer\b'),
        ('Attention', r'\battention\s+mechanism'),
        ('XGBoost', r'\bXGBoost\b|\bXGB\b'),
        ('LightGBM', r'\bLightGBM\b|\bLGBM\b'),
        ('CatBoost', r'\bCatBoost\b'),
        ('GBDT', r'\bGBDT\b|gradient\s+boosting\s+decision\s+tree'),
        ('Random Forest', r'\brandom\s+forest\b|\bRF\b'),
        ('SVR', r'\bSVR\b|support\s+vector\s+regression'),
        ('SVM', r'\bSVM\b|support\s+vector\s+machine'),
        ('ANN', r'\bANN\b|artificial\s+neural\s+network'),
        ('MLP', r'\bMLP\b|multilayer\s+perceptron'),
        ('ELM', r'\bELM\b|extreme\s+learning\s+machine'),
        ('TabNet', r'\bTabNet\b'),
        ('ARIMA', r'\bARIMA\b'),
        ('Encoder-Decoder', r'encoder[\s-]*decoder'),
    ]
    
    found = []
    for name, pattern in kw_list:
        if re.search(pattern, text, re.IGNORECASE):
            found.append(name)
    return ', '.join(found) if found else 'N/A'


# ===== 主处理流程 =====
results = []
for i, paper in enumerate(papers):
    print(f"[{i+1}/{len(papers)}] 仔细阅读: {paper['title'][:55]}...")
    
    full_text = get_full_text(paper['key'])
    if full_text:
        print(f"  -> PDF全文 {len(full_text)} 字符, 正在提取结论...")
    else:
        print(f"  -> 无本地PDF, 使用摘要")
    
    info = extract_detailed_info(full_text, paper['abstract'], paper['title'])
    
    results.append({
        '序号': i + 1,
        '标题': paper['title'],
        '作者': paper['authors'],
        '年份': paper['year'],
        '期刊': paper['journal'],
        'DOI': paper['doi'],
        '使用方法': info['methods_detail'],
        '核心指标数据': info['key_metrics'],
        '核心观点与实验结论': info['conclusion_summary'],
        '不足与展望': info['limitations'],
    })

# ===== 生成 Excel =====
wb = openpyxl.Workbook()
ws = wb.active
ws.title = "文献综述详细汇总"

headers = ['序号', '标题', '作者', '年份', '期刊', 'DOI', '使用方法', '核心指标数据', '核心观点与实验结论', '不足与展望']
header_fill = PatternFill(start_color="2F5496", end_color="2F5496", fill_type="solid")
header_font = Font(color="FFFFFF", bold=True, size=11, name='Microsoft YaHei')
data_font = Font(size=10, name='Microsoft YaHei')
thin_border = Border(
    left=Side(style='thin'), right=Side(style='thin'),
    top=Side(style='thin'), bottom=Side(style='thin')
)

for col, h in enumerate(headers, 1):
    cell = ws.cell(row=1, column=col, value=h)
    cell.fill = header_fill
    cell.font = header_font
    cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    cell.border = thin_border

for row_idx, r in enumerate(results, 2):
    for col_idx, key in enumerate(headers, 1):
        cell = ws.cell(row=row_idx, column=col_idx, value=r.get(key, ''))
        cell.font = data_font
        cell.alignment = Alignment(vertical='top', wrap_text=True)
        cell.border = thin_border
    # 给有PDF全文的行加浅绿色背景
    if not str(r.get('核心观点与实验结论', '')).startswith('[仅有摘要]') and not str(r.get('核心观点与实验结论', '')).startswith('[未找到'):
        for col_idx in range(1, len(headers) + 1):
            ws.cell(row=row_idx, column=col_idx).fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")

col_widths = [5, 55, 18, 6, 28, 28, 30, 35, 80, 50]
for i, w in enumerate(col_widths, 1):
    ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = w

ws.freeze_panes = 'A2'
ws.auto_filter.ref = ws.dimensions

output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "literature_detailed.xlsx")
wb.save(output_path)
print(f"\n完成! Excel已保存: {output_path}")
print(f"总计: {len(results)} 篇")
has_pdf = sum(1 for r in results if not str(r.get('核心观点与实验结论', '')).startswith('[仅有摘要]') and not str(r.get('核心观点与实验结论', '')).startswith('[未找到'))
print(f"有PDF全文提取的: {has_pdf} 篇 (浅绿色背景)")
print(f"仅有摘要的: {len(results) - has_pdf} 篇 (白色背景)")
