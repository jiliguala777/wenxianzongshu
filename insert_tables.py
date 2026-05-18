# -*- coding: utf-8 -*-
"""
在论文.docx 的"模型建立"章节（段落 index 53）之后插入两个参数表格。
"""
import copy
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml

INPUT_PATH = r'e:\VScode Projects\codes\wenxianzongshu\论文.docx'
OUTPUT_PATH = r'e:\VScode Projects\codes\wenxianzongshu\论文.docx'

def set_cell_shading(cell, color_hex):
    """设置单元格底色"""
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)

def set_cell_text(cell, text, bold=False, font_size=Pt(10), font_name='宋体', alignment=WD_ALIGN_PARAGRAPH.CENTER):
    """设置单元格文本和格式"""
    cell.text = ''
    p = cell.paragraphs[0]
    p.alignment = alignment
    run = p.add_run(text)
    run.font.size = font_size
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn('w:eastAsia'), font_name)
    run.font.bold = bold
    # 段落间距设为 0
    pf = p.paragraph_format
    pf.space_before = Pt(1)
    pf.space_after = Pt(1)
    pf.line_spacing = Pt(14)

def set_table_borders(table):
    """给表格设置三线表样式（上粗线+表头底线+底部粗线）"""
    tbl = table._tbl
    tblPr = tbl.tblPr if tbl.tblPr is not None else parse_xml(f'<w:tblPr {nsdecls("w")}/>')
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '  <w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)

def create_table1(doc, insert_after_element):
    """表1：深度学习模型参数配置"""
    # 先插入表格标题
    caption = doc.add_paragraph()
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = caption.add_run('表 1  深度学习模型参数配置')
    run.font.size = Pt(10)
    run.font.name = '宋体'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    run.font.bold = True
    # 移动到指定位置
    insert_after_element.addnext(caption._element)

    # 表格数据
    headers = ['参数', 'CNN-LSTM', 'CNN-GRU', 'LSTM-GRU']
    rows_data = [
        ['网络层结构', 'Conv1D→MaxPool→\nBiLSTM→Dense', 'Conv1D×3→MaxPool→\nGRU→Dense', 'BiLSTM→GRU→Dense'],
        ['卷积核数量', '64', '32 / 64 / 64', '—'],
        ['卷积核大小', '5', '8', '—'],
        ['池化大小', '2', '2', '—'],
        ['循环层神经元数', 'Bi-LSTM: 128', 'GRU: 128', 'Bi-LSTM: 128\nGRU: 128'],
        ['激活函数', 'ReLU', 'ReLU', 'tanh (默认)'],
        ['Dropout 比率', '0.2', '0.0641', '0.2'],
        ['优化器', 'Adam', 'Adam', 'Adam'],
        ['初始学习率', '5×10⁻⁴', '5×10⁻⁴', '3×10⁻⁴'],
        ['损失函数', 'Huber', 'MSE', 'MSE'],
        ['批大小', '64', '64', '64'],
        ['最大训练轮次', '80', '80', '80'],
        ['早停耐心值', '10', '10', '15'],
        ['梯度裁剪', '1.0', '1.0', '1.0'],
    ]

    table = doc.add_table(rows=len(rows_data) + 1, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    # 设置列宽
    for row in table.rows:
        row.cells[0].width = Cm(3.5)
        row.cells[1].width = Cm(4.0)
        row.cells[2].width = Cm(4.0)
        row.cells[3].width = Cm(4.0)

    # 表头
    for j, h in enumerate(headers):
        set_cell_text(table.rows[0].cells[j], h, bold=True, font_size=Pt(9))
        set_cell_shading(table.rows[0].cells[j], 'D9E2F3')

    # 数据行
    for i, row_data in enumerate(rows_data):
        for j, val in enumerate(row_data):
            bold = (j == 0)
            align = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            set_cell_text(table.rows[i + 1].cells[j], val, bold=bold, font_size=Pt(9), alignment=align)

    # 移动表格到标题后面
    caption._element.addnext(table._tbl)
    return table._tbl


def create_table2(doc, insert_after_element):
    """表2：集成树模型参数配置"""
    # 先插入表格标题
    caption = doc.add_paragraph()
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = caption.add_run('表 2  集成树模型参数配置')
    run.font.size = Pt(10)
    run.font.name = '宋体'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    run.font.bold = True
    insert_after_element.addnext(caption._element)

    headers = ['参数', 'CatBoost', 'LightGBM', 'GBDT', 'XGBoost']
    rows_data = [
        ['基学习器数量', '700', '500', '500', '600'],
        ['学习率', '0.03', '0.05', '0.05', '0.05'],
        ['最大树深度', '8', '—', '3', '4'],
        ['最大叶子数', '—', '31', '—', '—'],
        ['行采样比例', '—', '0.9', '0.9', '0.9'],
        ['列采样比例', '—', '0.9', '—', '0.9'],
        ['L2 正则化', '5.0', '—', '—', '—'],
        ['损失函数', 'RMSE', 'MSE', 'MSE', 'reg:squarederror'],
    ]

    table = doc.add_table(rows=len(rows_data) + 1, cols=5)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    for row in table.rows:
        row.cells[0].width = Cm(3.0)
        row.cells[1].width = Cm(2.8)
        row.cells[2].width = Cm(2.8)
        row.cells[3].width = Cm(2.8)
        row.cells[4].width = Cm(3.2)

    for j, h in enumerate(headers):
        set_cell_text(table.rows[0].cells[j], h, bold=True, font_size=Pt(9))
        set_cell_shading(table.rows[0].cells[j], 'D9E2F3')

    for i, row_data in enumerate(rows_data):
        for j, val in enumerate(row_data):
            bold = (j == 0)
            align = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            set_cell_text(table.rows[i + 1].cells[j], val, bold=bold, font_size=Pt(9), alignment=align)

    caption._element.addnext(table._tbl)
    return table._tbl


def main():
    doc = Document(INPUT_PATH)

    # 找到"模型建立"标题后面的正文段（index 53），在其后插入
    target_idx = None
    for i, p in enumerate(doc.paragraphs):
        text = p.text.strip()
        if '模型建立' in text or '模型设置' in text:
            target_idx = i
            break

    if target_idx is None:
        print("ERROR: 没有找到'模型建立'或'模型设置'标题！")
        return

    # 找到该标题下面的最后一个段落（下一个 Heading 之前）
    insert_idx = target_idx
    for i in range(target_idx + 1, len(doc.paragraphs)):
        p = doc.paragraphs[i]
        if p.style.name.startswith('Heading'):
            break
        insert_idx = i

    print(f"目标标题在 index {target_idx}: {doc.paragraphs[target_idx].text[:30]}")
    print(f"将在 index {insert_idx} 之后插入表格: {doc.paragraphs[insert_idx].text[:30]}")

    # 获取插入点的 XML element
    anchor = doc.paragraphs[insert_idx]._element

    # 注意：要先插入表2，再插入表1（因为 addnext 是插入到紧挨后面）
    tbl2 = create_table2(doc, anchor)
    tbl1 = create_table1(doc, anchor)

    doc.save(OUTPUT_PATH)
    print(f"\n表格已成功插入并保存到: {OUTPUT_PATH}")


if __name__ == '__main__':
    main()
