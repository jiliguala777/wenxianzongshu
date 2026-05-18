# -*- coding: utf-8 -*-
"""
最终修复：
1. 移除当前残留的表3（TABLE 6 rows）
2. 在建筑描述段之后依次插入：特征集段落 → 表3标题 → 表3
"""
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml

INPUT_PATH = r'e:\VScode Projects\codes\wenxianzongshu\论文.docx'
OUTPUT_PATH = r'e:\VScode Projects\codes\wenxianzongshu\论文.docx'

FEATURE_PARAGRAPH = (
    '本研究构建的基础特征集包含 3 个环境传感器变量（即室外温度 Tout、室内温度 Tin、'
    '室外相对湿度 RH）以及 9 个时间周期编码变量（即月份、小时、分钟和星期的正余弦编码，'
    '以及周末标识符），共计 12 个特征作为模型的基本输入，用于预测 T 时刻的建筑热负荷。'
    '考虑到建筑热负荷具有显著的日周期性特征，利用历史时段的测量数据有望进一步提高预测精度。'
    '本研究中，所有 5 个时间尺度（1 分钟、5 分钟、10 分钟、30 分钟、60 分钟）的模型'
    '均统一引入了过去 12 小时的历史数据作为额外输入信息。不同类别的算法虽然共享上述基础'
    '特征空间，但它们对历史时间信息的处理机制存在根本差异，导致最终输入变量的数目有所不同：'
    '对于混合深度学习模型（CNN-LSTM、CNN-GRU、LSTM-GRU），历史信息通过滑动窗口机制直接'
    '构建为三维时间序列张量，每个时间步包含 12 个基础特征与 1 个历史负荷值，共 13 个通道；'
    '对于梯度提升树模型（CatBoost、LightGBM、GBDT、XGBoost），由于该类算法无法直接处理'
    '序列结构的输入，历史信息需通过滞后特征展开（Lag Feature Expansion）的方式被显式地'
    '展平为一维表格，具体而言，对过去 12 小时内的每个传感器变量和负荷值均生成相应步数的'
    '滞后列，由此产生的特征集总维度为 12 + 4×N（其中 N 为滞后步数）。各时间尺度下'
    '两类模型的最终输入变量数目如表 3 所示。'
)


def set_cell_shading(cell, color_hex):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_text(cell, text, bold=False, font_size=Pt(10), font_name='宋体',
                  alignment=WD_ALIGN_PARAGRAPH.CENTER):
    cell.text = ''
    p = cell.paragraphs[0]
    p.alignment = alignment
    run = p.add_run(text)
    run.font.size = font_size
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn('w:eastAsia'), font_name)
    run.font.bold = bold
    pf = p.paragraph_format
    pf.space_before = Pt(2)
    pf.space_after = Pt(2)
    pf.line_spacing = Pt(15)


def set_table_borders(table):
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


def main():
    doc = Document(INPUT_PATH)
    body = doc.element.body

    # === Step 1: 清理所有残留的表3元素 ===
    to_remove = []
    for child in body:
        tag = child.tag.split('}')[-1]
        if tag == 'tbl':
            rows = child.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tr')
            if len(rows) == 6:
                first_row_text = ''.join(n.text or '' for n in rows[0].iter() if n.text)
                if '时间尺度' in first_row_text:
                    to_remove.append(child)
        elif tag == 'p':
            text = ''.join(n.text or '' for n in child.iter() if n.text)
            if '表 3' in text and '输入变量' in text:
                to_remove.append(child)

    for elem in to_remove:
        body.remove(elem)
        print("已清理残留元素")

    # === Step 2: 找到建筑描述段（案例分析下第一个含"北京"的段落） ===
    building_para = None
    for p in doc.paragraphs:
        if '北京' in p.text and '农村住宅' in p.text:
            building_para = p
            break

    if building_para is None:
        print("ERROR: 未找到建筑描述段落")
        return

    print(f"锚点段落: '{building_para.text[:50]}...'")
    anchor = building_para._element

    # === Step 3: 按倒序创建并插入（因为 addnext 是紧挨后面插入） ===
    # 所以先插表格，再插标题，最后插特征段落

    # 3a. 创建表格
    headers = ['时间尺度', '历史窗口步数 N', '深度学习输入形状', '树模型输入变量数']
    rows_data = [
        ['1 分钟',  '720', '(720, 13)', '2892'],
        ['5 分钟',  '144', '(144, 13)', '588'],
        ['10 分钟', '72',  '(72, 13)',  '300'],
        ['30 分钟', '24',  '(24, 13)',  '108'],
        ['60 分钟', '12',  '(12, 13)',  '60'],
    ]
    table = doc.add_table(rows=len(rows_data) + 1, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)
    for row in table.rows:
        row.cells[0].width = Cm(3.0)
        row.cells[1].width = Cm(3.5)
        row.cells[2].width = Cm(4.0)
        row.cells[3].width = Cm(4.0)
    for j, h in enumerate(headers):
        set_cell_text(table.rows[0].cells[j], h, bold=True, font_size=Pt(9))
        set_cell_shading(table.rows[0].cells[j], 'D9E2F3')
    for i, row_data in enumerate(rows_data):
        for j, val in enumerate(row_data):
            set_cell_text(table.rows[i + 1].cells[j], val, bold=False, font_size=Pt(9))
    table_elem = table._tbl

    # 3b. 创建表格标题
    caption = doc.add_paragraph()
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = caption.add_run('表 3  不同时间尺度下各类模型的输入变量数目')
    run.font.size = Pt(10)
    run.font.name = '宋体'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    run.font.bold = True
    caption_elem = caption._element

    # 3c. 创建特征集段落
    feature_para = doc.add_paragraph()
    run = feature_para.add_run(FEATURE_PARAGRAPH)
    run.font.size = Pt(12)
    run.font.name = '宋体'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    feature_elem = feature_para._element

    # === Step 4: 按倒序插入到 anchor 后面 ===
    # 插入顺序: table → caption → feature_para（这样最终顺序是 feature_para → caption → table）
    anchor.addnext(table_elem)
    anchor.addnext(caption_elem)
    anchor.addnext(feature_elem)

    doc.save(OUTPUT_PATH)
    print(f"\n完成！文档结构: 建筑描述 → 特征集段落 → 表3标题 → 表3")
    print(f"已保存到: {OUTPUT_PATH}")


if __name__ == '__main__':
    main()
