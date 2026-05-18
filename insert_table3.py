# -*- coding: utf-8 -*-
"""
修复：先移除误插的表3，再在正确位置（index 61 之后）重新插入。
"""
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml

INPUT_PATH = r'e:\VScode Projects\codes\wenxianzongshu\论文.docx'
OUTPUT_PATH = r'e:\VScode Projects\codes\wenxianzongshu\论文.docx'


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

    # === Step 1: 移除之前误插入的表3（标题 + 表格） ===
    body = doc.element.body
    elements_to_remove = []
    for child in body:
        tag = child.tag.split('}')[-1]
        if tag == 'p':
            full_text = ''.join(node.text or '' for node in child.iter() if node.text)
            if '表 3' in full_text and '输入变量' in full_text:
                elements_to_remove.append(child)
        elif tag == 'tbl':
            # 检查是否是表3（6行：1表头+5数据）
            rows = child.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tr')
            if len(rows) == 6:
                first_row_text = ''.join(node.text or '' for node in rows[0].iter() if node.text)
                if '时间尺度' in first_row_text:
                    elements_to_remove.append(child)

    for elem in elements_to_remove:
        body.remove(elem)
        print(f"已移除误插元素")

    # === Step 2: 找到正确的插入位置 ===
    # 找"案例分析"标题后第二个中文段落（index 61 - 特征集描述段）
    case_heading_idx = None
    for i, p in enumerate(doc.paragraphs):
        if '案例分析' in p.text.strip() and p.style.name.startswith('Heading'):
            case_heading_idx = i
            break

    if case_heading_idx is None:
        print("ERROR: 未找到'案例分析'标题")
        return

    # 在案例分析标题后，找最后一个包含中文的段落
    insert_idx = case_heading_idx
    for i in range(case_heading_idx + 1, len(doc.paragraphs)):
        p = doc.paragraphs[i]
        if p.style.name.startswith('Heading'):
            break
        text = p.text.strip()
        # 只匹配中文段落（包含中文字符）
        if text and any('\u4e00' <= c <= '\u9fff' for c in text):
            insert_idx = i

    print(f"将在 index {insert_idx} 之后插入: '{doc.paragraphs[insert_idx].text[:50]}...'")

    anchor = doc.paragraphs[insert_idx]._element

    # === Step 3: 插入表格标题 ===
    caption = doc.add_paragraph()
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = caption.add_run('表 3  不同时间尺度下各类模型的输入变量数目')
    run.font.size = Pt(10)
    run.font.name = '宋体'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    run.font.bold = True
    anchor.addnext(caption._element)

    # === Step 4: 插入表格 ===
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

    caption._element.addnext(table._tbl)

    doc.save(OUTPUT_PATH)
    print(f"\n表 3 已正确插入到案例分析中文段落之后，并保存到: {OUTPUT_PATH}")


if __name__ == '__main__':
    main()
