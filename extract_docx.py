"""Extract full content from lunwen/论文.docx"""
from docx import Document
import os

doc_path = os.path.join("lunwen", "论文.docx")
doc = Document(doc_path)

output_lines = []

for i, para in enumerate(doc.paragraphs):
    style_name = para.style.name if para.style else "None"
    text = para.text.strip()
    if text:
        output_lines.append(f"[P{i}][{style_name}] {text}")
    else:
        output_lines.append(f"[P{i}][{style_name}]")

# Also extract tables
output_lines.append("\n\n=== TABLES ===\n")
for t_idx, table in enumerate(doc.tables):
    output_lines.append(f"--- Table {t_idx+1} ({len(table.rows)}x{len(table.columns)}) ---")
    for row in table.rows:
        cells = [cell.text.strip().replace('\n', ' ') for cell in row.cells]
        output_lines.append("|".join(cells))
    output_lines.append("")

out_path = os.path.join("lunwen", "论文_latest_content.txt")
with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(output_lines))

print(f"Extracted {len(doc.paragraphs)} paragraphs and {len(doc.tables)} tables")
print(f"Saved to {out_path}")
