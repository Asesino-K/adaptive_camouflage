#!/usr/bin/env python3
"""Build the experiment report DOCX from the Markdown report."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
REPORT_MD = ROOT / "report" / "experiment_report.md"
OUTPUT_DOCX = ROOT / "report" / "experiment_report.docx"


PRESET = {
    "font": "Calibri",
    "east_asia_font": "Microsoft YaHei",
    "body_size": 11,
    "body_after": 6,
    "line_spacing": 1.10,
    "h1_size": 16,
    "h2_size": 13,
    "h3_size": 12,
    "heading_blue": RGBColor(0x2E, 0x74, 0xB5),
    "heading_dark": RGBColor(0x1F, 0x4D, 0x78),
    "table_header_fill": "F2F4F7",
    "border_color": "B8C2CC",
}


def set_run_font(run, size=None, bold=None, color=None):
    run.font.name = PRESET["font"]
    run._element.rPr.rFonts.set(qn("w:eastAsia"), PRESET["east_asia_font"])
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def set_paragraph_style(paragraph, before=0, after=6, line_spacing=1.10):
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = line_spacing


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_text(cell, text, bold=False):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    set_paragraph_style(paragraph, after=0)
    run = paragraph.add_run(text)
    set_run_font(run, size=9.5, bold=bold)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_table_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = "w:" + edge
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "6")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), PRESET["border_color"])


def set_table_widths(table, widths):
    table.autofit = False
    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            cell.width = widths[idx]
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(int(widths[idx].inches * 1440)))
            tc_w.set(qn("w:type"), "dxa")


def resolve_image_path(src: str) -> Path:
    path = Path(src)
    if not path.is_absolute():
        path = REPORT_MD.parent / path
    return path.resolve()


def add_rich_text(paragraph, text):
    parts = re.split(r"(`[^`]+`|\\*\\*[^*]+\\*\\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            set_run_font(run, size=10)
            run.font.name = "Consolas"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        elif part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            set_run_font(run, bold=True)
        else:
            run = paragraph.add_run(part)
            set_run_font(run)


def add_markdown_table(doc: Document, rows: list[str]):
    parsed = []
    for row in rows:
        cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
        parsed.append(cells)

    if len(parsed) < 2:
        return

    parsed = [parsed[0]] + parsed[2:]
    col_count = len(parsed[0])
    table = doc.add_table(rows=len(parsed), cols=col_count)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    set_table_borders(table)

    widths = [Inches(6.5 / col_count) for _ in range(col_count)]
    set_table_widths(table, widths)

    for r_idx, row in enumerate(parsed):
        for c_idx, text in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            set_cell_text(cell, text, bold=(r_idx == 0))
            if r_idx == 0:
                set_cell_shading(cell, PRESET["table_header_fill"])
    doc.add_paragraph()


def configure_document(doc: Document):
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = PRESET["font"]
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), PRESET["east_asia_font"])
    normal.font.size = Pt(PRESET["body_size"])
    normal.paragraph_format.space_after = Pt(PRESET["body_after"])
    normal.paragraph_format.line_spacing = PRESET["line_spacing"]

    for name, size, color, before, after in [
        ("Heading 1", PRESET["h1_size"], PRESET["heading_blue"], 16, 8),
        ("Heading 2", PRESET["h2_size"], PRESET["heading_blue"], 12, 6),
        ("Heading 3", PRESET["h3_size"], PRESET["heading_dark"], 8, 4),
    ]:
        style = styles[name]
        style.font.name = PRESET["font"]
        style._element.rPr.rFonts.set(qn("w:eastAsia"), PRESET["east_asia_font"])
        style.font.size = Pt(size)
        style.font.color.rgb = color
        style.font.bold = True
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.line_spacing = PRESET["line_spacing"]


def add_title(doc: Document):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_paragraph_style(p, after=4)
    run = p.add_run("水下机器人自适应伪装系统实验报告")
    set_run_font(run, size=22, bold=True, color=RGBColor(0x0B, 0x25, 0x45))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_paragraph_style(p, after=14)
    run = p.add_run("Adaptive Camouflage Pattern Generation System")
    set_run_font(run, size=11, color=RGBColor(0x55, 0x55, 0x55))


def build_docx():
    doc = Document()
    configure_document(doc)
    add_title(doc)

    lines = REPORT_MD.read_text(encoding="utf-8").splitlines()
    table_buffer: list[str] = []
    in_placeholder = False

    def flush_table():
        nonlocal table_buffer
        if table_buffer:
            add_markdown_table(doc, table_buffer)
            table_buffer = []

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("|") and stripped.endswith("|"):
            table_buffer.append(stripped)
            continue
        flush_table()

        if not stripped:
            continue

        if stripped.startswith("# "):
            continue
        if stripped.startswith("## "):
            p = doc.add_paragraph(stripped[3:], style="Heading 1")
            continue
        if stripped.startswith("### "):
            p = doc.add_paragraph(stripped[4:], style="Heading 2")
            continue

        img_match = re.match(r"!\[(.*?)\]\((.*?)\)", stripped)
        if img_match:
            alt, src = img_match.groups()
            image_path = resolve_image_path(src)
            if image_path.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = p.add_run()
                run.add_picture(str(image_path), width=Inches(6.2))
                caption = doc.add_paragraph()
                caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
                set_paragraph_style(caption, before=2, after=8)
                r = caption.add_run(alt)
                set_run_font(r, size=9, color=RGBColor(0x55, 0x55, 0x55))
            continue

        if stripped.startswith(">"):
            text = stripped.lstrip("> ").strip()
            if "演示网页截图占位" in text:
                in_placeholder = True
                p = doc.add_paragraph()
                set_paragraph_style(p, before=6, after=6)
                run = p.add_run("演示网页截图占位：请在此处插入 report/figures/demo_web_screenshot.png")
                set_run_font(run, bold=True, color=RGBColor(0x7A, 0x5A, 0x00))
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                # Draw a simple placeholder box with a one-cell table.
                table = doc.add_table(rows=1, cols=1)
                table.alignment = WD_TABLE_ALIGNMENT.CENTER
                set_table_widths(table, [Inches(6.5)])
                set_table_borders(table)
                cell = table.cell(0, 0)
                set_cell_text(cell, "\n\n在此插入演示网页截图\n\n", bold=False)
                cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
                set_cell_shading(cell, "FFF8E1")
            elif not in_placeholder:
                p = doc.add_paragraph()
                set_paragraph_style(p, before=4, after=4)
                add_rich_text(p, text)
            continue

        in_placeholder = False

        if stripped.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            set_paragraph_style(p, after=4)
            add_rich_text(p, stripped[2:])
            continue

        p = doc.add_paragraph()
        set_paragraph_style(p)
        add_rich_text(p, stripped)

    flush_table()

    footer = doc.sections[0].footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("水下机器人自适应伪装系统实验报告")
    set_run_font(run, size=9, color=RGBColor(0x66, 0x66, 0x66))

    doc.save(OUTPUT_DOCX)
    print(OUTPUT_DOCX)


if __name__ == "__main__":
    build_docx()
