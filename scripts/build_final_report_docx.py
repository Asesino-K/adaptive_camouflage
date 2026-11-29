#!/usr/bin/env python3
"""Build the final DOCX report for the adaptive camouflage project."""

from __future__ import annotations

import ast
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "final_report"
FIG_DIR = OUT_DIR / "figures"
DOCX_PATH = OUT_DIR / "Adaptive_Camouflage_Final_Report.docx"

CLASSES = ["coral", "open_water", "rock", "sand", "seaweed"]
ZH_CLASSES = {
    "coral": "coral\n珊瑚礁",
    "open_water": "open_water\n开阔水域",
    "rock": "rock\n岩石海底",
    "sand": "sand\n沙质海底",
    "seaweed": "seaweed\n海草海藻",
}

BLUE = RGBColor(0x2E, 0x74, 0xB5)
DARK = RGBColor(0x1F, 0x4D, 0x78)
TEXT = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x6B, 0x72, 0x80)
HEADER_FILL = "E8EEF5"
BORDER = "B8C2CC"


def font(size: int = 18, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size, index=0)
            except Exception:
                continue
    return ImageFont.load_default()


def ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def draw_text_center(draw: ImageDraw.ImageDraw, box, text: str, fill, fnt, spacing: int = 4) -> None:
    lines = text.split("\n")
    heights = []
    widths = []
    for line in lines:
        b = draw.textbbox((0, 0), line, font=fnt)
        widths.append(b[2] - b[0])
        heights.append(b[3] - b[1])
    total_h = sum(heights) + spacing * (len(lines) - 1)
    x0, y0, x1, y1 = box
    y = y0 + (y1 - y0 - total_h) / 2
    for line, w, h in zip(lines, widths, heights):
        draw.text((x0 + (x1 - x0 - w) / 2, y), line, fill=fill, font=fnt)
        y += h + spacing


def rounded_box(draw, box, fill, outline="#B8C2CC", width=2, radius=18):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def generate_architecture() -> Path:
    out = FIG_DIR / "system_architecture.png"
    W, H = 1800, 980
    img = Image.new("RGB", (W, H), "#FFFFFF")
    d = ImageDraw.Draw(img)
    title_f = font(34, True)
    head_f = font(23, True)
    body_f = font(18)
    small_f = font(15)
    d.text((70, 42), "Cuttlefish-inspired Adaptive Camouflage Pipeline", fill="#12324A", font=title_f)
    d.text((70, 86), "Input → Classification → Pattern Generation → Interpretability → Evaluation → Web Demo", fill="#496C88", font=body_f)

    nodes = [
        (70, 170, 310, 300, "Data Input\n水下环境图像", "#EAF4FB"),
        (385, 170, 625, 300, "Preprocessing\nresize / normalize", "#F4F8FB"),
        (700, 130, 1070, 340, "Classification Module\nRule-based / KNN\nDecision Tree / RF\nSmallCNN / ResNet18\nMobileNetV2", "#E8EEF5"),
        (1145, 130, 1485, 340, "Pattern Generation\nTop-1 Pattern\nProbability-blended Pattern\nΣ pᵢ × Patternᵢ", "#FFF1F2"),
        (70, 480, 390, 700, "Interpretability\nGrad-CAM\nlast conv gradients\nattention heatmap", "#F8FAFC"),
        (470, 480, 850, 700, "Evaluation\nAccuracy / Confusion Matrix\nColor Distance\nHistogram Similarity\nTexture / Edge Difference", "#F7F7EA"),
        (930, 480, 1230, 700, "Camouflage Quality\nComposite Score\nTop-1 vs Blended\nclass-wise analysis", "#EEF7F2"),
        (1310, 480, 1655, 700, "Gradio Web Demo\nUpload Image\nGallery Outputs\nMetrics Panel", "#F5F3FF"),
    ]
    for box in nodes:
        x0, y0, x1, y1, text, fill = box
        rounded_box(d, (x0, y0, x1, y1), fill=fill, outline="#9AA8B5", width=2, radius=20)
        lines = text.split("\n")
        draw_text_center(d, (x0 + 14, y0 + 12, x1 - 14, y1 - 12), "\n".join(lines), "#1F2937", head_f if len(lines) <= 2 else body_f, 6)
    arrows = [
        ((310, 235), (385, 235)),
        ((625, 235), (700, 235)),
        ((1070, 235), (1145, 235)),
        ((1315, 340), (1140, 480)),
        ((1145, 340), (900, 480)),
        ((700, 340), (350, 480)),
        ((850, 590), (930, 590)),
        ((1230, 590), (1310, 590)),
    ]
    for (x0, y0), (x1, y1) in arrows:
        d.line((x0, y0, x1, y1), fill="#496C88", width=5)
        angle = np.arctan2(y1 - y0, x1 - x0)
        size = 16
        pts = [
            (x1, y1),
            (x1 - size * np.cos(angle - 0.45), y1 - size * np.sin(angle - 0.45)),
            (x1 - size * np.cos(angle + 0.45), y1 - size * np.sin(angle + 0.45)),
        ]
        d.polygon(pts, fill="#496C88")
    d.text((70, 790), "Key design point: the project is a complete decision-and-generation pipeline, not only an image classifier.", fill="#374151", font=body_f)
    d.text((70, 830), "Biological inspiration: cuttlefish camouflage switches visual texture according to perceived background statistics.", fill="#374151", font=body_f)
    img.save(out, quality=95)
    return out


def generate_cleaning_chart() -> Path:
    out = FIG_DIR / "data_cleaning_stacked_bar.png"
    df = pd.read_csv(ROOT / "outputs/data_cleaning/cleaning_summary.csv")
    W, H = 1400, 820
    img = Image.new("RGB", (W, H), "#FFFFFF")
    d = ImageDraw.Draw(img)
    title_f, label_f, small_f = font(32, True), font(20), font(16)
    d.text((70, 45), "Data Quality Audit: Clean / Reject / Review", fill="#12324A", font=title_f)
    colors = {"clean": "#4C9F70", "reject": "#D95F5F", "review": "#F2B84B"}
    x0, y0 = 160, 140
    chart_w, chart_h = 1050, 520
    bar_w, gap = 120, 75
    d.line((x0, y0 + chart_h, x0 + chart_w, y0 + chart_h), fill="#334155", width=2)
    d.line((x0, y0, x0, y0 + chart_h), fill="#334155", width=2)
    for tick in range(0, 101, 20):
        y = y0 + chart_h - tick / 100 * chart_h
        d.line((x0 - 8, y, x0 + chart_w, y), fill="#E5E7EB", width=1)
        d.text((x0 - 55, y - 10), str(tick), fill="#4B5563", font=small_f)
    for i, row in df.iterrows():
        x = x0 + 45 + i * (bar_w + gap)
        bottom = y0 + chart_h
        for key in ["clean", "review", "reject"]:
            h = row[key] / 100 * chart_h
            d.rectangle((x, bottom - h, x + bar_w, bottom), fill=colors[key], outline="#FFFFFF")
            if h > 35:
                draw_text_center(d, (x, bottom - h, x + bar_w, bottom), str(int(row[key])), "white", small_f)
            bottom -= h
        draw_text_center(d, (x - 20, y0 + chart_h + 15, x + bar_w + 20, y0 + chart_h + 75), row["class"], "#1F2937", small_f)
    lx, ly = 1045, 145
    for key in ["clean", "review", "reject"]:
        d.rectangle((lx, ly, lx + 28, ly + 20), fill=colors[key])
        d.text((lx + 40, ly - 2), key, fill="#1F2937", font=label_f)
        ly += 40
    d.text((70, 710), "Initial raw data: 500 images. Final raw_final remains balanced: 100 images per class after cleaning and replacement.", fill="#374151", font=label_f)
    img.save(out, quality=95)
    return out


def generate_confusion_matrix() -> Path:
    out = FIG_DIR / "mobilenet_v2_confusion_matrix.png"
    text = (ROOT / "outputs/transfer/mobilenet_v2_report.txt").read_text(encoding="utf-8")
    matrix_text = re.search(r"Confusion Matrix:\n.*?\n(\[\[.*?\]\])", text, flags=re.S).group(1)
    nums = [int(x) for x in re.findall(r"\d+", matrix_text)]
    matrix = np.array(nums).reshape(5, 5)
    W, H = 1100, 980
    img = Image.new("RGB", (W, H), "#FFFFFF")
    d = ImageDraw.Draw(img)
    title_f, label_f, cell_f = font(30, True), font(17), font(24, True)
    d.text((70, 45), "MobileNetV2 Confusion Matrix (Final Accuracy = 0.87)", fill="#12324A", font=title_f)
    x0, y0, cell = 250, 170, 120
    maxv = matrix.max()
    for i, cls in enumerate(CLASSES):
        draw_text_center(d, (x0 + i * cell, y0 - 80, x0 + (i + 1) * cell, y0 - 12), cls.replace("_", "\n"), "#1F2937", label_f)
        draw_text_center(d, (x0 - 155, y0 + i * cell, x0 - 15, y0 + (i + 1) * cell), cls.replace("_", "\n"), "#1F2937", label_f)
    d.text((x0 + 150, y0 - 125), "Predicted label", fill="#374151", font=label_f)
    d.text((55, y0 + 270), "True label", fill="#374151", font=label_f)
    for r in range(5):
        for c in range(5):
            v = int(matrix[r, c])
            intensity = int(245 - 155 * (v / maxv))
            fill = f"#{intensity:02x}{(intensity + 10):02x}{255:02x}"
            d.rectangle((x0 + c * cell, y0 + r * cell, x0 + (c + 1) * cell, y0 + (r + 1) * cell), fill=fill, outline="#FFFFFF", width=3)
            draw_text_center(d, (x0 + c * cell, y0 + r * cell, x0 + (c + 1) * cell, y0 + (r + 1) * cell), str(v), "#111827", cell_f)
    d.text((70, 835), "Main errors concentrate around coral/rock/open_water/rock visual overlap; sand is perfectly recognized in the final test set.", fill="#374151", font=label_f)
    img.save(out, quality=95)
    return out


def generate_demo_placeholder() -> Path:
    out = FIG_DIR / "web_demo_screenshot_placeholder.png"
    W, H = 1400, 820
    img = Image.new("RGB", (W, H), "#F4F7FB")
    d = ImageDraw.Draw(img)
    title_f, h_f, body_f, small_f = font(34, True), font(22, True), font(18), font(15)
    rounded_box(d, (60, 45, 1340, 175), fill="#FFFFFF", outline="#D7DEE8", width=2, radius=30)
    d.text((95, 78), "Cuttlefish-inspired Adaptive Camouflage System", fill="#1D1D1F", font=title_f)
    d.text((95, 122), "截图占位：请在提交前替换为当前 Gradio Apple-like UI 的真实运行截图", fill="#6B7280", font=body_f)
    rounded_box(d, (60, 215, 470, 735), fill="#FFFFFF", outline="#D7DEE8", width=2, radius=26)
    d.text((95, 250), "Input Control", fill="#1D1D1F", font=h_f)
    rounded_box(d, (95, 300, 435, 500), fill="#EAF4FB", outline="#BFD3E5", width=2, radius=18)
    draw_text_center(d, (95, 300, 435, 500), "Upload Underwater\nBackground Image", "#496C88", body_f)
    rounded_box(d, (95, 535, 435, 585), fill="#F3F4F6", outline="#D1D5DB", width=1, radius=16)
    d.text((120, 548), "Top-k classes: 3", fill="#374151", font=body_f)
    rounded_box(d, (95, 625, 435, 690), fill="#0A84FF", outline="#0A84FF", width=1, radius=32)
    draw_text_center(d, (95, 625, 435, 690), "Run Camouflage System", "white", body_f)
    rounded_box(d, (520, 215, 1340, 735), fill="#FFFFFF", outline="#D7DEE8", width=2, radius=26)
    d.text((555, 250), "System Outputs", fill="#1D1D1F", font=h_f)
    boxes = [
        (555, 305, 890, 475, "Input Background"),
        (955, 305, 1290, 475, "Top-1 Pattern"),
        (555, 520, 890, 690, "Probability-blended Pattern"),
        (955, 520, 1290, 690, "Grad-CAM Heatmap"),
    ]
    fills = ["#DCEEFF", "#E8F5E9", "#FFF1F2", "#F5F3FF"]
    for box, fill in zip(boxes, fills):
        rounded_box(d, box[:4], fill=fill, outline="#CBD5E1", width=2, radius=20)
        draw_text_center(d, box[:4], box[4], "#374151", body_f)
    d.text((70, 770), "该图仅为报告占位示意，不作为实验结果；真实截图可由 app.py 运行后的 Gradio 页面替换。", fill="#6B7280", font=small_f)
    img.save(out, quality=95)
    return out


def make_montage(paths: list[Path], labels: list[str], out: Path, tile_w=520, tile_h=330) -> Path:
    f_label = font(18, True)
    W = tile_w * len(paths)
    H = tile_h + 58
    canvas = Image.new("RGB", (W, H), "#FFFFFF")
    d = ImageDraw.Draw(canvas)
    for i, (path, label) in enumerate(zip(paths, labels)):
        im = Image.open(path).convert("RGB")
        im.thumbnail((tile_w - 30, tile_h - 30), Image.Resampling.LANCZOS)
        x = i * tile_w + (tile_w - im.width) // 2
        y = 16
        canvas.paste(im, (x, y))
        draw_text_center(d, (i * tile_w, tile_h + 10, (i + 1) * tile_w, H - 8), label, "#374151", f_label)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=95)
    return out


def generate_montages() -> dict[str, Path]:
    grad = pd.read_csv(ROOT / "outputs/gradcam/gradcam_summary.csv")
    high = grad[grad["correct"] == True].sort_values("pred_prob", ascending=False).iloc[0]
    low = grad[grad["correct"] == True].sort_values("pred_prob", ascending=True).iloc[0]
    wrong = grad[grad["correct"] == False].sort_values("pred_prob", ascending=False).iloc[0]
    grad_paths = [ROOT / high["output_path"], ROOT / low["output_path"], ROOT / wrong["output_path"]]
    grad_labels = [
        f"High-confidence correct\n{high['true_label']} → {high['pred_label']} ({high['pred_prob']:.2f})",
        f"Low-confidence correct\n{low['true_label']} → {low['pred_label']} ({low['pred_prob']:.2f})",
        f"Error case\n{wrong['true_label']} → {wrong['pred_label']} ({wrong['pred_prob']:.2f})",
    ]
    grad_out = make_montage(grad_paths, grad_labels, FIG_DIR / "gradcam_case_montage.png")

    blended = pd.read_csv(ROOT / "outputs/blended_patterns/blended_summary.csv")
    selected = blended.sort_values("pred_prob", ascending=True).head(2)
    blend_paths = [ROOT / p for p in selected["visual_path"].tolist()]
    blend_labels = [
        f"Low-confidence sample\n{r.true_label} → {r.pred_label} ({r.pred_prob:.2f})"
        for r in selected.itertuples()
    ]
    blend_out = make_montage(blend_paths, blend_labels, FIG_DIR / "blended_pattern_case_montage.png", tile_w=650, tile_h=360)
    return {"gradcam": grad_out, "blended": blend_out}


def copy_existing_figures() -> dict[str, Path]:
    mapping = {
        "accuracy": ROOT / "outputs/final_report_figures/final_accuracy_comparison_reconstructed.png",
        "curves": ROOT / "outputs/final_report_figures/cnn_transfer_training_curves_reconstructed.png",
        "handcrafted_tsne": ROOT / "outputs/feature_viz/handcrafted_tsne.png",
        "smallcnn_tsne": ROOT / "outputs/feature_viz/smallcnn_tsne.png",
        "quality_comparison": ROOT / "outputs/camouflage_quality/quality_comparison.png",
        "quality_by_class": ROOT / "outputs/camouflage_quality/quality_by_class.png",
    }
    copied = {}
    for key, src in mapping.items():
        if src.exists():
            dest = FIG_DIR / src.name
            shutil.copy2(src, dest)
            copied[key] = dest
    return copied


def set_run_font(run, size: float | None = None, bold: bool | None = None, color: RGBColor | None = None):
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def para(doc: Document, text: str = "", style: str | None = None, align=None, before=0, after=6, line=1.10):
    p = doc.add_paragraph(style=style)
    if text:
        add_rich(p, text)
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = line
    if align is not None:
        p.alignment = align
    return p


def add_rich(paragraph, text: str):
    parts = re.split(r"(`[^`]+`|\\*\\*[^*]+\\*\\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            set_run_font(run, size=10, color=RGBColor(0x33, 0x33, 0x33))
            run.font.name = "Consolas"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        elif part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            set_run_font(run, bold=True)
        else:
            run = paragraph.add_run(part)
            set_run_font(run)


def shade_cell(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_text(cell, text: str, bold=False, size=9.5, align=WD_ALIGN_PARAGRAPH.LEFT):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.05
    r = p.add_run(str(text))
    set_run_font(r, size=size, bold=bold)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_table_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = borders.find(qn("w:" + edge))
        if element is None:
            element = OxmlElement("w:" + edge)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "6")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), BORDER)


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


def add_table(doc: Document, caption: str, headers: list[str], rows: list[list], widths: list[float] | None = None, font_size=9.2):
    p = para(doc, caption, before=4, after=3)
    p.runs[0].bold = True
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    set_table_borders(table)
    if widths is None:
        widths = [6.5 / len(headers)] * len(headers)
    set_table_widths(table, [Inches(w) for w in widths])
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        set_cell_text(hdr[i], h, bold=True, size=font_size, align=WD_ALIGN_PARAGRAPH.CENTER)
        shade_cell(hdr[i], HEADER_FILL)
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            align = WD_ALIGN_PARAGRAPH.CENTER if len(str(val)) < 18 else WD_ALIGN_PARAGRAPH.LEFT
            set_cell_text(cells[i], val, size=font_size, align=align)
    doc.add_paragraph()
    return table


def add_figure(doc: Document, path: Path, caption: str, width=6.2):
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run()
    r.add_picture(str(path), width=Inches(width))
    c = para(doc, caption, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=9)
    for run in c.runs:
        set_run_font(run, size=9, color=MUTED)


def add_heading(doc: Document, text: str, level: int = 1):
    p = doc.add_paragraph(text, style=f"Heading {level}")
    return p


def configure_doc(doc: Document):
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11)
    for side in ["top_margin", "bottom_margin", "left_margin", "right_margin"]:
        setattr(sec, side, Inches(1))
    sec.header_distance = Inches(0.492)
    sec.footer_distance = Inches(0.492)
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(11)
    normal.font.color.rgb = TEXT
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10
    for name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK, 8, 4),
    ]:
        s = styles[name]
        s.font.name = "Calibri"
        s._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        s.font.size = Pt(size)
        s.font.bold = True
        s.font.color.rgb = color
        s.paragraph_format.space_before = Pt(before)
        s.paragraph_format.space_after = Pt(after)
        s.paragraph_format.line_spacing = 1.10


def cover(doc: Document):
    for _ in range(3):
        doc.add_paragraph()
    p = para(doc, "墨鱼变色启发的海底自适应伪装系统", align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
    r = p.runs[0]
    set_run_font(r, size=24, bold=True, color=RGBColor(0x0B, 0x25, 0x45))
    p = para(doc, "Cuttlefish-inspired Adaptive Camouflage System for Underwater Scenes", align=WD_ALIGN_PARAGRAPH.CENTER, after=24)
    set_run_font(p.runs[0], size=13, color=MUTED)
    p = para(doc, "算法分析与设计课程大作业实验报告", align=WD_ALIGN_PARAGRAPH.CENTER, after=26)
    set_run_font(p.runs[0], size=15, bold=True, color=DARK)
    add_table(
        doc,
        "封面信息",
        ["项目", "内容"],
        [
            ["项目类型", "课程级 proof-of-concept 系统"],
            ["核心流程", "图像输入 → 分类识别 → 伪装图案生成 → Grad-CAM 解释 → 质量评价 → Web Demo"],
            ["最终数据集", "五类平衡数据集，共 500 张；训练集 400 张，测试集 100 张"],
            ["最佳模型", "MobileNetV2，best accuracy 0.93，final/test accuracy 0.87"],
        ],
        widths=[1.55, 4.95],
        font_size=10,
    )
    doc.add_page_break()


def build_report(figs: dict[str, Path]):
    doc = Document()
    configure_doc(doc)
    cover(doc)

    add_heading(doc, "摘要", 1)
    para(doc, "本报告围绕“墨鱼变色启发的海底自适应伪装系统”展开，目标不是只完成一个水下图像分类器，而是构建一条面向自适应伪装任务的完整算法 pipeline。系统输入真实水下环境图像，经过预处理和分类模型推断后，选择相应伪装策略，生成 top-1 程序化纹理与 probability-blended 软融合纹理，并进一步通过 Grad-CAM 分析模型关注区域，通过颜色距离、直方图相关性、纹理方差差异和边缘密度差异评价伪装图案与背景之间的匹配程度。该设计借鉴墨鱼根据环境视觉统计快速改变体表图案的机制，将“识别环境”和“生成伪装外观”串联为一个可解释、可评价、可演示的课程级系统。")
    para(doc, "实验首先对原始 500 张五分类图像进行数据质量审查，发现 235 张建议剔除、36 张建议人工复核、229 张未列入问题清单。随后保留 clean 样本，并从公开在线来源补充替代图像，重建得到每类 100 张、总计 500 张的平衡数据集。最终实验基于重建后的 `data/raw_final`，而不是初始脏数据集。分类实验比较了 rule-based baseline、KNN、Decision Tree、Random Forest、SmallCNN、ResNet18 与 MobileNetV2。结果显示，MobileNetV2 取得最佳表现，best accuracy 为 0.93，final/test accuracy 为 0.87；传统方法中 Random Forest 最好，准确率为 0.71；从头训练的 SmallCNN 达到 final accuracy 0.74。伪装质量评价中，probability-blended pattern 的综合得分为 0.7227，略高于 top-1 pattern 的 0.7175，主要优势来自更低的颜色距离。总体而言，本项目验证了数据清洗、深度特征学习、概率融合纹理和可解释分析在课程级水下自适应伪装原型中的可行性，但尚不能等同于真实水下机器人或生物级伪装系统。")
    para(doc, "**关键词：**水下图像分类；自适应伪装；墨鱼变色；MobileNetV2；Grad-CAM；概率融合纹理；Gradio")

    add_heading(doc, "1. 项目背景与问题定义", 1)
    para(doc, "水下机器人在海洋观测、生态监测、海底巡检与教育科研场景中经常面对复杂背景：珊瑚礁、岩质海底、沙质海底、海草海藻以及开阔水体具有显著不同的颜色、纹理、边缘密度和空间结构。如果机器人外观不能随环境改变，它在视觉上会与背景产生较大差异。墨鱼等头足类动物能够根据环境快速改变体表颜色与纹理，这为水下自适应伪装系统提供了仿生启发。")
    para(doc, "本项目将该仿生思想抽象为一个算法问题：给定一张水下背景图像，系统需要识别当前环境类别，并根据分类概率生成适合该背景的程序化伪装纹理。为了避免将项目简化为普通图像分类，本系统进一步加入模型可解释分析和伪装质量评价，使输出不仅包含类别标签，还包含 top-1 图案、概率混合图案、Grad-CAM 热力图与质量指标。")
    add_table(doc, "表 1  类别定义", ["类别", "定义"], [
        ["coral", "真实水下珊瑚礁环境，画面以珊瑚结构、珊瑚礁群、礁盘、珊瑚生境为主。"],
        ["open_water", "真实水下开阔水域环境，画面主要是蓝色/青色水体、光照渐变和水下开阔空间。"],
        ["rock", "真实水下岩石、礁石、岩壁、岩质海底环境，画面以岩石结构为主。"],
        ["sand", "真实水下沙地/沙质海底环境，画面以沙纹、沙底、浅色海底为主。"],
        ["seaweed", "真实水下海草、海藻或海带林环境，画面以水下植物、海藻、海草床为主。"],
    ], widths=[1.4, 5.1])

    add_heading(doc, "2. 数据集构建与数据质量审查", 1)
    para(doc, "初始数据集 `data/raw` 共包含 500 张图像，每类 100 张。人工审查发现其中存在大量不适合样本，包括商业水印、文字覆盖、非水下场景、疑似 AI 生成或明显合成图像，以及低质量图像。本文剔除了这些不合格样本。为了保持类别平衡，按照相同的五类定义从公开在线来源重新收集替代图像。最终重建后的数据集仍包含 500 张图像，每类 100 张。由于本项目属于课程级教育实验项目，而非公开发布的数据集，本文仅在可确认来源时记录图像来源 metadata，数据仅用于内部实验评估。")
    add_table(doc, "表 2  原始数据质量审查统计", ["类别", "clean", "reject", "review", "total"], [
        ["coral", 53, 45, 2, 100],
        ["open_water", 72, 26, 2, 100],
        ["rock", 27, 71, 2, 100],
        ["sand", 35, 42, 23, 100],
        ["seaweed", 42, 51, 7, 100],
    ], widths=[1.4, 1.1, 1.1, 1.1, 1.1])
    add_figure(doc, figs["cleaning"], "图 1  原始数据质量审查统计。clean 表示直接保留样本，reject 表示建议剔除，review 表示建议人工复核。")
    para(doc, "处理流程包括四步：第一，将通过审查的 clean 图片保留到 `data/raw_clean`；第二，按照严格类别定义重新检索并筛选替代图片，保存到 `data/raw_added`；第三，合并 `raw_clean + raw_added` 生成 `data/raw_final`；第四，按 80/20 划分得到 `data/train` 与 `data/test`。最终数据集仍保持五类平衡：每类 100 张，共 500 张；训练集 400 张，每类 80 张；测试集 100 张，每类 20 张。")
    para(doc, "数据质量审查显著提升了实验可靠性。特别是 rock、sand 与 seaweed 三类原始数据中存在较多非水下、类别主体不纯或质量不足的样本，如果直接使用会夸大或扭曲模型表现。重建后的干净平衡数据集使模型比较更接近真实任务，也使后续伪装质量评价更有意义。")

    add_heading(doc, "3. 系统总体架构", 1)
    para(doc, "系统完整流程为：Input underwater image → Preprocessing → Feature extraction / CNN inference → Environment classification → Camouflage strategy selection → Top-1 pattern generation → Probability-blended pattern generation → Grad-CAM interpretation → Camouflage quality evaluation → Gradio Web Demo。分类模块既包含传统算法，也包含 CNN 与迁移学习模型；生成模块同时提供硬分类 top-1 策略和软概率融合策略；评价模块从分类准确率与视觉相似度两个层面衡量系统效果。")
    add_figure(doc, figs["architecture"], "图 2  系统总体架构。系统由输入、预处理、分类、伪装图案生成、可解释分析、质量评价与 Web Demo 组成。", width=6.5)

    add_heading(doc, "4. 算法与方法设计", 1)
    add_heading(doc, "4.1 手工特征与传统模型", 2)
    para(doc, "传统模型使用 13 维手工特征，覆盖 RGB 均值、HSV 均值、green_ratio、blue_ratio、yellow_brown_ratio、edge_density、gray_variance、laplacian_variance 与 direction_score。颜色特征主要用于区分 sand、open_water 与 seaweed；边缘密度和纹理方差有助于区分 rock 与 coral；方向性特征用于辅助识别 seaweed 中较常见的条带状或方向性植物结构。")
    para(doc, "Rule-based baseline 基于人工阈值规则，作为最低基线。KNN 在 13 维特征空间中根据距离相似性分类；Decision Tree 通过树结构学习可解释划分规则；Random Forest 由多棵决策树集成，降低单棵树对噪声和局部划分的敏感性。传统方法速度快、解释性强，但表达能力受限于手工特征是否充分。")
    add_heading(doc, "4.2 SmallCNN 与迁移学习", 2)
    para(doc, "SmallCNN 从头训练，输入图像尺寸为 128，训练集 400 张，测试集 100 张，epochs 为 30，batch_size 为 16，learning_rate 为 0.001。与手工特征相比，CNN 能自动学习局部边缘、颜色组合、纹理块和更高层语义模式，因此更适合处理复杂水下图像。")
    para(doc, "迁移学习使用 ResNet18 与 MobileNetV2，输入图像尺寸为 224，epochs 为 15，batch_size 为 16，learning_rate 为 0.0005，freeze_backbone=False。迁移学习利用 ImageNet 预训练视觉表示，在小规模图像分类任务中通常比从头训练更稳定。MobileNetV2 的结构更轻量，深度可分离卷积使其在准确率和计算成本之间具有较好平衡。")
    add_heading(doc, "4.3 Grad-CAM 与概率融合伪装图案", 2)
    para(doc, "Grad-CAM 用于解释 CNN 预测。它基于目标类别对最后卷积层特征图的梯度，计算不同通道的重要性权重，并生成热力图叠加到输入图像上。对于本项目而言，Grad-CAM 不仅用于模型可解释性，也用于检查模型是否关注到真实背景区域，而不是错误地关注水印、边缘或单一动物主体。")
    para(doc, "Top-1 pattern 是硬分类策略，即只根据最高概率类别生成对应程序化纹理。Probability-blended pattern 是软策略，使用 CNN 输出概率对多个类别图案进行加权融合：")
    para(doc, "**Final Pattern = Σ p_i × Pattern_i**", align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "其中 `p_i` 为 CNN 对第 i 类的预测概率，`Pattern_i` 为该类别对应的程序化纹理图案。真实海底环境常常是混合背景，例如岩石上覆盖少量藻类、沙底中混有礁石、珊瑚背景中存在开阔水体。因此，概率混合纹理比纯 top-1 选择更符合混合场景的直觉，但也可能削弱某些类别的结构纹理。")
    add_heading(doc, "4.4 伪装质量评价", 2)
    para(doc, "分类准确率只能回答环境类别是否识别正确，不能评价生成图案是否与背景视觉相似。因此系统加入了伪装质量评价指标：Color Distance 越低越好，Histogram Correlation 越高越好，Texture Variance Difference 越低越好，Edge Density Difference 越低越好，Composite Quality Score 越高越好。综合分数并不是人类感知真实值，而是课程项目中用于比较 top-1 与 blended 策略的启发式评价。")

    add_heading(doc, "5. 实验设置", 1)
    add_table(doc, "表 3  实验设置", ["模块", "设置"], [
        ["数据集", "重建后的 data/raw_final，共 500 张，每类 100 张；train/test = 400/100。"],
        ["传统模型", "13 维手工特征；Rule-based、KNN、Decision Tree、Random Forest。"],
        ["SmallCNN", "image_size=128，epochs=30，batch_size=16，learning_rate=0.001。"],
        ["Transfer Learning", "ResNet18 与 MobileNetV2；image_size=224，epochs=15，batch_size=16，learning_rate=0.0005，freeze_backbone=False。"],
        ["伪装评价", "100 个测试样本，比较 top1 与 blended pattern 的颜色、直方图、纹理和边缘差异。"],
    ], widths=[1.7, 4.8])

    add_heading(doc, "6. 实验结果与分析", 1)
    add_heading(doc, "6.1 分类性能对比", 2)
    add_table(doc, "表 4  最终分类结果对比", ["Method", "Feature Type", "Best Accuracy", "Final/Test Accuracy", "Notes"], [
        ["Rule-based", "Handcrafted rules", "-", "0.32", "baseline"],
        ["KNN", "13 handcrafted features", "-", "0.52", "distance-based"],
        ["Decision Tree", "13 handcrafted features", "-", "0.58", "tree-based"],
        ["Random Forest", "13 handcrafted features", "-", "0.71", "best traditional model"],
        ["SmallCNN", "learned CNN features", "0.77", "0.74", "trained from scratch"],
        ["ResNet18", "pretrained CNN features", "0.84", "0.80", "transfer learning"],
        ["MobileNetV2", "pretrained CNN features", "0.93", "0.87", "best overall model"],
    ], widths=[1.25, 1.7, 1.1, 1.25, 1.2], font_size=8.7)
    add_figure(doc, figs["accuracy"], "图 3  最终模型准确率对比。MobileNetV2 在最终测试集上取得最高 final accuracy。")
    para(doc, "结果表明，Rule-based baseline 最弱，accuracy = 0.32。KNN 与 Decision Tree 相比规则方法有所提升，但仍受限于 13 维手工特征。Random Forest 是传统方法中表现最好的模型，accuracy = 0.71，说明集成学习能在有限手工特征上获得更稳定的边界。SmallCNN 的 final accuracy = 0.74，best accuracy = 0.77，略高于传统模型，说明 CNN 自动学习的局部纹理与颜色组合优于人工阈值和浅层手工特征。")
    para(doc, "迁移学习表现最强。ResNet18 的 final accuracy 为 80%，MobileNetV2 的 final accuracy 为 87%，best accuracy 达到 93%。这表明在课程级小规模数据集上，预训练视觉表示能够有效提高泛化能力。MobileNetV2 作为最终最佳模型，也更适合未来部署到轻量化水下机器人或边缘设备原型中。需要强调的是，这些结论基于重建后的干净平衡数据集，因此比早期脏数据版本更可信。")
    add_figure(doc, figs["curves"], "图 4  SmallCNN 与迁移学习模型训练曲线。迁移学习在较少 epoch 下取得更高测试准确率。")
    add_heading(doc, "6.2 错误分析与混淆矩阵", 2)
    add_figure(doc, figs["confusion"], "图 5  MobileNetV2 混淆矩阵。sand 在最终测试集中识别最好，主要混淆集中在 coral、rock、open_water 与 rock 之间。")
    para(doc, "MobileNetV2 的分类报告显示，open_water precision 为 1.00、recall 为 0.90，sand recall 为 1.00；rock 类相对较难，precision 为 0.65、recall 为 0.75。主要原因是水下岩石、珊瑚骨架、暗色礁盘和混合背景在颜色与纹理上存在重叠；此外，部分 open_water 图像边缘可能含有海底或潜水员，容易与 rock 或 seaweed 的局部结构产生混淆。")
    add_heading(doc, "6.3 特征空间可视化", 2)
    add_figure(doc, figs["handcrafted_tsne"], "图 6  13 维手工特征的 t-SNE 可视化。手工特征能形成一定类别结构，但不同复杂海底类别仍有交叠。")
    add_figure(doc, figs["smallcnn_tsne"], "图 7  SmallCNN 特征的 t-SNE 可视化。CNN 特征相比手工特征具有更强的类间区分能力。")
    para(doc, "特征空间可视化进一步说明，手工特征在 sand 与 open_water 等颜色差异明显的类别上较有效，但对 coral、rock、seaweed 这类纹理复杂且背景混合的类别容易产生交叠。SmallCNN 学到的特征空间更能体现局部纹理和结构差异，但由于训练数据规模有限，仍存在边界不清晰的区域。")
    add_heading(doc, "6.4 Grad-CAM 可解释性", 2)
    add_figure(doc, figs["gradcam"], "图 8  Grad-CAM 案例：高置信度正确样本、低置信度正确样本与错误样本。热力图用于观察模型关注区域。", width=6.5)
    para(doc, "Grad-CAM 案例显示，高置信度正确样本中模型通常关注背景中具有代表性的纹理区域，如珊瑚结构、沙纹、海草条带或开阔水体区域。低置信度样本往往包含混合背景或局部目标干扰；错误样本则可能因为岩石与珊瑚结构相似、海草与暗色岩质背景混合，导致模型关注区域与类别判别线索不完全一致。")
    add_heading(doc, "6.5 Probability-blended Pattern Generation", 2)
    add_figure(doc, figs["blended"], "图 9  低置信度样本的 top-1 与 probability-blended pattern 对比。概率融合在混合背景中提供更平滑的颜色适应。", width=6.5)
    para(doc, "top-1 策略的优点是纹理类别明确、结构稳定；缺点是在模型置信度较低或背景混合时会做出过硬选择。blended 策略利用概率分布将多个候选图案融合，能够在颜色上更接近多类别混合背景，但也可能使 seaweed 等依赖方向性条纹的类别纹理被平滑。")
    add_heading(doc, "6.6 伪装质量评价", 2)
    add_table(doc, "表 5  Overall pattern quality", ["Pattern", "Color Dist.↓", "Hist Corr.↑", "Texture Diff.↓", "Edge Diff.↓", "Quality↑"], [
        ["blended", "0.1722", "0.4712", "0.1132", "0.1023", "0.7227"],
        ["top1", "0.2088", "0.4786", "0.0959", "0.0853", "0.7175"],
    ], widths=[1.1, 1.15, 1.15, 1.25, 1.1, 1.0])
    add_figure(doc, figs["quality_comparison"], "图 10  top-1 与 blended pattern 的整体质量指标对比。blended 的综合质量分数略高。")
    add_table(doc, "表 6  各类别 camouflage quality score", ["类别", "blended", "top1", "结论"], [
        ["coral", "0.7011", "0.6982", "blended 略好"],
        ["open_water", "0.7621", "0.7540", "blended 略好"],
        ["rock", "0.7202", "0.7178", "blended 略好"],
        ["sand", "0.7163", "0.7019", "blended 略好"],
        ["seaweed", "0.7120", "0.7142", "top1 略好"],
    ], widths=[1.4, 1.2, 1.2, 2.0])
    add_figure(doc, figs["quality_by_class"], "图 11  分类别伪装质量对比。blended 在 coral、open_water、rock、sand 上略好，top1 在 seaweed 上略好。")
    para(doc, "总体上，blended 的综合质量分数为 0.7227，top1 为 0.7175，属于 slight improvement，不能夸大为显著提升。blended 的主要优势来自更低的颜色距离：0.1722 vs 0.2088，说明概率融合改善了颜色适应性。top1 在 histogram、texture 和 edge 指标上略好，说明硬分类图案保留了更明确的结构纹理。seaweed 类中 top1 略优，可能因为海草/海藻环境依赖方向性条纹和长条结构，概率混合会削弱这类结构。")

    add_heading(doc, "7. 复杂度分析", 1)
    para(doc, "令 N = H × W 表示图像像素数，d 为手工特征维度（当前 d = 13），M 为训练样本数（当前 M = 400），T 为 RandomForest 中树的数量，h 为决策树平均深度，k 为 blended pattern 使用的 top-k 类别数量，C_in 与 C_out 分别表示卷积输入和输出通道数，K 表示卷积核大小。")
    add_table(doc, "表 7  主要模块时间复杂度", ["模块", "时间复杂度", "说明"], [
        ["Preprocessing", "O(N)", "resize、归一化等逐像素操作。"],
        ["Handcrafted feature extraction", "O(N)", "颜色、边缘、纹理与方向性统计均需扫描图像。"],
        ["Rule-based classification", "O(1)", "基于固定阈值的常数时间判断。"],
        ["KNN prediction", "O(Md)", "与训练集中 M 个样本计算 d 维距离。"],
        ["Decision Tree prediction", "O(h)", "沿树路径完成一次预测。"],
        ["Random Forest prediction", "O(Th)", "T 棵树分别预测后投票。"],
        ["Single convolution layer", "O(HW C_in K^2 C_out)", "卷积层主要计算成本。"],
        ["Pattern generation", "O(N)", "按像素生成程序化纹理。"],
        ["Probability-blended pattern", "O(kN)", "top-k 个图案逐像素加权融合。"],
        ["Quality evaluation", "O(N)", "颜色、纹理、边缘等指标需要扫描图像。"],
    ], widths=[1.9, 1.75, 2.85], font_size=8.8)
    para(doc, "CNN 与迁移学习的计算成本明显高于传统模型，尤其训练阶段需要大量卷积运算；但它们能学习更强的视觉表示，因此准确率更高。传统方法预测速度快、资源开销低，适合作为 baseline 或低算力场景下的快速原型，但表达能力有限。MobileNetV2 在准确率和轻量化之间具有较好平衡，是当前系统中最适合继续扩展的分类模型。")

    add_heading(doc, "8. Web Demo 展示", 1)
    para(doc, "`app.py` 实现了 Gradio Web Demo，界面采用 Apple-like 风格。用户上传水下背景图像后，系统输出四类核心结果：原始输入、top-1 伪装图案、probability-blended 伪装图案和 Grad-CAM 热力图；同时显示 CNN 类别概率、融合权重、运行时间与伪装质量指标。该 Demo 使课程项目从离线实验扩展为可交互系统，有助于展示完整 pipeline 的输入输出关系。")
    add_figure(doc, figs["demo"], "图 12  Web Demo 截图占位。提交前可替换为运行 `app.py` 后的真实 Gradio 页面截图。")

    add_heading(doc, "9. 局限性与改进方向", 1)
    para(doc, "第一，数据规模仍然较小。虽然最终数据集保持五类平衡并经过清洗，但每类只有 100 张图像，难以覆盖真实海洋环境中的光照、浑浊度、深度、相机参数和地区差异。第二，图案生成仍是程序化纹理，并非真实材料或真实机器人表面显示结果；当前质量指标也是启发式视觉相似度指标，不能等同于人类或动物视觉系统中的伪装效果。第三，Grad-CAM 只能提供粗粒度可解释性，不能完全证明模型真正学到了生物学或环境语义。")
    para(doc, "后续改进可以从四个方向展开：一是扩展真实水下视频数据，引入时间连续性和运动背景；二是增加更多类别，例如泥质海底、人工结构、深海热液环境等；三是使用更强的生成模型或可控纹理合成方法，使图案更接近真实水下材料；四是与真实水下机器人、可变色材料或仿真平台结合，评估不同观察距离、光照和浑浊度下的伪装效果。")

    add_heading(doc, "10. 结论", 1)
    para(doc, "本项目完成了一个完整的“墨鱼变色启发”海底自适应伪装 pipeline，而不仅是单一分类器。系统从数据清洗与重建开始，依次实现环境分类、伪装策略选择、top-1 与概率融合图案生成、Grad-CAM 可解释分析、伪装质量评价和 Gradio Web Demo 展示。数据质量审查发现原始数据中存在大量水印、非水下、AI/合成或类别不纯样本，重建后的 `raw_final` 平衡数据集显著提升了实验可靠性。")
    para(doc, "分类实验表明，传统方法中 Random Forest 最好，准确率为 71%；SmallCNN 超过传统方法，final accuracy 为 74%；迁移学习最强，其中 MobileNetV2 取得 best accuracy 0.93 和 final/test accuracy 0.87，是当前最佳模型。伪装质量评价显示，probability-blended pattern 综合质量分数略高于 top1，主要改善颜色匹配，但在纹理和边缘结构方面并非全面优于 top1。因此，本系统是一个课程级 proof-of-concept，展示了数据质量、深度学习、可解释分析和仿生伪装生成之间的完整联系，但不能声称已经达到真实墨鱼水平或可直接应用于真实水下机器人。")

    add_heading(doc, "参考文献", 1)
    refs = [
        "[1] R. R. Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization,” ICCV, 2017.",
        "[2] PyTorch, “Transfer Learning for Computer Vision Tutorial,” PyTorch Tutorials.",
        "[3] scikit-learn documentation, “train_test_split and classification metrics.”",
        "[4] OpenCV documentation, “Histogram Comparison / compareHist.”",
        "[5] Gradio documentation, “Blocks, Gallery and Image components.”",
        "[6] M. Sandler et al., “MobileNetV2: Inverted Residuals and Linear Bottlenecks,” CVPR, 2018.",
        "[7] K. He et al., “Deep Residual Learning for Image Recognition,” CVPR, 2016.",
        "[8] torchvision documentation, “Models and pre-trained weights.”",
    ]
    for r in refs:
        para(doc, r, after=4)

    footer = doc.sections[0].footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("墨鱼变色启发的海底自适应伪装系统实验报告")
    set_run_font(run, size=9, color=MUTED)
    doc.save(DOCX_PATH)


def main() -> None:
    ensure_dirs()
    figs = {}
    figs["architecture"] = generate_architecture()
    figs["cleaning"] = generate_cleaning_chart()
    figs["confusion"] = generate_confusion_matrix()
    figs["demo"] = generate_demo_placeholder()
    figs.update(copy_existing_figures())
    figs.update(generate_montages())
    build_report(figs)
    print(DOCX_PATH)


if __name__ == "__main__":
    main()
