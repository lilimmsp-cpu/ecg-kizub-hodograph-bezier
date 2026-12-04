"""Конвертує REPORT.md у Word-документ results/REPORT.docx (для подачі в статтю).

Підтримує розмітку, яка є в REPORT.md: заголовки, абзаци, списки, таблиці, рисунки з
підписами, формули ($$...$$ і $...$ — рендер у PNG через matplotlib mathtext), блоки коду, **жирний**, *курсив*, `код`, [посилання](url).

Запуск: venv\\Scripts\\python -m src.make_docx
"""
from __future__ import annotations

import hashlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

from . import config as C

SRC = C.ROOT / "REPORT.md"
OUT = C.RESULTS_DIR / "REPORT.docx"
EQ_DIR = C.RESULTS_DIR / "figures" / "equations"
FONT = "Times New Roman"
EQ_FONTSIZE = 13
FIG_WIDTH_CM = {"fig03": 14.0, "fig09": 8.0, "fig11": 12.5, "fig12": 13.0}  # решта — 16.5 см
INK = RGBColor(0x1F, 0x1F, 0x1F)



# ------------------------------------------------------------------------------------ стилі
def setup_styles(doc: Document) -> None:
    """Шрифти, розміри й відступи для тексту, заголовків, списків і підписів."""
    st = doc.styles["Normal"]
    st.font.name, st.font.size = FONT, Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    pf = st.paragraph_format
    pf.space_after, pf.line_spacing = Pt(6), 1.15
    for name, size, before, after in [("Title", 18, 0, 12), ("Heading 1", 14, 18, 8), ("Heading 2", 12, 12, 6)]:
        s = doc.styles[name]
        s.font.name, s.font.size, s.font.bold, s.font.color.rgb = FONT, Pt(size), True, INK
        rf = s.element.rPr.find(qn("w:rFonts"))
        for att in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf is not None and rf.get(qn(att)) is not None:
                del rf.attrib[qn(att)]
        s.element.rPr.rFonts.set(qn("w:ascii"), FONT)
        s.element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
        s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(after)
        s.paragraph_format.keep_with_next = True
    doc.styles["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for name in ("List Bullet", "List Bullet 2", "List Number"):
        doc.styles[name].font.name = FONT
        doc.styles[name].paragraph_format.space_after = Pt(3)


def add_page_number(section) -> None:
    """Номер сторінки по центру нижнього колонтитула (поле PAGE)."""
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


def set_margins(section, landscape: bool = False) -> None:
    """A4, поля 2.5/2.0 см; за потреби — альбомна орієнтація."""
    w, h = Cm(21.0), Cm(29.7)
    section.orientation = WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT
    section.page_width, section.page_height = (h, w) if landscape else (w, h)
    section.left_margin = section.right_margin = Cm(2.0)
    section.top_margin = section.bottom_margin = Cm(2.0)


# ------------------------------------------------------------------------------------ інлайн-розмітка
TOKEN = re.compile(r"(\*\*[^*]+\*\*|\$[^$]+\$|`[^`]+`|\[[^\]]+\]\([^)]+\)|\*[^*]+\*)")


def add_inline(p, text: str, size: float | None = None, bold: bool = False, italic: bool = False) -> None:
    """Додає текст з **жирним**, *курсивом*, `кодом`, [посиланнями] і $формулами$ у абзац."""
    for part in TOKEN.split(text):
        if not part:
            continue
        runs = []
        if part.startswith("**") and part.endswith("**"):
            runs = [(part[2:-2].replace("`", ""), dict(bold=True))]
        elif part.startswith("$") and part.endswith("$"):
            # вбудована формула — маленьке зображення в масштабі шрифту абзацу
            path = render_equation(part[1:-1], "inline_" + hashlib.md5(part.encode()).hexdigest()[:8], pad=0.01)
            h_px = plt.imread(path).shape[0]
            p.add_run().add_picture(str(path), height=Inches(h_px / 300 * (size or 12) / EQ_FONTSIZE))
            continue
        elif part.startswith("`"):
            runs = [(part[1:-1], dict(mono=True))]
        elif re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", part):          # [посилання](url), а не текст «[a, b]»
            m = re.match(r"\[([^\]]+)\]\(([^)]+)\)", part)
            label, url = m.groups()
            runs = [(label if url.endswith(".md") or label == url.split("/")[-1] else label, {})]
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            runs = [(part[1:-1], dict(italic=True))]
        else:
            runs = [(part, {})]
        for t, f in runs:
            r = p.add_run(t)
            r.bold = bold or f.get("bold", False)
            r.italic = italic or f.get("italic", False)
            if f.get("sup"):
                r.font.superscript = True
            if f.get("mono"):
                r.font.name = "Consolas"
                r.font.size = Pt((size or 12) - 1.5)
            elif size:
                r.font.size = Pt(size)


# ------------------------------------------------------------------------------------ блоки
def render_equation(tex: str, idx, pad: float = 0.04):
    """Рендерить формулу LaTeX у PNG (300 dpi) через matplotlib mathtext, шрифт STIX (близький до Times)."""
    EQ_DIR.mkdir(parents=True, exist_ok=True)
    tex = (tex.replace(r"\tfrac", r"\frac").replace(r"\big(", r"\left(").replace(r"\big)", r"\right)")
              .replace(r"\quad", r"\qquad").replace(r"\mathbb R", r"\mathbb{R}"))
    path = EQ_DIR / f"eq{idx}.png"
    fig = plt.figure(figsize=(0.01, 0.01))
    with plt.rc_context({"mathtext.fontset": "stix"}):
        fig.text(0, 0, f"${tex}$", fontsize=EQ_FONTSIZE)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=pad, transparent=False)
    plt.close(fig)
    return path


def add_table(doc: Document, rows: list[list[str]], avail_cm: float) -> None:
    """Таблиця Markdown → таблиця Word: заголовок жирний із заливкою, межі тонкі."""
    n = len(rows[0])
    t = doc.add_table(rows=len(rows), cols=n)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    for old in tblPr.findall(qn("w:tblW")):
        tblPr.remove(old)
    tw = OxmlElement("w:tblW")
    tw.set(qn("w:w"), str(int(avail_cm / 2.54 * 1440)))
    tw.set(qn("w:type"), "dxa")
    tblPr.append(tw)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    size = 9 if n <= 7 else 8
    lens = [max(len(re.sub(r"[*`$]", "", r[j])) for r in rows) for j in range(n)]
    widths = [max(L, 4) ** 0.8 for L in lens]
    widths = [avail_cm * w / sum(widths) for w in widths]
    for j, col in enumerate(t.columns):
        col.width = Cm(widths[j])
    for i, r in enumerate(rows):
        for j, cell_text in enumerate(r):
            cell = t.cell(i, j)
            cell.width = Cm(widths[j])
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            add_inline(p, cell_text.strip(), size=size, bold=(i == 0))
            if i == 0:
                sh = OxmlElement("w:shd")
                sh.set(qn("w:val"), "clear")
                sh.set(qn("w:color"), "auto")
                sh.set(qn("w:fill"), "E8EEF6")
                cell._tc.get_or_add_tcPr().append(sh)
    # заголовок таблиці повторюється на кожній сторінці
    trPr = t.rows[0]._tr.get_or_add_trPr()
    hdr = OxmlElement("w:tblHeader")
    hdr.set(qn("w:val"), "true")
    trPr.append(hdr)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def build() -> None:
    """Читає REPORT.md і будує results/REPORT.docx."""
    lines = SRC.read_text(encoding="utf-8").splitlines()
    doc = Document()
    setup_styles(doc)
    set_margins(doc.sections[0])
    add_page_number(doc.sections[0])
    avail = 17.0
    para: list[str] = []
    eq_n = 0
    i = 0

    def flush():
        if para:
            text = " ".join(s.strip() for s in para)
            p = doc.add_paragraph()
            # короткі «службові» абзаци (цитування, посилання) — без розтягування пробілів
            long_text = len(text) > 250 and not text.startswith("**")
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if long_text else WD_ALIGN_PARAGRAPH.LEFT
            add_inline(p, text)
            para.clear()

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s or s == "---" or s.startswith("<!--"):
            flush()
        elif s.startswith("```"):
            flush()
            i += 1
            while not lines[i].strip().startswith("```"):
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.left_indent = Cm(0.5)
                r = p.add_run(lines[i])
                r.font.name, r.font.size = "Consolas", Pt(8.5)
                i += 1
        elif s.startswith("# "):
            flush()
            doc.add_paragraph(s[2:], style="Title")
        elif s.startswith("## "):
            flush()
            if s.startswith("## Додаток"):
                sec = doc.add_section()
                set_margins(sec, landscape=True)
                avail = 25.7
            doc.add_paragraph(s[3:], style="Heading 1")
        elif s.startswith("### "):
            flush()
            doc.add_paragraph(s[4:], style="Heading 2")
        elif s.startswith("$$"):
            flush()
            eq_n += 1
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(render_equation(s.strip("$"), eq_n)), height=Cm(0.9))
        elif s.startswith("!["):
            flush()
            path = re.match(r"!\[[^\]]*\]\(([^)]+)\)", s).group(1)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            img = C.ROOT / path
            width = next((w for k, w in FIG_WIDTH_CM.items() if k in path), 16.5)
            p.add_run().add_picture(str(img), width=Cm(width))
            if i + 1 < len(lines) and lines[i + 1].strip().startswith("*Рис."):
                i += 1
                cap_text = lines[i].strip()
                while not cap_text.endswith("*") and i + 1 < len(lines):   # підпис на кількох рядках
                    i += 1
                    cap_text += " " + lines[i].strip()
                cap = doc.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap.paragraph_format.space_after = Pt(10)
                add_inline(cap, cap_text[1:-1], size=10, italic=True)
        elif s.startswith("*Таблиця") or (s.startswith("*") and s.endswith("*") and not s.startswith("**")):
            flush()
            p = doc.add_paragraph()
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(6)
            add_inline(p, s[1:-1], size=10.5, bold=True)
        elif s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                # розбиття за неекранованими «|»; «\|» усередині клітинки — це символ модуля
                cells = [c.replace("\\|", "|") for c in re.split(r"(?<!\\)\|", lines[i].strip()[1:-1])]
                if not all(re.fullmatch(r"\s*:?-+:?\s*", c) for c in cells):
                    rows.append(cells)
                i += 1
            add_table(doc, rows, avail)
            continue
        elif re.match(r"^\s*- ", ln):
            flush()
            level = (len(ln) - len(ln.lstrip())) // 2
            text = ln.strip()[2:]
            while i + 1 < len(lines) and lines[i + 1].startswith(" " * (2 * level + 2)) \
                    and not lines[i + 1].strip().startswith("- "):
                i += 1
                text += " " + lines[i].strip()
            p = doc.add_paragraph(style="List Bullet 2" if level else "List Bullet")
            add_inline(p, text)
        elif re.match(r"^\d+\. ", s):
            flush()
            num, text = s.split(". ", 1)
            while i + 1 < len(lines) and lines[i + 1].startswith("   ") and not lines[i + 1].strip().startswith("- "):
                i += 1
                text += " " + lines[i].strip()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.9)
            p.paragraph_format.first_line_indent = Cm(-0.6)
            p.paragraph_format.space_after = Pt(3)
            add_inline(p, f"{num}. {text}")
        else:
            para.append(s)
        i += 1
    flush()
    doc.core_properties.title = "Відтворення: Вишневський, Романенко, Кізуб (2016) — годограф QRS і крива Безьє"
    doc.save(OUT)
    print(f"Збережено {OUT}")


if __name__ == "__main__":
    build()
