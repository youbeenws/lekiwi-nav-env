#!/usr/bin/env python3
"""Convert thesis/draft/*.md chapters to Word files in the school form.

Form: A4, margins top 45 / bottom 40 / left-right 38 mm; chapter titles 16 pt,
section titles 14 pt, body 11 pt. Source memos 〔...〕 and '>' note lines are
dropped. Citation keys [key] are numbered [n] by first appearance in chapter
order, and a reference list (from THESIS_MASTER.md section 9) is appended.
Figure lines '[그림 n-n] caption — `figs/ko/x.png`' insert the PNG.

Run with a Python that has python-docx (system python3 here):
    python3 thesis/scripts/md_to_docx.py
Outputs: thesis/word/<chapter>.docx and thesis/word/논문_전체.docx
"""
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Mm, Pt

ROOT = Path(__file__).resolve().parents[1]          # thesis/
DRAFT = ROOT / "draft"
OUT = ROOT / "word"
FIGS = ROOT / "results" / "figs" / "ko"
ORDER = ["ch0_초록", "ch1_서론", "ch2_이론적배경", "ch3_관련연구", "ch4_플랫폼과스킬정책",
         "ch5_실패감지및복구방법", "ch6_실험및결과", "ch7_결론"]
FONT_KO, FONT_EN = "바탕", "Times New Roman"
CITE = re.compile(r"\[((?:[a-z]+(?:19|20)\d\d)(?:, *[a-z]+(?:19|20)\d\d)*)\]")
MEMO = re.compile(r"\s*〔[^〕]*〕")


def load_refs():
    master = (ROOT / "THESIS_MASTER.md").read_text()
    sec = master.split("## 9. 참고문헌", 1)[1].split("\n## 10.", 1)[0]
    refs = {}
    for line in sec.splitlines():
        m = re.match(r"- \[([a-z]+\d{4})\] (.+)$", line.strip())
        if m:
            text = re.sub(r"\.\s*\(.*\)\s*$", ".", m.group(2))
            refs[m.group(1)] = text.replace("**", "")
    return refs


def set_font(run, size=11, bold=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = FONT_EN
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), FONT_KO)


SUBSUP = re.compile(r"([_^])\{([^}]*)\}")


def add_inline(par, text, size=11, bold=False):
    """Add text with **bold** spans and _{sub} / ^{sup} scripts; backticks are dropped."""
    text = text.replace("`", "")
    for i, part in enumerate(re.split(r"\*\*", text)):
        pos = 0
        for m in SUBSUP.finditer(part):
            if m.start() > pos:
                set_font(par.add_run(part[pos:m.start()]), size, bold or i % 2 == 1)
            r = par.add_run(m.group(2))
            set_font(r, size, bold or i % 2 == 1)
            if m.group(1) == "_":
                r.font.subscript = True
            else:
                r.font.superscript = True
            pos = m.end()
        if part[pos:]:
            set_font(par.add_run(part[pos:]), size, bold or i % 2 == 1)


def setup(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.top_margin, sec.bottom_margin = Mm(45), Mm(40)
    sec.left_margin = sec.right_margin = Mm(38)
    st = doc.styles["Normal"]
    st.font.size = Pt(11)
    st.font.name = FONT_EN
    st.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT_KO)
    pf = st.paragraph_format
    pf.line_spacing = 1.5
    pf.space_after = Pt(4)


def para(doc, text="", size=11, bold=False, align=None, indent=True):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    elif indent:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Pt(11)
    add_inline(p, text, size, bold)
    return p


def add_table(doc, rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [r for r in cells if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
    ncol = max(len(r) for r in cells)
    t = doc.add_table(rows=len(cells), cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, r in enumerate(cells):
        for j in range(ncol):
            c = t.cell(i, j)
            c.text = ""
            p = c.paragraphs[0]
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_after = Pt(0)
            add_inline(p, r[j] if j < len(r) else "", 8.5, bold=(i == 0))
    doc.add_paragraph()


def convert(name, doc, cite_num, used):
    lines = (DRAFT / f"{name}.md").read_text().splitlines()
    i = 0
    first_heading = True
    while i < len(lines):
        raw = lines[i]
        line = MEMO.sub("", raw).rstrip()

        def cite(m):
            nums = []
            for k in [k.strip() for k in m.group(1).split(",")]:
                if k not in cite_num:
                    cite_num[k] = len(cite_num) + 1
                    used.append(k)
                nums.append(str(cite_num[k]))
            return "[" + ", ".join(nums) + "]"
        line = CITE.sub(cite, line)
        s = line.strip()
        i += 1
        if not s or s.startswith(">"):
            continue
        if s.startswith("|"):
            rows = [s]
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(CITE.sub(cite, MEMO.sub("", lines[i])))
                i += 1
            add_table(doc, rows)
            continue
        if s.startswith("# "):
            if not first_heading or len(doc.paragraphs) > 0:
                doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            first_heading = False
            para(doc, s[2:], 16, True, WD_ALIGN_PARAGRAPH.CENTER)
            continue
        if s.startswith("## "):
            p = para(doc, s[3:], 14, True, WD_ALIGN_PARAGRAPH.LEFT)
            p.paragraph_format.space_before = Pt(12)
            continue
        if s.startswith("### "):
            p = para(doc, s[4:], 11, True, WD_ALIGN_PARAGRAPH.LEFT)
            p.paragraph_format.space_before = Pt(6)
            continue
        m = re.match(r"\[그림 ([\d-]+)\] (.+?)(?: — `([^`]+)`)?$", s)
        if m:
            path = m.group(3)
            if path:
                img = FIGS / Path(path).name
                if img.exists():
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.add_run().add_picture(str(img), width=Mm(130))
                else:
                    para(doc, f"(그림 파일 없음: {path})", 9, False, WD_ALIGN_PARAGRAPH.CENTER)
            para(doc, f"[그림 {m.group(1)}] {m.group(2)}", 10, False, WD_ALIGN_PARAGRAPH.CENTER)
            continue
        m = re.match(r"\[표 ([\d-]+)\] (.+?)(?: — `[^`]+`)?$", s)
        if m:
            para(doc, f"[표 {m.group(1)}] {m.group(2)}", 10, False, WD_ALIGN_PARAGRAPH.CENTER)
            continue
        if re.search(r"\(\d+\.\d+\)$", s) and raw.startswith("  "):     # numbered equation
            p = para(doc, s, 11, False, WD_ALIGN_PARAGRAPH.CENTER)
            continue
        if re.match(r"[-*] ", s):
            p = para(doc, "• " + s[2:], indent=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
            p.paragraph_format.left_indent = Pt(11)
            continue
        if re.match(r"\d+\. ", s):
            p = para(doc, s, indent=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
            p.paragraph_format.left_indent = Pt(11)
            continue
        para(doc, s)


def add_refs(doc, used, refs):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    para(doc, "참고문헌", 16, True, WD_ALIGN_PARAGRAPH.CENTER)
    for n, k in enumerate(used, 1):
        p = para(doc, f"[{n}] {refs.get(k, '(서지 없음: ' + k + ')')}", 10, indent=False,
                 align=WD_ALIGN_PARAGRAPH.LEFT)
        p.paragraph_format.left_indent = Pt(22)
        p.paragraph_format.first_line_indent = Pt(-22)


def main():
    OUT.mkdir(exist_ok=True)
    refs = load_refs()
    cite_num, used = {}, []
    full = Document()
    setup(full)
    for name in ORDER:                         # numbering follows chapter order
        convert(name, full, cite_num, used)
        one = Document()
        setup(one)
        convert(name, one, dict(cite_num), [])  # same numbers in the per-chapter file
        one.save(OUT / f"{name}.docx")
    add_refs(full, used, refs)
    refs_doc = Document()
    setup(refs_doc)
    add_refs(refs_doc, used, refs)
    refs_doc.save(OUT / "참고문헌.docx")
    full.save(OUT / "논문_전체.docx")
    missing = [k for k in used if k not in refs]
    print(f"chapters {len(ORDER)}, citations {len(used)}, missing refs {missing}")
    for n, k in enumerate(used, 1):
        print(n, k)


if __name__ == "__main__":
    main()
