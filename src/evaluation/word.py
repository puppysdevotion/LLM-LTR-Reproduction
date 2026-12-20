"""将第六章写入模板正文节。单独运行时只需 python-docx，分析器通过标准输入传入内容。"""
import io
import json
from pathlib import Path
import sys
from datetime import datetime, timezone
from copy import deepcopy
from zipfile import ZipFile, ZIP_DEFLATED

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls
from docx.shared import Pt, Cm, RGBColor

BODY, KAI, HEI = "仿宋_GB2312", "楷体_GB2312", "黑体"


def elem(tag, **attrs):
    node = OxmlElement("w:"+tag)
    for key, val in attrs.items():
        node.set(qn("w:"+key), str(val))
    return node


def style_run(run, font, size):
    run.font.size, run.font.bold = Pt(size), False
    run.font.name = "Times New Roman"
    run.font.color.rgb = RGBColor(0, 0, 0)
    fonts = run._r.get_or_add_rPr().rFonts
    fonts.set(qn("w:eastAsia"), font)
    return run


def format_p(p, align, indent=0, spacing=27):
    pf = p.paragraph_format
    pf.space_before = pf.space_after = Pt(0)
    pf.line_spacing = Pt(spacing)
    pf.first_line_indent = Pt(indent*16)
    pf.alignment = align
    pr = p._p.get_or_add_pPr()
    pr.get_or_add_ind().set(qn("w:firstLineChars"), str(indent*100))
    pr.append(elem("snapToGrid", val=0))
    pr.append(elem("overflowPunct", val=0))
    pr.append(elem("autoSpaceDE", val=0))
    pr.append(elem("autoSpaceDN", val=0))


def table(doc, caption, headers, rows, sizes):
    p = doc.add_paragraph()
    format_p(p, Align.CENTER)
    style_run(p.add_run(caption), HEI, 14)
    p.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=len(rows)+1, cols=len(headers))
    t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    borders = elem("tblBorders")
    for edge in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        borders.append(elem(edge, val="single" if edge in ("top","bottom") else "nil",
                            sz="10", color="252D32"))
    t._tbl.tblPr.append(borders)
    for k, w in enumerate(sizes):
        t.columns[k].width = Cm(w)
    for i, (row, values) in enumerate(zip(t.rows, [headers]+rows)):
        row._tr.get_or_add_trPr().append(elem("cantSplit"))
        if not i:
            row._tr.get_or_add_trPr().append(elem("tblHeader"))
        for j, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = Cm(sizes[j])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cp = cell._tc.get_or_add_tcPr()
            if not i:
                cp.append(elem("shd",val="clear",fill="E7EEF4"))
                rule = elem("tcBorders")
                rule.append(elem("bottom", val="single", sz="6", color="46535E"))
                cp.append(rule)
            elif i<len(rows):
                rule = elem("tcBorders")
                rule.append(elem("bottom", val="single", sz="4", color="D5DEE4"))
                cp.append(rule)
            pad = elem("tcMar")
            for edge, width in (("left",50),("right",50),("top",28),("bottom",28)):
                pad.append(elem(edge, w=width, type="dxa"))
            cp.append(pad)
            p = cell.paragraphs[0]
            format_p(p, (Align.CENTER if caption.startswith("表 6-3") and j<2 else Align.LEFT if j==0 else Align.RIGHT), spacing=17 if caption.startswith("表 6-1") else 19)
            p.paragraph_format.keep_with_next = i<len(rows)
            style_run(p.add_run(value), HEI if i==0 else BODY, 11 if i==0 else 11.5)


def field(p, code, value, size=16):
    for tag,param in (("fldChar","begin"),("instrText",code),("fldChar","separate"),
                      ("t",str(value)),("fldChar","end")):
        unit=style_run(p.add_run(),BODY,size)
        node=elem(tag)
        if tag=="fldChar":
            node.set(qn("w:fldCharType"),param)
        else:
            node.set(qn("xml:space"),"preserve")
            node.text=param
        unit._r.append(node)


def prose(p,text,font,base):
    import re
    for part in re.split(r"(\[\d+\]|ᵢ)",text):
        if not part:
            continue
        if part.startswith("["):
            num=part[1:-1]
            style_run(p.add_run("["),BODY,16)
            field(p,rf" REF C6Bib_{num} \h ",num)
            style_run(p.add_run("]"),BODY,16)
        elif part=="ᵢ":
            r=style_run(p.add_run("i"),BODY,16)
            r.font.subscript=True
        else:
            r=p.add_run()
            if base is not None:
                r._r.append(deepcopy(base))
            style_run(r,font,16)
            r.text=part


def bibliography(doc,num,text,url):
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    p=doc.add_paragraph()
    format_p(p,Align.LEFT,spacing=22)
    ind=p._p.pPr.get_or_add_ind()
    for key in ["firstLine","firstLineChars"]:
        ind.attrib.pop(qn("w:"+key),None)
    p.paragraph_format.left_indent=Pt(24)
    p.paragraph_format.first_line_indent=Pt(-24)
    p.paragraph_format.keep_together=True
    p.paragraph_format.space_after=Pt(6)
    style_run(p.add_run("["),BODY,14)
    p._p.append(elem("bookmarkStart",id=600+num,name=f"C6Bib_{num}"))
    field(p,r" SEQ C6Bibliography \* ARABIC ",num,14)
    p._p.append(elem("bookmarkEnd",id=600+num))
    style_run(p.add_run("] "),BODY,14)
    left,sep,right=text.partition(" DOI: ")
    action=elem("hyperlink")
    action.set(qn("r:id"),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
    if sep:
        style_run(p.add_run(left+sep),BODY,14)
        label=right.rstrip(".")
        suffix="."
    else:
        author,start,end=left.partition(". ")
        title,marker,tail=end.partition("[C]")
        style_run(p.add_run(author+start),BODY,14)
        label=title
        suffix=marker+tail
    r=style_run(p.add_run(label),BODY,14)
    action.append(r._r)
    p._p.append(action)
    style_run(p.add_run(suffix),BODY,14)


def equation(doc):
    """可编辑的 Office Math 公式（6-1），行内求和下标按常规线性排版。"""
    from docx.enum.text import WD_TAB_ALIGNMENT
    def m(tag,*nodes):
        n=OxmlElement("m:"+tag)
        for child in nodes:
            n.append(child)
        return n
    def r(text):
        x=m("t")
        x.text=text
        return m("r",x)
    def frac(a,b):
        return m("f",m("num",a),m("den",b))
    def index(letter):
        return m("sSub",m("e",r(letter)),m("sub",r("i")))
    def term(power):
        name=m("sSubSup",m("e",r("C")),m("sub",r("g")),m("sup",r(power)))
        body=m("box",m("e",r("Δ"),index("D")))
        if power=="d":
            body=frac(body,index("L"))
        return [name,r("="),frac(r("1"),r("n")),m("sSub",m("e",r("∑")),m("sub",r("i∈g"))),body]
    p=doc.add_paragraph()
    format_p(p,Align.LEFT,spacing=43)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(7.9),WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(15.75),WD_TAB_ALIGNMENT.RIGHT)
    style_run(p.add_run("\t"),BODY,14)
    p._p.append(m("oMath",*term("D"),r(",　"),*term("d")))
    style_run(p.add_run("\t（6-1）"),BODY,14)


def write_word(blocks, output, figures, template):
    source = Path(template) if template else None
    doc = Document(source) if source else Document()
    patterns = {}
    if source and len(doc.paragraphs)>44:
        for kind, idx, style in [("h1",39,"Heading 1"),("h2",42,"Heading 2"),("p",44,"Normal")]:
            ref = doc.paragraphs[idx]
            if ref.style.name == style and ref.runs:
                patterns[kind] = (deepcopy(ref._p.pPr),deepcopy(ref.runs[0]._r.rPr))
    body = doc._element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)
    sec = doc.sections[-1]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.6)
    sec.top_margin = sec.bottom_margin = Cm(3)
    sec.header_distance, sec.footer_distance, sec.gutter = Cm(1.5), Cm(2), Cm(0)
    # 删除示例节遗留的网格与各章重新起算的页码，合稿时可续前节。
    for child in list(sec._sectPr):
        if child.tag in (qn("w:docGrid"),qn("w:pgNumType")):
            sec._sectPr.remove(child)
    p = sec.footer.paragraphs[0]
    p.clear()
    format_p(p, Align.CENTER, spacing=19)
    for tag, arg in [("fldChar","begin"),("instrText"," PAGE "),("fldChar","separate"),
                     ("t","1"),("fldChar","end")]:
        r = style_run(p.add_run(), BODY, 14)
        el = elem(tag)
        if tag=="fldChar":
            el.set(qn("w:fldCharType"),arg)
        else:
            el.text = arg
        r._r.append(el)
    update = doc.settings.element.find(qn("w:updateFields"))
    if update is None:
        doc.settings.element.append(elem("updateFields", val="true"))
    else:
        update.set(qn("w:val"), "true")
    doc.core_properties.author = "LLM-LTR-Reproduction"
    doc.core_properties.last_modified_by = "LLM-LTR-Reproduction"
    doc.core_properties.title = blocks[0][1]
    doc.core_properties.subject = "深度强化学习课程研究报告"
    doc.core_properties.comments = ""
    doc.core_properties.created = doc.core_properties.modified = datetime.now(timezone.utc)
    doc.core_properties.revision = 1
    page = False
    for kind, *args in blocks:
        if kind == "page":
            page=True
            continue
        if kind == "bib":
            bibliography(doc,*args)
        elif kind == "eq":
            equation(doc)
        elif kind == "table":
            table(doc, *args)
        elif kind == "fig":
            p = doc.add_paragraph()
            format_p(p, Align.CENTER)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.keep_with_next = True
            shape = p.add_run().add_picture(str(Path(figures)/args[0]),width=Cm(15.5))
            shape._inline.docPr.set("descr",args[1])
            p = doc.add_paragraph()
            format_p(p, Align.CENTER)
            style_run(p.add_run(args[1]), HEI, 14)
        else:
            p = doc.add_paragraph()
            if kind in patterns and patterns[kind][0] is not None:
                p._p.append(deepcopy(patterns[kind][0]))
            name={"h1":"Heading 1","h2":"Heading 2","h3":"Heading 3",
                  "bibtitle":"Heading 2","p":"Normal"}[kind]
            p.style = name if name in doc.styles else "Normal"
            format_p(p, Align.JUSTIFY if kind=="p" else Align.LEFT, 0 if kind in ("h1","bibtitle") else 2)
            if kind=="h3" and name not in doc.styles:
                p._p.pPr.append(elem("outlineLvl",val=2))
            p.paragraph_format.keep_with_next = kind != "p"
            p.paragraph_format.widow_control = True
            p.paragraph_format.page_break_before = page
            page = False
            font = {"h1":HEI,"h2":KAI,"h3":BODY,"bibtitle":HEI,"p":BODY}[kind]
            prose(p,args[0],font,patterns.get(kind,[None,None])[1])
    stream = io.BytesIO()
    doc.save(stream)
    preserve = {}
    if source:
        with ZipFile(source) as z:
            for name in ("word/styles.xml","word/numbering.xml","word/theme/theme1.xml"):
                if name in z.namelist():
                    preserve[name] = z.read(name)
    with ZipFile(stream) as built, ZipFile(output,"w",ZIP_DEFLATED) as dest:
        for name in built.namelist():
            data = preserve.get(name,built.read(name))
            if name == "word/fontTable.xml":
                from lxml import etree
                tree = etree.fromstring(data)
                for entry in tree:
                    family = entry.get(qn("w:name"))
                    alternate = entry.find(qn("w:altName"))
                    if family in (BODY,KAI) and alternate is not None:
                        alternate.set(qn("w:val"), "STFangsong" if family==BODY else "STKaiti")
                data = etree.tostring(tree,encoding="UTF-8",xml_declaration=True,standalone=True)
            dest.writestr(name,data)


if __name__ == "__main__":
    write_word(**json.loads(sys.stdin.buffer.read().decode("utf-8")))
