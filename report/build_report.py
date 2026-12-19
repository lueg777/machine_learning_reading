"""Build the Chinese reading report PDF with ReportLab.

Usage:
    python -m pip install -r requirements.txt
    python report/build_report.py
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

REPORT_DIR = Path(__file__).resolve().parent
REPO_DIR = REPORT_DIR.parent
RESULTS_DIR = REPO_DIR / "repro" / "results"
ASSETS_DIR = REPORT_DIR / "_assets"
EQ_DIR = ASSETS_DIR / "eq"
OUT_PDF = REPORT_DIR / "reading_report.pdf"

FONT_DIR = Path(r"C:\Windows\Fonts")
pdfmetrics.registerFont(TTFont("MSYH", str(FONT_DIR / "msyh.ttc")))
pdfmetrics.registerFont(TTFont("MSYHB", str(FONT_DIR / "msyhbd.ttc")))
pdfmetrics.registerFont(TTFont("MSYHL", str(FONT_DIR / "msyhl.ttc")))
pdfmetrics.registerFont(TTFont("CONSOLAS", str(FONT_DIR / "consola.ttf")))
pdfmetrics.registerFont(TTFont("TIMES", str(FONT_DIR / "times.ttf")))
pdfmetrics.registerFont(TTFont("CAMBRIA", str(FONT_DIR / "cambria.ttc")))
pdfmetrics.registerFontFamily("MSYH", normal="MSYH", bold="MSYHB", italic="MSYH", boldItalic="MSYHB")

PAGE_W, PAGE_H = A4
LEFT = RIGHT = 2.2 * cm
TOP = 2.2 * cm
BOTTOM = 2.0 * cm
FRAME_W = PAGE_W - LEFT - RIGHT

PAPER_TXT = "扩散模型的训练—采样解耦"
BLUE = colors.HexColor("#16324F")
MID_BLUE = colors.HexColor("#1F4E79")
GOLD = colors.HexColor("#C9A227")
GREY = colors.HexColor("#5B6573")
LIGHT = colors.HexColor("#F4F7FB")
BORDER = colors.HexColor("#C9D3DF")


def build_styles():
    s = getSampleStyleSheet()
    styles = {}
    styles["Body"] = ParagraphStyle(
        "Body", parent=s["BodyText"], fontName="MSYH", fontSize=10.0, leading=16.4,
        firstLineIndent=20, alignment=TA_JUSTIFY, wordWrap="CJK", spaceAfter=3,
    )
    styles["BodyNoIndent"] = ParagraphStyle(
        "BodyNoIndent", parent=styles["Body"], firstLineIndent=0,
    )
    styles["Abstract"] = ParagraphStyle(
        "Abstract", parent=styles["Body"], fontSize=9.8, leading=16.2, firstLineIndent=20,
    )
    styles["Bullet"] = ParagraphStyle(
        "Bullet", parent=styles["Body"], leftIndent=18, firstLineIndent=-9, bulletIndent=6,
        spaceAfter=2.5,
    )
    styles["H1"] = ParagraphStyle(
        "H1", fontName="MSYHB", fontSize=15.0, leading=22, textColor=BLUE,
        spaceBefore=12, spaceAfter=5, keepWithNext=1,
    )
    styles["H1Plain"] = ParagraphStyle(
        "H1Plain", parent=styles["H1"], spaceBefore=0,
    )
    styles["H2"] = ParagraphStyle(
        "H2", fontName="MSYHB", fontSize=12.0, leading=18, textColor=MID_BLUE,
        spaceBefore=9, spaceAfter=3, keepWithNext=1,
    )
    styles["H3"] = ParagraphStyle(
        "H3", fontName="MSYHB", fontSize=10.5, leading=15, textColor=colors.HexColor("#333333"),
        spaceBefore=6, spaceAfter=2, keepWithNext=1,
    )
    styles["Caption"] = ParagraphStyle(
        "Caption", fontName="MSYH", fontSize=8.6, leading=12.5, alignment=TA_CENTER,
        textColor=GREY, spaceBefore=4, spaceAfter=8, wordWrap="CJK",
    )
    styles["TableCaption"] = ParagraphStyle(
        "TableCaption", parent=styles["Caption"], spaceBefore=2, spaceAfter=3,
    )
    styles["TableCell"] = ParagraphStyle(
        "TableCell", fontName="MSYH", fontSize=8.3, leading=11.2, alignment=TA_CENTER,
        wordWrap="CJK",
    )
    styles["TableLeft"] = ParagraphStyle(
        "TableLeft", parent=styles["TableCell"], alignment=TA_LEFT,
    )
    styles["TableHeader"] = ParagraphStyle(
        "TableHeader", fontName="MSYHB", fontSize=8.3, leading=11.2, alignment=TA_CENTER,
        textColor=colors.white, wordWrap="CJK",
    )
    styles["Reference"] = ParagraphStyle(
        "Reference", fontName="MSYH", fontSize=8.6, leading=13.0, alignment=TA_JUSTIFY,
        leftIndent=18, firstLineIndent=-18, spaceAfter=1.5, wordWrap="CJK",
    )
    styles["Note"] = ParagraphStyle(
        "Note", fontName="MSYH", fontSize=9.2, leading=14.2, alignment=TA_JUSTIFY,
        leftIndent=8, rightIndent=8, firstLineIndent=0, textColor=colors.HexColor("#374151"),
        backColor=colors.HexColor("#F7F9FC"), borderColor=colors.HexColor("#DCE4EE"),
        borderWidth=0.5, borderPadding=6, spaceBefore=4, spaceAfter=7, wordWrap="CJK",
    )
    styles["Code"] = ParagraphStyle(
        "Code", fontName="CONSOLAS", fontSize=8.0, leading=11.2, alignment=TA_LEFT,
        textColor=colors.HexColor("#1F2937"), backColor=colors.HexColor("#F5F5F5"),
        borderColor=colors.HexColor("#E5E7EB"), borderWidth=0.5, borderPadding=6,
        leftIndent=6, rightIndent=6, spaceBefore=3, spaceAfter=7,
    )
    styles["EQNum"] = ParagraphStyle(
        "EQNum", fontName="MSYH", fontSize=9.5, leading=12, alignment=TA_RIGHT,
    )
    return styles


STYLES = build_styles()


class ReportDoc(BaseDocTemplate):
    def __init__(self, filename: str):
        BaseDocTemplate.__init__(
            self, filename, pagesize=A4, leftMargin=LEFT, rightMargin=RIGHT,
            topMargin=TOP, bottomMargin=BOTTOM,
            title="扩散模型的训练—采样解耦：从 DDPM 到 DDIM 与无分类器引导",
            author="机器学习课程阅读报告", subject="扩散模型系列论文阅读报告",
        )
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="normal")
        self.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=self.on_page)])
        self._heading_counter = 0

    def on_page(self, canv, doc):
        if doc.page == 1:
            self.draw_cover(canv, doc)
        else:
            self.draw_header_footer(canv, doc)

    def draw_cover(self, canv, doc):
        canv.saveState()
        canv.setFillColor(colors.white)
        canv.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)
        # top dark band
        canv.setFillColor(BLUE)
        canv.rect(0, PAGE_H - 96 * mm, PAGE_W, 96 * mm, fill=1, stroke=0)
        canv.setFillColor(GOLD)
        canv.rect(0, PAGE_H - 99 * mm, PAGE_W, 2.4 * mm, fill=1, stroke=0)
        # small label
        canv.setFillColor(colors.HexColor("#C7D8EA"))
        canv.setFont("MSYHB", 10.5)
        canv.drawString(28 * mm, PAGE_H - 37 * mm, "机器学习课程  ·  阅读报告")
        # title
        canv.setFillColor(colors.white)
        canv.setFont("MSYHB", 29)
        canv.drawString(28 * mm, PAGE_H - 60 * mm, "扩散模型的训练—采样解耦")
        canv.setFont("MSYH", 15)
        canv.drawString(28 * mm, PAGE_H - 74 * mm, "从 DDPM 到 DDIM 与无分类器引导")
        canv.setFillColor(colors.HexColor("#DDE8F4"))
        canv.setFont("MSYH", 10)
        canv.drawString(28 * mm, PAGE_H - 85 * mm, "三篇论文精读  ·  一个可复现的二维机制实验")
        # paper list
        canv.setFillColor(BLUE)
        canv.setFont("MSYHB", 11)
        canv.drawString(28 * mm, PAGE_H - 118 * mm, "阅读论文")
        papers = [
            ("DDPM", "Denoising Diffusion Probabilistic Models", "Ho, Jain & Abbeel  ·  NeurIPS 2020"),
            ("DDIM", "Denoising Diffusion Implicit Models", "Song, Meng & Ermon  ·  ICLR 2021"),
            ("CFG", "Classifier-Free Diffusion Guidance", "Ho & Salimans  ·  2022"),
        ]
        y = PAGE_H - 132 * mm
        for tag, title, venue in papers:
            canv.setFillColor(GOLD)
            canv.circle(30 * mm, y + 1.6 * mm, 1.2 * mm, fill=1, stroke=0)
            canv.setFillColor(colors.HexColor("#1F2937"))
            canv.setFont("MSYHB", 10.5)
            canv.drawString(36 * mm, y, f"{tag}  {title}")
            canv.setFillColor(GREY)
            canv.setFont("MSYH", 9)
            canv.drawString(36 * mm, y - 5.3 * mm, venue)
            y -= 18 * mm
        # bottom line and date
        canv.setStrokeColor(colors.HexColor("#D5DDE7"))
        canv.setLineWidth(0.6)
        canv.line(28 * mm, 38 * mm, PAGE_W - 28 * mm, 38 * mm)
        canv.setFillColor(GREY)
        canv.setFont("MSYH", 9.5)
        canv.drawString(28 * mm, 29 * mm, "2026 年 12 月")
        canv.drawRightString(PAGE_W - 28 * mm, 29 * mm, "提交日期：2026 年 12 月 19 日")
        canv.restoreState()

    def draw_header_footer(self, canv, doc):
        canv.saveState()
        canv.setStrokeColor(colors.HexColor("#D5DDE7"))
        canv.setLineWidth(0.45)
        y = PAGE_H - 1.55 * cm
        canv.line(LEFT, y, PAGE_W - RIGHT, y)
        canv.setFillColor(GREY)
        canv.setFont("MSYH", 8.2)
        canv.drawString(LEFT, y + 5, PAPER_TXT)
        canv.drawRightString(PAGE_W - RIGHT, y + 5, "机器学习课程阅读报告")
        canv.setLineWidth(0.45)
        canv.line(LEFT, 1.55 * cm, PAGE_W - RIGHT, 1.55 * cm)
        canv.setFont("MSYH", 8.5)
        canv.drawCentredString(PAGE_W / 2, 1.05 * cm, f"第 {doc.page} 页")
        canv.restoreState()

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name in ("H1", "H2"):
            level = 0 if flowable.style.name == "H1" else 1
            text = flowable.getPlainText()
            self._heading_counter += 1
            key = f"sec{self._heading_counter}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, level=level, closed=False)
            self.notify("TOCEntry", (level, text, self.page))


MATH_GLYPH_RE = re.compile(r"(?:ᾱ|[A-Za-zα-ωΑ-Ω][\u0300-\u036f]+)")


def fix_glyphs(text: str) -> str:
    """Wrap glyphs missing from Microsoft YaHei in a supporting font."""
    text = MATH_GLYPH_RE.sub(lambda m: f'<font name="TIMES">{m.group(0)}</font>', text)
    return text.replace("∅", '<font name="CAMBRIA">∅</font>')


def P(text, style="Body"):
    return Paragraph(fix_glyphs(text), STYLES[style])


def H1(text):
    return [P(text, "H1"), HRFlowable(width="100%", thickness=0.7, color=GOLD, spaceBefore=1, spaceAfter=6)]


def H2(text):
    return P(text, "H2")


def bullet(text):
    return Paragraph(text, STYLES["Bullet"], bulletText="•")


def note(text):
    return P(text, "Note")


def eq(latex: str, number: int):
    EQ_DIR.mkdir(parents=True, exist_ok=True)
    path = EQ_DIR / f"eq{number:02d}.png"
    fig = plt.figure(figsize=(0.01, 0.01))
    plt.rcParams["mathtext.fontset"] = "cm"
    fig.text(0, 0, f"${latex}$", fontsize=14, color="black")
    fig.savefig(path, dpi=300, transparent=False, facecolor="white", bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    w_px, h_px = PILImage.open(path).size
    scale = 72.0 / 300.0
    width = w_px * scale
    height = h_px * scale
    max_w = FRAME_W - 2.1 * cm
    max_h = 78.0
    factor = min(1.0, max_w / width, max_h / height)
    width *= factor
    height *= factor
    img = RLImage(str(path), width=width, height=height)
    img.hAlign = "CENTER"
    t = Table([[img, P(f"({number})", "EQNum")]], colWidths=[FRAME_W - 1.65 * cm, 1.65 * cm])
    t.setStyle(TableStyle([
        ("ALIGN", (0, 0), (0, 0), "CENTER"),
        ("ALIGN", (1, 0), (1, 0), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
    ]))
    return KeepTogether([Spacer(1, 2), t, Spacer(1, 5)])


def make_table(rows, widths, header=True):
    data = []
    for ri, row in enumerate(rows):
        cells = []
        for ci, cell in enumerate(row):
            if header and ri == 0:
                style = "TableHeader"
            elif ci == 0:
                style = "TableLeft"
            else:
                style = "TableCell"
            cells.append(P(str(cell), style))
        data.append(cells)
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="CENTER")
    cmds = [
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
    ]
    if header:
        cmds += [
            ("BACKGROUND", (0, 0), (-1, 0), MID_BLUE),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ]
    else:
        cmds += [("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, LIGHT])]
    t.setStyle(TableStyle(cmds))
    return t


def table_block(caption, rows, widths, keep=True):
    cap = P(caption, "TableCaption")
    tb = make_table(rows, widths)
    if keep:
        return KeepTogether([cap, Spacer(1, 1), tb, Spacer(1, 8)])
    return [cap, Spacer(1, 1), tb, Spacer(1, 8)]


def figure_block(path: Path, caption: str, width_cm: float = 15.8):
    w_px, h_px = PILImage.open(path).size
    width = width_cm * cm
    height = width * h_px / w_px
    img = RLImage(str(path), width=width, height=height)
    img.hAlign = "CENTER"
    return KeepTogether([Spacer(1, 3), img, P(caption, "Caption")])


def load_metrics():
    with open(RESULTS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        return json.load(f)


def fmt(x, digits=4):
    return f"{x:.{digits}f}"


def main():
    METRICS = load_metrics()
    cfg_rows = {round(r["w"], 2): r for r in METRICS["cfg"]}
    ddpm_ddim = METRICS["ddpm_vs_ddim"]
    ddpm = {r["steps"]: r for r in ddpm_ddim if r["method"] == "DDPM"}
    ddim = {r["steps"]: r for r in ddpm_ddim if r["method"] == "DDIM"}
    eta = {(r["eta"], r["steps"]): r for r in METRICS["eta_sweep"]}
    condq = {r["steps"]: r for r in METRICS["conditional_quality"]}
    consistency = {r["steps"]: r["labels"] for r in METRICS["consistency"]}

    # consistency: pairwise mode-label agreement against 400-step reference
    ref = consistency[400]
    consistency_agreement = {}
    for s, labels in consistency.items():
        consistency_agreement[s] = sum(a == b for a, b in zip(labels, ref)) / len(ref)

    story = []
    story.append(PageBreak())  # page 1 is drawn by draw_cover

    # ---------------- abstract ----------------
    story.append(P("摘要", "H1Plain"))
    story.append(HRFlowable(width="100%", thickness=0.7, color=GOLD, spaceBefore=1, spaceAfter=7))
    story.append(P(
        "本文围绕扩散模型的一条核心设计线索——训练目标与采样过程可以解耦——精读 Ho 等人（2020）的 "
        "DDPM、Song 等人（2021）的 DDIM 与 Ho 和 Salimans（2022）的无分类器引导（CFG）。DDPM 将生成建模为"
        "逐步去噪的变分推断，用简化的噪声预测损失训练网络；DDIM 在不改变训练目标的前提下构造非马尔可夫前向族，"
        "并调整采样更新，从而以更少步数获得接近甚至更好的样本；CFG 则通过条件丢弃训练单一网络，在采样时外推"
        "条件与无条件噪声预测，实现无需额外分类器的引导。本文梳理三者的数学形式、实验证据与实现假设，核对论文中"
        "的关键数值、比较基线和表述不一致之处；并在一个 8 高斯混合的二维任务上进行了仅用于机制验证的小规模实验，"
        "复现了 DDIM 在少步数下的优势、固定初始噪声的一致性，以及引导强度增大时样本多样性与分布匹配的权衡。"
        "报告明确区分原文结果与本地验证，不将二维实验外推为 CIFAR-10/ImageNet 的复现。",
        "Abstract",
    ))
    story.append(Spacer(1, 5))
    story.append(P(
        "<b>关键词：</b>扩散模型；DDPM；DDIM；无分类器引导；生成模型；采样加速",
        "BodyNoIndent",
    ))
    story.append(PageBreak())

    # ---------------- TOC ----------------
    story.append(P("目录", "H1Plain"))
    story.append(HRFlowable(width="100%", thickness=0.7, color=GOLD, spaceBefore=1, spaceAfter=7))
    toc = TableOfContents()
    toc.levelStyles = [
        ParagraphStyle(
            "TOCLevel0", fontName="MSYH", fontSize=9.5, leading=11.2, leftIndent=0,
            firstLineIndent=0, spaceBefore=0.4, textColor=colors.HexColor("#1F2937"),
        ),
        ParagraphStyle(
            "TOCLevel1", fontName="MSYH", fontSize=8.6, leading=9.4, leftIndent=18,
            firstLineIndent=0, spaceBefore=0, textColor=GREY,
        ),
    ]
    toc.dotsMinLevel = 0
    story.append(toc)
    story.append(PageBreak())

    # ---------------- 1 introduction ----------------
    story += H1("1  引言")
    story.append(P(
        "生成模型的目标是学习数据分布 p(x) 并从中采样。变分自编码器通过隐变量和近似后验最大化证据下界 [13]，"
        "生成对抗网络通过判别器与生成器的博弈学习隐式分布 [14]。扩散模型走的是另一条路线：先定义一个固定的前向"
        "加噪过程，把数据逐步破坏成简单噪声；再训练一个网络学习逆向去噪过程，把采样拆成许多小步骤 [1,2]。这种"
        "做法避免了对抗训练的不稳定，也绕开了 VAE 单一隐变量的表达瓶颈，但代价是采样通常需要数百到上千次网络前向。"
    ))
    story.append(P(
        "本报告选择的三篇论文恰好对应扩散模型发展中的三个关键环节。Ho 等人提出的 DDPM 把扩散模型做成一个可稳定"
        "训练、样本质量可与 GAN 竞争的系统，其简化噪声预测目标成为后续工作的共同基础 [2]。Song 等人的 DDIM 指出"
        "DDPM 的训练目标只依赖边缘分布，因此可以构造一族共享边缘的非马尔可夫前向过程，在不重新训练的前提下改变"
        "采样轨迹 [3]。Ho 和 Salimans 的 CFG 则把引导从“额外训练一个带噪分类器”推广为“同一网络内条件与无条件"
        "预测的线性外推”，成为条件生成中最常用的推理时控制手段之一 [8]。"
    ))
    story.append(P(
        "贯穿三篇论文的问题是：<b>训练目标约束的是什么？采样过程又能改变什么？</b>DDPM 定义了训练目标与反向马尔可夫"
        "链；DDIM 证明训练目标只约束边缘分布，采样可以改走非马尔可夫路径；CFG 进一步在推理时改变条件分布本身。"
        "理解这三层“解耦”，比单独记住三个算法更能解释后续采样器、蒸馏与引导方法为何能够组合。"
    ))
    story.append(P(
        "本文的阅读方法是：先逐节推导论文中的关键公式，再核对实验表格中的数值、基线设置和评估协议，最后用一个"
        "二维高斯混合任务做小规模机制验证。需要特别说明，本地实验只用于检查三个机制是否按论文描述的方向起作用，"
        "不是在 CIFAR-10 或 ImageNet 上复现论文结果；报告中的论文数值均注明出处，本地数值均来自本仓库的可复现代码。"
    ))

    # ---------------- 2 unified view ----------------
    story += H1("2  统一视角：扩散模型在训练什么、采样改变什么")
    story.append(H2("2.1  前向过程、逆向过程与噪声预测"))
    story.append(P(
        "给定数据 x<sub>0</sub> ~ q(x)，扩散模型引入潜变量 x<sub>1</sub>, …, x<sub>T</sub>。前向过程是一个固定的"
        "马尔可夫加噪链，每一步只加少量高斯噪声；当 T 足够大时，x<sub>T</sub> 近似为标准高斯。逆向过程则由参数为 θ "
        "的网络建模，从高斯噪声出发逐步去噪。训练时最大化似然等价于最小化负对数似然的上界（证据下界，ELBO），"
        "而 ELBO 可以分解为若干时间步的 KL 散度之和。"
    ))
    story.append(P(
        "为了更直接地训练，DDPM 将网络参数化为“预测噪声”而非直接预测均值：若 x<sub>t</sub> = √ᾱ<sub>t</sub>x<sub>0</sub> "
        "+ √(1−ᾱ<sub>t</sub>)ε，则网络输出 ε<sub>θ</sub>(x<sub>t</sub>, t) 去逼近 ε。这个参数化把每个时间步的"
        "去噪问题统一成一个噪声回归问题，目标函数简单、梯度稳定，并且与去噪分数匹配有联系：在给定时间步下，"
        "噪声预测与数据分布的分数（score）只差一个与 ᾱ<sub>t</sub> 有关的系数。"
    ))
    story.append(P(
        "这里有一个对后文至关重要的观察：在使用简化损失时，训练目标只通过边缘分布 q(x<sub>t</sub>|x<sub>0</sub>) "
        "依赖前向过程，而不依赖联合分布 q(x<sub>1:T</sub>|x<sub>0</sub>) 的具体分解方式。只要不同前向过程共享相同的"
        "边缘分布，它们就对应同一个（或只差常数项的）训练目标。DDIM 正是利用这一点，在不改变网络和损失的情况下更换"
        "采样所用的联合分布。"
    ))
    story.append(H2("2.2  三篇论文改变的层次"))
    rows = [
        ["方法", "改变的位置", "训练目标", "采样 / 控制", "额外成本"],
        ["DDPM", "前向与逆向马尔可夫链", "L<sub>simple</sub> 噪声预测", "反向链逐步采样，T 步", "无"],
        ["DDIM", "前向联合分布（非马尔可夫）", "与 DDPM 相同", "确定性 / η 插值，任意子序列 τ", "无（复用权重）"],
        ["CFG", "条件与无条件建模", "条件训练，并以 p<sub>uncond</sub> 丢弃条件", "每步两次前向并外推", "每步约 2× 计算"],
    ]
    story.append(table_block(
        "表 1  DDPM、DDIM 与 CFG 改变的层次对比。三者都围绕同一类噪声预测网络，但分别在训练目标、采样轨迹和推理时条件分布上做文章。",
        rows, [2.0 * cm, 3.5 * cm, 4.6 * cm, 4.5 * cm, 2.0 * cm],
    ))
    story.append(P(
        "表 1 也说明“解耦”并非没有代价。DDIM 改变采样轨迹后，少步数下会引入离散化误差；CFG 不需要额外分类器，"
        "但每步要评估两次网络，且引导强度会改变样本分布的多样性。三篇论文的共同贡献，是把原来绑在一起的设计变量"
        "拆开，并分别回答“训练什么”“怎么走”“往哪个条件分布走”。"
    ))

    # ---------------- 3 DDPM ----------------
    story += H1("3  DDPM：稳定的训练目标与昂贵的反向链")
    story.append(H2("3.1  前向加噪过程"))
    story.append(P(
        "DDPM 选择线性方差表 β<sub>1</sub>, …, β<sub>T</sub>，原文实验取 T = 1000、β<sub>t</sub> 从 10<sup>−4</sup> "
        "线性增加到 0.02。记 α<sub>t</sub> = 1−β<sub>t</sub>，ᾱ<sub>t</sub> = ∏<sub>s=1</sub><sup>t</sup> α<sub>s</sub>。"
        "单步前向过程为"
    ))
    story.append(eq(r"q(x_t\mid x_{t-1})=\mathcal{N}\left(\sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\right)", 1))
    story.append(P("由于每一步都是高斯线性变换，任意时刻的边缘分布有闭式："))
    story.append(eq(r"q(x_t\mid x_0)=\mathcal{N}\left(\sqrt{\bar{\alpha}_t}\,x_0,\ (1-\bar{\alpha}_t)I\right)", 2))
    story.append(P(
        "式 (2) 意味着训练时不必真的迭代加噪 1000 次：给定 x<sub>0</sub> 和 t，可以直接采样 x<sub>t</sub>。这也是"
        "扩散模型训练高效的原因之一。随着 t 增大，ᾱ<sub>t</sub> 衰减，信号被噪声淹没；T 足够大时 q(x<sub>T</sub>) "
        "接近标准高斯，采样可以从这个简单先验开始。"
    ))
    story.append(H2("3.2  逆向过程与变分下界"))
    story.append(P(
        "逆向过程被建模为高斯马尔可夫链："
    ))
    story.append(eq(r"p_\theta(x_{t-1}\mid x_t)=\mathcal{N}\left(\mu_\theta(x_t,t),\ \sigma_t^2 I\right)", 3))
    story.append(P(
        "在 DDPM 的原始设定中，方差 σ<sub>t</sub><sup>2</sup> 是固定的（取 β<sub>t</sub> 或后验方差 β̃<sub>t</sub>），"
        "网络只学习均值。对给定 x<sub>0</sub> 和 x<sub>t</sub>，真实后验 q(x<sub>t−1</sub>|x<sub>t</sub>,x<sub>0</sub>) "
        "也是高斯；把两个高斯之间的 KL 散度展开，最小化变分下界就可以写成对噪声预测的回归。DDPM 进一步把均值参数化为"
    ))
    story.append(eq(r"\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,\epsilon_\theta(x_t,t)\right)", 4))
    story.append(P(
        "式 (4) 的直观含义是：网络先预测 x<sub>t</sub> 中的噪声，再从 x<sub>t</sub> 中减去与噪声水平成比例的项，"
        "得到去噪后的均值。固定方差的处理让训练目标非常简洁；后续 iDDPM 等工作再通过学习方差或改进噪声调度提升"
        "似然与样本质量 [7]。"
    ))
    story.append(H2("3.3  简化训练目标"))
    story.append(P(
        "原始变分下界对不同时间步有不同权重。DDPM 发现，去掉这些权重、对 t 做均匀采样，反而能得到更好的样本质量。"
        "最终使用的简化目标为"
    ))
    story.append(eq(r"\mathcal{L}_{\mathrm{simple}}(\theta)=\mathbb{E}_{t,x_0,\epsilon}\left[\left\|\epsilon-\epsilon_\theta\left(\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\epsilon,\ t\right)\right\|^2\right]", 5))
    story.append(P(
        "其中 t 在 1, …, T 上均匀采样，ε ~ N(0,I)。式 (5) 是一个加权的变分下界（去掉了与 t 有关的系数），"
        "但保留了对每个时间步的去噪要求：网络必须能在所有噪声水平上从含噪样本预测所加的噪声。这个目标不涉及"
        "前向链的联合结构，只使用边缘 q(x<sub>t</sub>|x<sub>0</sub>)；这一点是 DDIM 能够复用训练结果的理论前提。"
    ))
    story.append(H2("3.4  采样算法"))
    story.append(P(
        "训练完成后，从 x<sub>T</sub> ~ N(0,I) 出发，对 t = T, …, 1 逐步采样："
    ))
    story.append(eq(r"x_{t-1}=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\,\epsilon_\theta(x_t,t)\right)+\sigma_t z", 6))
    story.append(P(
        "其中 z ~ N(0,I)（最后一步可令 z=0），σ<sub>t</sub><sup>2</sup> 取 β<sub>t</sub> 或后验方差 "
        "β̃<sub>t</sub> = β<sub>t</sub>(1−ᾱ<sub>t−1</sub>)/(1−ᾱ<sub>t</sub>)。T = 1000 时，生成一张图需要 1000 次"
        "网络前向；每一步都引入新的随机噪声，因此 DDPM 的采样是随机的，且给定同一个 x<sub>T</sub> 时不同轨迹会产生"
        "不同的细节。"
    ))
    story.append(H2("3.5  实验证据与边界"))
    story.append(P(
        "DDPM 在 CIFAR-10 无条件生成上报告 Inception Score（IS）9.46 ± 0.11、FID 3.17；这个 FID 是相对训练集计算的，"
        "作者也报告相对测试集的 FID 为 5.24。测试集 NLL 不高于 3.75 bits/dim（括号内 3.72），处于当时有竞争力的水平，"
        "但并非似然最优。表 2 给出参数化与目标函数的消融，说明“ε 预测 + 简化损失”是样本质量提升的主要来源。"
    ))
    rows = [
        ["目标 / 参数化", "IS ↑", "FID ↓"],
        ["μ̃ 预测，L，固定各向同性 Σ", "8.06 ± 0.09", "13.22"],
        ["ε 预测，L，固定各向同性 Σ", "7.67 ± 0.13", "13.51"],
        ["ε 预测，L<sub>simple</sub>", "9.46 ± 0.11", "3.17"],
        ["ε 预测，L，学习对角 Σ", "不稳定", "不稳定"],
    ]
    story.append(table_block(
        "表 2  DDPM 在 CIFAR-10 上的参数化与训练目标消融（数据来自原文表 2；学习对角协方差在本设定下训练不稳定）。",
        rows, [8.2 * cm, 3.2 * cm, 2.8 * cm],
    ))
    rows = [
        ["数据集 / 模型", "IS ↑", "FID ↓", "备注"],
        ["CIFAR-10，L<sub>simple</sub>", "9.46 ± 0.11", "3.17", "训练集 FID；测试集 5.24；NLL ≤ 3.75（3.72）"],
        ["LSUN Bedroom 256，L<sub>simple</sub>", "—", "6.36", "标准模型"],
        ["LSUN Bedroom 256，L<sub>simple</sub>，大模型", "—", "4.90", "更大模型"],
        ["LSUN Church 256，L<sub>simple</sub>", "—", "7.89", "标准模型"],
        ["LSUN Cat 256，L<sub>simple</sub>", "—", "19.75", "标准模型"],
    ]
    story.append(table_block(
        "表 3  DDPM 的主要样本质量结果。LSUN 数值来自原文表 3；CIFAR-10 的 NLL 与 FID 参考集说明来自原文第 4 节。",
        rows, [6.2 * cm, 2.0 * cm, 2.0 * cm, 4.4 * cm],
    ))
    story.append(P(
        "DDPM 还给出一个压缩视角：在 CIFAR-10 上，最高质量模型的率-失真点为 rate 1.78 bits/dim、distortion 1.97 bits/dim，"
        "对应 [0,255] 标度下 RMSE 0.95；作者指出大量码率花在感知上不可见的细节上。这一分析更多是概念性的，"
        "因为最优编码仍依赖不可处理的最小随机编码。"
    ))
    story.append(P(
        "评价 DDPM 时需要区分三件事：<b>训练是否稳定</b>、<b>样本质量是否好</b>、<b>采样是否高效</b>。DDPM 在"
        "前两项上有力，但第三项是明显短板；这也成为 DDIM 的直接动机。此外，固定方差、固定调度和 U-Net 结构都是"
        "原论文的实验选择，后续工作在这些点上做改进，并不意味着 DDPM 的核心目标被推翻。"
    ))

    # ---------------- 4 DDIM ----------------
    story += H1("4  DDIM：不改训练目标，改采样轨迹")
    story.append(H2("4.1  从马尔可夫链到非马尔可夫前向族"))
    story.append(P(
        "DDPM 的逆向采样必须按 T 步走，原因之一是它假设前向过程是马尔可夫链，逆向过程也必须逐步对应。DDIM 的出发点"
        "是：训练目标 L<sub>γ</sub> 只依赖边缘 q(x<sub>t</sub>|x<sub>0</sub>)，而不依赖前向联合分布的具体形式。"
        "因此，可以构造一族非马尔可夫的前向过程 q<sub>σ</sub>，让它们在每个 t 的边缘分布与 DDPM 相同，但条件分布"
        "不同。"
    ))
    story.append(P(
        "DDIM 原文用 α<sub>t</sub> 表示累积乘积，即 α<sub>t</sub> = ∏<sub>s=1</sub><sup>t</sup>(1−β<sub>s</sub>)，"
        "相当于 DDPM 记号中的 ᾱ<sub>t</sub>。为避免混淆，本节沿用 DDIM 原文的记法。其前向族定义为"
    ))
    story.append(eq(r"q_\sigma(x_{t-1}\mid x_t,x_0)=\mathcal{N}\left(\sqrt{\alpha_{t-1}}x_0+\sqrt{1-\alpha_{t-1}-\sigma_t^2}\,\frac{x_t-\sqrt{\alpha_t}x_0}{\sqrt{1-\alpha_t}},\ \sigma_t^2 I\right)", 7))
    story.append(P(
        "其中 σ<sub>t</sub> 是一组自由参数；t=1 时令 σ<sub>1</sub>=0，使 q<sub>σ</sub>(x<sub>0</sub>|x<sub>1</sub>,x<sub>0</sub>) "
        "成为以 x<sub>0</sub> 为均值的退化高斯。可以验证，这样定义的联合分布其边缘仍是 q(x<sub>t</sub>|x<sub>0</sub>)，"
        "与 DDPM 完全一致。由于边缘相同，变分目标 J<sub>σ</sub> 与 DDPM 的 L<sub>γ</sub> 只差一个与模型无关的常数："
    ))
    story.append(eq(r"J_\sigma(\theta)=L_\gamma(\theta)+C(\sigma)", 8))
    story.append(P(
        "式 (8) 是 DDIM 的核心结论（原文 Theorem 1）：只要 σ 固定，不同 σ 对应的最优解相同，所以可以直接复用 DDPM "
        "训练好的 ε<sub>θ</sub>，只改变采样公式。这里的“复用”指权重与训练目标可复用，而不是说不同 σ 的采样结果"
        "相同；采样轨迹仍随 σ 改变。"
    ))
    story.append(H2("4.2  广义采样公式与 η 插值"))
    story.append(P(
        "把式 (7) 的后验代入逆向采样，得到 DDIM 的更新："
    ))
    story.append(eq(r"x_{t-1}=\sqrt{\alpha_{t-1}}\frac{x_t-\sqrt{1-\alpha_t}\,\epsilon_\theta(x_t,t)}{\sqrt{\alpha_t}}+\sqrt{1-\alpha_{t-1}-\sigma_t^2}\,\epsilon_\theta(x_t,t)+\sigma_t\epsilon_t", 9))
    story.append(P(
        "当 σ<sub>t</sub> = 0 时，更新中没有随机项，给定 x<sub>t</sub> 后 x<sub>t−1</sub> 完全确定，这就是通常所说的"
        "DDIM；当 σ<sub>t</sub> 取 DDPM 的后验标准差时，更新退化为 DDPM 的随机采样。DDIM 原文常用参数 η 统一两者："
    ))
    story.append(eq(r"\sigma_t(\eta)=\eta\sqrt{\frac{1-\alpha_{t-1}}{1-\alpha_t}}\sqrt{1-\frac{\alpha_t}{\alpha_{t-1}}}", 10))
    story.append(P(
        "η=0 为确定性 DDIM，η=1 为 DDPM 的随机采样；η 在中间时可在“确定性”和“随机性”之间插值。更重要的是，采样"
        "不必走完 T 步：可以选择任意递增子序列 τ = (τ<sub>1</sub>, …, τ<sub>S</sub>) 作为时间网格，直接用同一个"
        "ε<sub>θ</sub> 在这 S 步上迭代。这样，训练时的 T 与采样时的 S 被解耦，S 可以远小于 T。"
    ))
    story.append(H2("4.3  与神经 ODE 的联系"))
    story.append(P(
        "把确定性 DDIM 的更新改写并取连续极限，可以得到一个常微分方程。令 x̄ = x/√α、σ = √((1−α)/α)，DDIM 的"
        "迭代可以看作该 ODE 的欧拉离散："
    ))
    story.append(eq(r"\frac{d\bar{x}(t)}{d\sigma(t)}=\epsilon_\theta^{(t)}\left(\frac{\bar{x}(t)}{\sqrt{\sigma^2(t)+1}}\right)", 11))
    story.append(P(
        "原文 Proposition 1 进一步说明，式 (11) 与 Song 等人提出的方差爆炸型 SDE 的概率流 ODE 等价 [5]。这把 DDIM "
        "从“一个采样技巧”提升为“扩散模型的确定性概率流”；也解释了为什么固定初始噪声 x<sub>T</sub> 时，改变步数"
        "或 η 后高层面貌仍然一致，以及为什么可以对潜变量做插值或反向编码。需要注意，ODE 视角描述的是确定性极限；"
        "当 S 很小时，欧拉离散误差仍会改变样本，不能把“等价”理解为“任意步数下结果相同”。"
    ))
    story.append(H2("4.4  实验证据：少步数加速与一致性"))
    story.append(P(
        "DDIM 原文在 CIFAR-10 和 CelebA 64×64 上，用同一个训练好的 DDPM 网络比较不同 S 与 η。表 4 摘录关键 FID："
        "少步数时 η=0 的 DDIM 明显优于 η=1 的 DDPM；S=10 时 CIFAR-10 从 41.07 降到 13.36，S=20 时从 18.36 降到 6.84。"
        "随着 S 增大，两者差距缩小；但在 S=1000 时，σ̂ 设定的 FID（CIFAR-10 3.17、CelebA 3.26）仍好于 η=0 的 4.04/3.51，"
        "说明随机性在大步数高质量采样中并非完全无用。"
    ))
    rows = [
        ["S", "CIFAR-10 η=0", "CIFAR-10 η=1", "CIFAR-10 σ̂", "CelebA η=0", "CelebA η=1", "CelebA σ̂"],
        ["10", "13.36", "41.07", "367.43", "17.33", "33.12", "299.71"],
        ["20", "6.84", "18.36", "133.37", "13.73", "26.03", "183.83"],
        ["50", "4.67", "8.01", "32.72", "9.17", "18.48", "71.71"],
        ["100", "4.16", "5.78", "9.99", "6.53", "13.93", "45.20"],
        ["1000", "4.04", "4.73", "3.17", "3.51", "5.98", "3.26"],
    ]
    story.append(table_block(
        "表 4  DDIM 原文的 FID 对比（越低越好）。σ̂ 指原文设置的 σ 值；η=0 为 DDIM，η=1 为 DDPM 的随机采样。数据来自原文 Table 1。",
        rows, [1.3 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm],
    ))
    story.append(P(
        "从计算量看，S 步需要 S 次网络评估；若与 T=1000 的 DDPM 相比，S=10–100 对应 10×–100× 的加速。原文摘要写"
        "“10×–50×”，引言写“10×–100×”，两个口径不一致；阅读时应以具体 S 与基线为准，而不是把加速比当成与基线"
        "无关的常数。此外，DDIM 的加速是相对 DDPM 的 1000 步采样而言，并不意味着它比所有后续快速采样器都更高效。"
    ))
    story.append(P(
        "DDIM 还有两个可验证的性质。其一，固定 x<sub>T</sub> 时，不同 S 的 DDIM 轨迹保持相似的高层特征；原文用"
        "潜空间插值和一致性实验展示这一点。其二，由于确定性映射可逆，DDIM 可以做“反向编码-重建”：从 x<sub>0</sub> "
        "编码到 x<sub>T</sub>，再用同一 ODE 解码。原文表 2 在 CIFAR-10 测试集上报告，S=10/20/50/100/200/500/1000 时"
        "重建 MSE 分别为 0.014/0.0065/0.0023/0.0009/0.0004/0.0001/0.0001（[0,1] 标度），误差随 S 增大而下降。"
        "DDPM 由于每步注入新噪声，无法获得同样的确定性重建性质。"
    ))
    story.append(H2("4.5  评价与边界"))
    story.append(P(
        "DDIM 的贡献不在于提出更复杂的网络，而在于清楚地分开了三件事：训练目标是否依赖联合分布、采样轨迹如何"
        "离散化、以及随机性是否必要。它给出了“训练一次、多次加速采样”的范式，也把扩散模型与 ODE/SDE 理论连接"
        "起来。边界同样清楚：确定性采样在少步数下可能损失多样性；η 与 S 的选择依赖数据与模型，没有统一最优；"
        "在 S 很大时，原文自己的结果仍显示带随机性的 σ̂ 设定更好；而“10×–100×”加速是相对 1000 步 DDPM 的基线。"
        "后续 DPM-Solver 等工作通过高阶 ODE 求解器进一步减少步数 [11]，说明 DDIM 的欧拉离散并非终点。"
    ))

    # ---------------- 5 CFG ----------------
    story += H1("5  CFG：把引导变成条件与无条件的线性外推")
    story.append(H2("5.1  分类器引导及其代价"))
    story.append(P(
        "条件生成希望从 p(x|c) 采样。若已经有条件模型 ε<sub>θ</sub>(x,c) 和一个带噪分类器 p<sub>θ</sub>(c|x)，"
        "可以利用贝叶斯公式把条件分数拆成“无条件分数 + 分类器对数似然的梯度”："
    ))
    story.append(eq(r"\tilde{\epsilon}(z_\lambda,c)=\epsilon_\theta(z_\lambda,c)-w_{\mathrm{cls}}\,\sigma_\lambda\nabla_{z_\lambda}\log p_\theta(c\mid z_\lambda)", 12))
    story.append(P(
        "这就是 Dhariwal 和 Nichol 的分类器引导 [6]。增大引导强度 w<sub>cls</sub> 会把样本推向分类器更确信的区域，"
        "通常提高 IS、降低多样性；同时它需要额外训练一个对噪声鲁棒（noisy）的分类器，分类器梯度还可能被对抗性地"
        "利用。CFG 的问题是：能否不训练这个额外分类器？"
    ))
    story.append(H2("5.2  条件丢弃训练"))
    story.append(P(
        "CFG 的做法是在训练条件模型时，以概率 p<sub>uncond</sub> 把条件 c 替换成一个特殊的空标记 ∅，于是同一个网络"
        "同时学习条件预测 ε<sub>θ</sub>(z<sub>λ</sub>,c) 和无条件预测 ε<sub>θ</sub>(z<sub>λ</sub>) = ε<sub>θ</sub>(z<sub>λ</sub>,∅)。"
        "训练目标仍是标准的噪声回归，只是每个样本的条件以一定概率被丢弃；推理时不需要额外的分类器或第二个网络。"
        "这一设计把“无条件模型”和“条件模型”压缩到同一组参数中，是 CFG 能做到“单网络引导”的关键。"
    ))
    story.append(H2("5.3  采样时的外推"))
    story.append(P(
        "训练完成后，CFG 的采样噪声预测为"
    ))
    story.append(eq(r"\tilde{\epsilon}(z_\lambda,c)=(1+w)\,\epsilon_\theta(z_\lambda,c)-w\,\epsilon_\theta(z_\lambda)", 13))
    story.append(P(
        "其中 w ≥ 0 是引导强度。w=0 退化为普通条件采样；w 增大时，条件预测与无条件预测的差被放大，样本向条件"
        "更确定的方向移动。式 (13) 每步需要两次前向（一次条件、一次无条件），因此 CFG 的计算量约为普通采样的两倍；"
        "但它不需要额外的分类器训练，也不依赖分类器的梯度质量。"
    ))
    story.append(H2("5.4  隐式分类器解释与理论限度"))
    story.append(P(
        "CFG 可以被理解为“用隐式分类器做引导”。若条件与无条件噪声预测都是精确的分数，令 p<sub>i</sub>(c|z<sub>λ</sub>) "
        "∝ p(z<sub>λ</sub>|c)/p(z<sub>λ</sub>)，则隐式分类器的对数梯度为"
    ))
    story.append(eq(r"\nabla_{z_\lambda}\log p_i(c\mid z_\lambda)=-\frac{1}{\sigma_\lambda}\left[\epsilon^*(z_\lambda,c)-\epsilon^*(z_\lambda)\right]", 14))
    story.append(P(
        "把式 (14) 代入分类器引导式 (12)，就得到与式 (13) 相同的形式。因此，CFG 在“精确分数”的理想化意义下等价于"
        "用隐式分类器做引导，并且可以解释为从 p(z<sub>λ</sub>|c)·p<sub>i</sub>(c|z<sub>λ</sub>)<sup>w</sup> 中采样。"
        "但原文同时强调，实际网络的分数估计由无约束神经网络给出，通常不是保守向量场，因而不一定存在一个真正的标量"
        "分类器势函数；隐式分类器更多是启发式解释，而不是保证。若模型误设，由贝叶斯公式反推的分类器也可能不可靠。"
    ))
    story.append(H2("5.5  实验证据：FID / IS 权衡"))
    story.append(P(
        "CFG 在 ImageNet 64×64 与 128×128 类条件生成上实验。表 5 摘录 64×64 的结果：小引导（w=0.1 或 0.3）取得最佳"
        "FID，大引导（w≥4）取得最佳 IS；w 从最佳点继续增大时 FID 变差、IS 继续上升，呈现明显的保真度-多样性权衡。"
        "p<sub>uncond</sub>=0.1 与 0.2 的表现接近且 IS 更高；p<sub>uncond</sub>=0.5 的 IS 在所有设置下更低，"
        "FID 则随 w 增大出现交叉（大 w 时反而更好），原文推荐的 0.1/0.2 是更均衡的选择。"
    ))
    rows = [
        ["w", "FID（p=0.1）", "FID（p=0.2）", "FID（p=0.5）", "IS（p=0.1）", "IS（p=0.2）", "IS（p=0.5）"],
        ["0.0", "1.80", "1.80", "2.21", "53.71", "52.90", "47.61"],
        ["0.1", "1.55", "1.62", "1.91", "66.11", "64.58", "56.10"],
        ["0.2", "2.04", "2.10", "2.08", "78.91", "76.99", "65.60"],
        ["0.3", "3.03", "2.93", "2.65", "92.80", "88.64", "74.92"],
        ["1.0", "12.60", "11.21", "9.13", "170.10", "158.29", "131.10"],
        ["4.0", "26.22", "23.84", "21.48", "260.20", "248.97", "225.10"],
    ]
    story.append(table_block(
        "表 5  CFG 在 ImageNet 64×64 上的 FID / IS（p 为 p<sub>uncond</sub>，模型训练 400k 步，v=0.3）。数据来自原文 Table 1。",
        rows, [1.3 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm],
    ))
    rows = [
        ["w", "T=128 FID", "T=256 FID", "T=1024 FID", "T=128 IS", "T=256 IS", "T=1024 IS"],
        ["0.0", "8.11", "7.27", "7.22", "81.46", "82.45", "81.54"],
        ["0.3", "3.04", "2.43", "2.43", "156.09", "158.47", "156.00"],
        ["4.0", "21.55", "21.53", "21.45", "422.29", "421.03", "419.06"],
    ]
    story.append(table_block(
        "表 6  CFG 在 ImageNet 128×128 上的部分结果（p<sub>uncond</sub>=0.1，训练 2.7M 步，v=0.2）。数据来自原文 Table 2。",
        rows, [1.3 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm],
    ))
    story.append(P(
        "一个值得注意的细节是：CFG 每步要两次网络评估，因此与同样模型架构、同样 GPU 预算的分类器引导方法比较时，"
        "公平速度对应的采样步数应折半。原文也指出，在 128×128 上 T=256 是质量与速度的良好平衡，但它的 FID 仍不如"
        "分类器引导的 ADM-G（2.97）；若按公平速度取 T=128，差距更明显。CFG 的优势在于不需要额外分类器、在 IS 上"
        "有竞争力，而不是在所有 FID 设置下都占优。"
    ))
    story.append(H2("5.6  对原文表述的核对与局限"))
    story.append(P(
        "原文在描述 64×64 的结果时写道，在最佳 FID 与最佳 IS 两个端点之间“FID monotonically decreasing and IS "
        "monotonically increasing with w”。按原文表 1 和表 2 的数值，IS 确实随 w 增加，但 FID 在最佳小 w 之后是上升的；"
        "更准确的表述应是：FID 随 w 先降后升（最佳点在 w=0.1 或 0.3），IS 随 w 上升。这很可能是原文的措辞笔误或"
        "“随 w 减小”的口误。阅读时以表格和曲线为准，而不是把这句话当成因果规律。"
    ))
    story.append(P(
        "CFG 的局限主要有三点。第一，引导越强，样本多样性越低；当 w 很大时，虽然 IS 高，但样本可能过度集中于"
        "分类器/隐式分类器确信的模式。第二，每步两次前向使采样成本翻倍；在步数本来就少的场景中，这部分开销不可忽略。"
        "第三，隐式分类器解释依赖精确分数与模型设定，实际网络的非保守场、误设和分布外条件都可能使“引导”偏离"
        "理想化的条件分布。后续工作通过引导调度、蒸馏、负提示等方式缓解这些问题，但这些不在本文三篇论文的精读范围内。"
    ))

    # ---------------- 6 synthesis ----------------
    story += H1("6  三条路线的综合比较")
    story.append(P(
        "把三篇论文放在一起，可以看到一个层层递进的结构。DDPM 确定了“训练什么”：用噪声预测回归近似变分下界，"
        "得到一个稳定的生成模型。DDIM 回答“训练目标约束到什么程度”：由于目标只依赖边缘分布，可以在不重训的前提下"
        "换成非马尔可夫采样轨迹，从而加速并引出 ODE 视角。CFG 则回答“推理时还能改变什么”：同一网络内条件与无条件"
        "预测的差可以当作隐式分类器方向，通过外推改变条件分布，以少量额外计算换取更强的条件一致性。"
    ))
    story.append(P(
        "这三条路线并非互斥。实际系统经常把 DDIM 类确定性采样器与 CFG 结合：在每一步用两次前向计算式 (13)，"
        "再用式 (9) 更新；步数 S 控制速度，w 控制条件强度。这样做的代价是每步计算量翻倍，收益是无需额外分类器即可"
        "在推理时调节条件一致性。后续的 DPM-Solver 等求解器可以在保持同一 ε<sub>θ</sub> 的情况下进一步减少 S [11]；"
        "一致性模型则尝试把多步蒸馏成少步或一步映射 [12]，这与 DDIM 的“训练-采样解耦”思想一脉相承，但训练成本"
        "和适用条件不同。"
    ))
    rows = [
        ["问题", "DDPM 的回答", "DDIM 的回答", "CFG 的回答"],
        ["训练目标", "L<sub>simple</sub> 噪声回归", "复用同一目标（J<sub>σ</sub> 只差常数）", "条件训练 + 条件丢弃"],
        ["采样轨迹", "固定反向马尔可夫链", "任意子序列与非马尔可夫族", "不改变轨迹，只改变每步的 ε 估计"],
        ["随机性", "每步注入噪声", "η 可调；η=0 确定性", "通常叠加在 DDPM/DDIM 采样器上"],
        ["额外成本", "T 步前向", "无额外训练；S 步前向", "每步 2× 前向"],
        ["主要收益", "稳定训练、样本质量", "训练-free 加速、ODE/一致性", "无需额外分类器的条件引导"],
        ["主要代价", "采样慢", "少步数离散误差、η/S 需调", "多样性下降、公平速度比较吃亏"],
    ]
    story.append(table_block(
        "表 7  三条路线的综合比较。表中“训练-free”仅指 DDIM 不需要重新训练，并不意味着它不需要训练一个 ε<sub>θ</sub>。",
        rows, [2.2 * cm, 4.2 * cm, 4.8 * cm, 4.5 * cm],
    ))
    story.append(note(
        "需要强调的边界：本文所说的“解耦”是设计层面的可分离性，不是数学上的独立性。DDIM 仍依赖 DDPM 训练出的"
        "ε<sub>θ</sub>；CFG 仍依赖条件训练时对 c 的丢弃；三者的评估都依赖 FID/IS 等指标，而这些指标本身有参考集"
        "与样本量敏感性。把“可分离”误读成“可以任意替换而不付出代价”，会忽略少步数误差、多样性损失和计算预算。"
    ))

    # ---------------- 7 toy experiment ----------------
    story += H1("7  二维机制实验")
    story.append(P(
        "为了检查上述机制是否按论文描述的方向起作用，我们在一个 8 高斯混合的二维任务上做了小规模实验。实验的"
        "目的不是复现 CIFAR-10/ImageNet 的 FID，而是提供一条可检查的证据链：在已知真实分布、可精确计算指标的低维"
        "环境中，观察 DDIM 少步数优势、固定 x<sub>T</sub> 的一致性，以及 CFG 的多样性-匹配权衡。"
    ))
    story.append(H2("7.1  设置"))
    story.append(P(
        "数据由 8 个各向同性高斯组成，中心均匀分布在半径 1.2 的圆上，每个分量的标准差为 0.25，每类 2500 个样本，"
        "共 20000 个；在训练前随机打乱，避免按类排序的前缀造成评估偏差。扩散过程取 T=400，β<sub>t</sub> 从 10<sup>−4</sup> "
        "线性增加到 0.02。网络是三层 128 维隐层的 MLP，输入为二维坐标、正弦时间嵌入（64 维）以及（条件模型中的）"
        "类别嵌入（16 维），输出二维噪声预测；无条件模型与条件模型分别训练 2000 步，Adam 学习率 1×10<sup>−3</sup>，"
        "余弦退火，批大小 256；条件模型以 p<sub>uncond</sub>=0.1 丢弃类别。"
    ))
    story.append(P(
        "评估使用 1500 个生成样本与 1500 个真实样本，指标为 RBF 核的最大均值差异平方（MMD²），核带宽由 2000 个真实"
        "样本的两两距离中位数确定（σ²≈2.818）。MMD² 越低表示生成分布与真实分布越接近。DDPM 与 DDIM 均使用同一"
        "无条件网络，只改变 η 与采样步数 S；CFG 使用条件网络，固定 S=100、η=0，扫描 w。还计算类内标准差（多样性）"
        "和“最近高斯中心”分类准确率（条件一致性）。所有实验在 CPU 单线程上完成，随机种子固定。"
    ))
    story.append(H2("7.2  DDPM 与 DDIM：少步数优势"))
    rows = [["S", "DDPM（η=1）MMD²", "DDIM（η=0）MMD²", "DDIM / DDPM"]]
    for s in [10, 20, 50, 100, 200, 400]:
        a = ddpm[s]["mmd2_mean"]
        b = ddim[s]["mmd2_mean"]
        rows.append([str(s), fmt(a, 5), fmt(b, 5), f"{b / a:.2f}×"])
    story.append(table_block(
        "表 8  同一无条件网络、不同采样步数下的 MMD²（均值，2 个随机种子；1500 个样本）。最后一行是 DDIM 相对 DDPM 的比值。",
        rows, [1.6 * cm, 4.2 * cm, 4.2 * cm, 3.0 * cm],
    ))
    story.append(figure_block(
        RESULTS_DIR / "figures" / "toy_ddpm_ddim_samples.png",
        "图 1  相同采样步数下 DDPM（上排）与 DDIM（下排）的二维样本。灰色为真实数据，彩色点按最近高斯中心着色；"
        "步数为 10、50、400。少步数时 DDIM 的样本更接近真实环状结构。",
    ))
    story.append(figure_block(
        RESULTS_DIR / "figures" / "toy_ddim_metrics.png",
        "图 2  左：DDPM 与 DDIM 的 MMD² 随采样步数变化；右：η 从 0 到 1 的插值。η=0（确定性 DDIM）在少步数时"
        "优于 η=1（随机 DDPM），两者随 S 增大而接近。",
    ))
    story.append(P(
        "表 8 显示，DDIM 在所有步数上都低于 DDPM，且差距在少步数时最大：S=10 时 MMD² 从 0.01103 降到 0.00341，"
        "相对降低约 69%；S=20 时从 0.00695 降到 0.00121。到 S=400 时两者分别为 0.00208 与 0.00044，差距缩小但仍"
        "存在。图 2 右侧的 η 扫描呈现单调趋势：η 越小，少步数下的 MMD² 越低；S=200 时 η=0 与 η=1 已比较接近。"
        "这与 DDIM 论文中“少步数时确定性 DDIM 更优，步数很大时随机性仍有价值”的观察方向一致，但本实验的 T 只有 400、"
        "模型也只有 2000 步，不能据此推断 1000 步真实图像模型上的最优 η。"
    ))
    story.append(H2("7.3  固定 x<sub>T</sub> 的一致性"))
    story.append(figure_block(
        RESULTS_DIR / "figures" / "toy_ddim_consistency.png",
        "图 3  固定同一个初始噪声 x<sub>T</sub>，使用 DDIM（η=0）以 10、20、50、400 步采样。四个子图的样本在高斯"
        "中心层面保持相似。",
    ))
    story.append(P(
        "固定 x<sub>T</sub> 后，不同步数的 DDIM 生成样本在“最近高斯中心”这一粗粒度标签上高度一致：以 400 步为参考，"
        f"10、20、50 步的标签一致率分别为 {consistency_agreement[10]*100:.1f}%、{consistency_agreement[20]*100:.1f}%、"
        f"{consistency_agreement[50]*100:.1f}%。差异主要集中在模式边界附近，视觉上表现为同一簇的不同细化。需要说明，"
        "这个指标很粗（只区分 8 个模式，不衡量像素/坐标级细节），因此它支持的是“高层面貌一致”，而不是“逐点相同”；"
        "在真实图像上，DDIM 原文用插值和重建实验展示类似性质。"
    ))
    story.append(H2("7.4  CFG：引导强度与多样性"))
    rows = [["w", "MMD²", "类内标准差", "最近中心准确率"]]
    for w in [0.0, 0.5, 1.0, 2.0, 3.0]:
        r = cfg_rows[round(w, 2)]
        rows.append([f"{w:.1f}", fmt(r["mmd2_mean"], 5), fmt(r["within_class_std"], 4), f"{r['class_accuracy']*100:.1f}%"])
    story.append(table_block(
        "表 9  条件模型在 S=100、η=0 下的 CFG 扫描（2 个随机种子）。类内标准差越小表示条件样本越集中；"
        "准确率按最近高斯中心计算。",
        rows, [1.6 * cm, 3.6 * cm, 3.8 * cm, 4.0 * cm],
    ))
    story.append(figure_block(
        RESULTS_DIR / "figures" / "toy_cfg_samples.png",
        "图 4  类别 0 的条件样本随引导强度 w 的变化。灰色为真实类别 0 样本，蓝色为生成样本；w=0 时样本散布"
        "在模式附近，w 增大后迅速收缩到中心附近。",
    ))
    story.append(figure_block(
        RESULTS_DIR / "figures" / "toy_cfg_tradeoff.png",
        "图 5  左：类内标准差随 w 下降；右：MMD² 随 w 变化（标注为最近中心准确率）。引导提高条件一致性，"
        "但样本多样性明显下降，分布匹配也变差。",
    ))
    story.append(P(
        "表 9 与图 4、图 5 给出了清晰的权衡：w 从 0 增到 3，类内标准差从 0.2493 降到 0.0061，样本几乎坍缩到"
        "模式中心；最近中心准确率从 92.7% 升到 100%；但 MMD² 从 0.000188 上升到 0.00656（w=2）和 0.00611（w=3），"
        "说明“更像条件类的中心”并不等于“更像真实条件分布”。w=0 时模型已经学到 8 个模式，但边界附近仍有少量"
        "错分；引导把这部分样本推向中心，代价是失去类内方差。这个现象与论文中“小引导改善条件一致性、大引导"
        "牺牲多样性”的定性结论一致；由于二维高斯任务的条件分布本身就是单峰高斯，引导在这里表现为收缩而非"
        "“生成更复杂的结构”，因此不能把 MMD² 的绝对值与 FID 曲线直接类比。"
    ))
    story.append(H2("7.5  实验局限"))
    story.append(P(
        "本实验有明确的边界。第一，二维 8 高斯是玩具分布，条件分布单峰、模式分离，无法覆盖自然图像的复杂纹理与"
        "多尺度结构。第二，网络小、训练步数少、T=400，MMD² 的绝对值不具备与论文 FID 的可比性；不同带宽会改变"
        "MMD² 的数值，但同一带宽下的相对比较仍有效。第三，CFG 的扫描固定 S=100、η=0，没有联合搜索 S 与 w；"
        "在 DDPM 采样器上使用 CFG 的数值可能不同。第四，实验只验证机制方向，不验证论文的大规模结论；论文中的"
        "CIFAR-10/ImageNet 数字必须回到原文。"
    ))

    # ---------------- 8 discussion ----------------
    story += H1("8  讨论：如何评价这三篇论文")
    story.append(P(
        "如果把“创新”理解为提出一个全新的网络结构，三篇论文的贡献似乎不够“炫”；但它们各自拆除了一层不必要的"
        "耦合。DDPM 拆开了“扩散过程”和“神经网络”的绑定，让后者只需学噪声；DDIM 拆开了“训练步数 T”和“采样步数 S”"
        "的绑定，让同一个网络可以走不同的时间网格；CFG 拆开了“条件生成”和“额外分类器”的绑定，让引导回到同一个"
        "网络内部。对于工程实践，这种“拆开”往往比增加模块更有价值，因为它改变了成本结构和可组合性。"
    ))
    story.append(P(
        "同时，评价时需要保持三个区分。其一，<b>训练目标与采样质量不是一回事</b>：DDPM 的 L<sub>simple</sub> 稳定，"
        "并不意味着 1000 步采样是高效的；DDIM 的加速也不意味着它在所有步数下都优于 DDPM。其二，<b>指标与结论"
        "依赖评估协议</b>：FID 依赖参考集（DDPM 明确区分训练集 3.17 与测试集 5.24），IS 偏好高置信度样本，"
        "两者对多样性的惩罚不同；CFG 的 FID/IS 权衡部分反映了这种指标差异。其三，<b>“无额外分类器”不等于“无代价”</b>："
        "CFG 每步两次前向，公平速度比较时要考虑这一点；DDIM 不需要重训，但少步数离散误差与 η/S 选择仍需要调参。"
    ))
    story.append(P(
        "从后续发展看，DDIM 的 ODE 视角推动了更高效的数值求解器（如 DPM-Solver [11]）和蒸馏/一致性模型 [12]；"
        "CFG 成为条件扩散模型的默认组件之一，并衍生出引导调度、负提示、蒸馏引导等变体。本文只精读三篇原始论文，"
        "不对这些后续工作做细节评价；但它们在方法论上都延续了同一个思路：把训练、采样、条件控制拆成可分别设计的"
        "模块，再在推理时组合。"
    ))

    # ---------------- 9 conclusion ----------------
    story += H1("9  结论")
    story.append(P(
        "本文以“训练—采样解耦”为主线精读 DDPM、DDIM 与 CFG。DDPM 用简化的噪声预测目标训练扩散模型，证明了"
        "去噪扩散在样本质量上的竞争力，但采样需要 1000 步反向链。DDIM 利用训练目标只依赖边缘分布的事实，构造"
        "共享边缘的非马尔可夫前向族，在不重训的前提下用更少步数采样，并把确定性采样与 ODE 概率流联系起来；"
        "其加速在少步数时最显著，但在 1000 步时原文的 σ̂ 随机采样仍有更好 FID。CFG 通过条件丢弃训练单一网络，"
        "在采样时用条件与无条件噪声预测的线性外推实现引导；它无需额外分类器，但每步两次前向，且引导强度会在"
        "保真度与多样性之间制造权衡。"
    ))
    story.append(P(
        "二维 8 高斯实验在机制层面支持了这些方向：DDIM 在少步数下 MMD² 更低，固定初始噪声时高层模式保持稳定，"
        "CFG 增强条件一致性但显著降低类内多样性并使分布匹配变差。实验也提醒我们，论文数值不能脱离模型规模、"
        "数据、指标和基线来解读；阅读报告的价值不在于复述结论，而在于把“改变了什么、代价是什么、证据到什么"
        "程度”说清楚。"
    ))
    story.append(P(
        "如果要用一句话概括三篇论文的共同启示：<b>扩散模型的强大不仅来自“加噪-去噪”的想法，更来自一个可分离的"
        "设计空间</b>——训练目标、时间离散、随机性和条件控制可以分别选择，只要清楚每一步替换引入的近似与代价。"
        "这也是后续大量扩散模型改进能够模块化组合的原因。"
    ))

    # ---------------- references ----------------
    story += H1("参考文献")
    refs = [
        "[1] Sohl-Dickstein J, Weiss E A, Maheswaranathan N, Ganguli S. Deep unsupervised learning using nonequilibrium thermodynamics. ICML, 2015. arXiv:1503.03585.",
        "[2] Ho J, Jain A, Abbeel P. Denoising diffusion probabilistic models. NeurIPS, 2020. arXiv:2006.11239.",
        "[3] Song J, Meng C, Ermon S. Denoising diffusion implicit models. ICLR, 2021. arXiv:2010.02502.",
        "[4] Song Y, Ermon S. Generative modeling by estimating gradients of the data distribution. NeurIPS, 2019. arXiv:1907.05600.",
        "[5] Song Y, Sohl-Dickstein J, Kingma D P, Kumar A, Ermon S, Poole B. Score-based generative modeling through stochastic differential equations. ICLR, 2021. arXiv:2011.13456.",
        "[6] Dhariwal P, Nichol A. Diffusion models beat GANs on image synthesis. NeurIPS, 2021. arXiv:2105.05233.",
        "[7] Nichol A Q, Dhariwal P. Improved denoising diffusion probabilistic models. ICML, 2021. arXiv:2102.09672.",
        "[8] Ho J, Salimans T. Classifier-free diffusion guidance. arXiv:2207.12598, 2022.",
        "[9] Heusel M, Ramsauer H, Unterthiner T, Nessler B, Hochreiter S. GANs trained by a two time-scale update rule converge to a local Nash equilibrium. NeurIPS, 2017.",
        "[10] Salimans T, Goodfellow I, Zaremba W, Cheung V, Radford A, Chen X. Improved techniques for training GANs. NeurIPS, 2016.",
        "[11] Lu C, Zhou Y, Bao F, Chen J, Li C, Zhu J. DPM-Solver: A fast ODE solver for diffusion probabilistic model sampling in around 10 steps. NeurIPS, 2022. arXiv:2206.00927.",
        "[12] Song Y, Dhariwal P, Chen M, Sutskever I. Consistency models. ICML, 2023. arXiv:2303.01469.",
        "[13] Kingma D P, Welling M. Auto-encoding variational Bayes. ICLR, 2014. arXiv:1312.6114.",
        "[14] Goodfellow I, Pouget-Abadie J, Mirza M, Xu B, Warde-Farley S, Ozair S, Courville A, Bengio Y. Generative adversarial nets. NeurIPS, 2014.",
    ]
    for r in refs:
        story.append(P(r, "Reference"))

    # ---------------- appendix ----------------
    story += H1("附录 A  复现说明")
    story.append(P(
        "本报告的二维实验代码位于仓库的 repro/ 目录，报告生成代码位于 report/ 目录。实验不依赖大规模数据集，"
        "仅需 Python、NumPy、PyTorch 和 Matplotlib；在普通 CPU 上即可运行。主要文件如下："
    ))
    story.append(P(
        "repro/toy_diffusion.py：数据生成、模型定义、训练、DDPM/DDIM/CFG 采样、MMD² 指标与图 1–5；"
        "repro/results/metrics.json：表 8、表 9 与图 2、图 3、图 5 的原始数值；"
        "report/build_report.py：用 ReportLab 生成这份 PDF。",
        "BodyNoIndent",
    ))
    story.append(P("复现命令（在仓库根目录执行）：", "BodyNoIndent"))
    story.append(P(
        "python repro/toy_diffusion.py --steps 2000<br/>"
        "python report/build_report.py",
        "Code",
    ))
    story.append(P(
        "实验使用 T=400、8 个高斯类、每类 2500 个样本、无条件与条件模型各 2000 步。为便于检查，代码中固定了随机"
        "种子；不同硬件或 PyTorch 版本可能导致末位小数差异。报告中的论文数字来自各论文原文的表格与正文，二维实验"
        "数字来自本仓库上述文件；两者在表题和图注中均已区分。"
    ))
    story += H1("附录 B  关键数值与核对说明")
    story.append(P(
        "本报告对原文的核对主要集中在三类：其一，DDPM 的 FID 参考集（训练集 3.17、测试集 5.24）、NLL 4 位有效数字"
        "与 LSUN 标准/大模型差异；其二，DDIM 的加速口径（摘要 10×–50× 与引言 10×–100× 不一致）以及 1000 步时"
        "σ̂ 设定仍优于 η=0 的 FID；其三，CFG 正文“FID monotonically decreasing”与表 1/2 数值不符。报告没有把"
        "这些不一致隐藏起来，而是作为阅读论文时需要留意的点。需要再次强调，这些核对基于论文文本和表格，不是对"
        "原作者动机的推测。"
    ))
    story += H1("附录 C  阅读材料与代码链接")
    story.append(P(
        "论文原文：DDPM（arXiv:2006.11239）、DDIM（arXiv:2010.02502）、CFG（arXiv:2207.12598）。"
        "项目仓库：https://github.com/lueg777/machine_learning_reading 。"
    ))
    story.append(note(
        "声明：本报告为课程阅读报告，不含任何未经验证的论文复现声明。第 7 节明确标注为二维机制实验；"
        "第 3–5 节的论文数值均可在对应 arXiv 版本的表格中核对。"
    ))

    # Build with TOC multi-pass
    doc = ReportDoc(str(OUT_PDF))
    doc.multiBuild(story)
    print(f"built {OUT_PDF}")


if __name__ == "__main__":
    main()
