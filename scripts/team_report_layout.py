"""Page layout for the team report (scripts/team_report.py): a thin layer over fpdf2.

Kept separate from the words so that the content file reads as content.
"""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF
from fpdf.fonts import FontFace

CANTARELL = Path("/usr/share/fonts/abattis-cantarell")

INK = (22, 24, 28)
SOFT = (92, 97, 105)
ACCENT = (27, 73, 130)
ACCENT_TINT = (238, 243, 250)
RULE = (208, 213, 220)
HEAD_FILL = (240, 243, 247)
ZEBRA = (249, 250, 252)
WHITE = (255, 255, 255)
GOOD = ((222, 241, 229), (17, 94, 50))
BAD = ((250, 226, 223), (150, 32, 24))
WARN = ((252, 240, 210), (120, 80, 0))
NEUTRAL = ((236, 238, 241), (70, 74, 82))
CHIPS = {"good": GOOD, "bad": BAD, "warn": WARN, "neutral": NEUTRAL}

BODY = 9.7  # pt
LEAD = 4.85  # mm, line height of body text
SMALL = 8.6


class Report(FPDF):
    def __init__(self, running_title: str, fallback_dir: Path | None = None):
        super().__init__(format="A4", unit="mm")
        self.running_title = running_title
        self.set_margins(20, 19.5, 20)
        self.set_auto_page_break(True, margin=17.5)
        for style, name in (
            ("", "Regular"),
            ("B", "Bold"),
            ("I", "Oblique"),
            ("BI", "BoldOblique"),
        ):
            self.add_font("cant", style, str(CANTARELL / f"Cantarell-{name}.otf"))
        if fallback_dir is not None:
            # Cantarell has no check marks or arrows beyond the basic ones.
            for style, name in (
                ("", ""),
                ("B", "-Bold"),
                ("I", "-Oblique"),
                ("BI", "-BoldOblique"),
            ):
                self.add_font("dejavu", style, str(fallback_dir / f"DejaVuSans{name}.ttf"))
            self.set_fallback_fonts(["dejavu"], exact_match=False)
        self.set_text_color(*INK)
        self.set_draw_color(*RULE)
        self.set_line_width(0.2)
        self.section_name = ""
        self.md: list[str] = []  # the same words as markdown, for review and diffing

    # ------------------------------------------------------------ page furniture
    @property
    def text_w(self) -> float:
        return self.w - self.l_margin - self.r_margin

    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("cant", "", 8)
        self.set_text_color(*SOFT)
        self.set_xy(self.l_margin, 10)
        self.cell(self.text_w / 2, 4, self.running_title)
        self.cell(self.text_w / 2, 4, self.section_name, align="R")
        self.set_draw_color(*RULE)
        self.line(self.l_margin, 15.2, self.w - self.r_margin, 15.2)
        self.set_text_color(*INK)
        self.set_xy(self.l_margin, self.t_margin)

    def footer(self):
        self.set_y(-13)
        self.set_font("cant", "", 8)
        self.set_text_color(*SOFT)
        self.cell(0, 4, f"{self.page_no()} / {{nb}}", align="C")
        self.set_text_color(*INK)

    def need(self, height: float) -> None:
        """Start a new page unless `height` mm still fit on this one."""
        if self.get_y() + height > self.page_break_trigger:
            self.add_page()

    # ------------------------------------------------------------ text blocks
    def body_font(self, style: str = "", size: float = BODY, colour=INK):
        self.set_font("cant", style, size)
        self.set_text_color(*colour)

    def para(
        self,
        text: str,
        size: float = BODY,
        lead: float = LEAD,
        colour=INK,
        after: float = 2.2,
        indent: float = 0.0,
        width: float | None = None,
        style: str = "",
        record: bool = True,
    ):
        if record:
            self.md.append(text + "\n")
        self.body_font(style, size, colour)
        self.set_x(self.l_margin + indent)
        self.multi_cell(
            width or (self.text_w - indent),
            lead,
            text,
            align="L",
            markdown=True,
            new_x="LMARGIN",
            new_y="NEXT",
        )
        self.ln(after)

    def height_of(
        self, text: str, width: float, size: float = BODY, lead: float = LEAD, style: str = ""
    ) -> float:
        self.body_font(style, size)
        return self.multi_cell(
            width, lead, text, align="L", markdown=True, dry_run=True, output="HEIGHT"
        )

    def bullets(
        self,
        items: list[str],
        size: float = BODY,
        lead: float = LEAD,
        gap: float = 1.3,
        after: float = 2.4,
        indent: float = 1.0,
        numbered: bool = False,
        colour=INK,
    ):
        hang = 5.2 if not numbered else 6.2
        width = self.text_w - indent - hang
        self.md.append(
            "\n".join(f"{i}. {t}" if numbered else f"- {t}" for i, t in enumerate(items, 1)) + "\n"
        )
        for i, item in enumerate(items, 1):
            height = self.height_of(item, width, size, lead)
            # a short item is kept whole; a long one may run over the page like any paragraph
            self.need(height + 1 if height < 26 else 3 * lead)
            y = self.get_y()
            self.body_font("B" if numbered else "", size, ACCENT)
            self.set_xy(self.l_margin + indent, y)
            self.cell(hang, lead, f"{i}." if numbered else "•")
            self.body_font("", size, colour)
            self.set_xy(self.l_margin + indent + hang, y)
            self.multi_cell(
                width, lead, item, align="L", markdown=True, new_x="LMARGIN", new_y="NEXT"
            )
            self.ln(gap)
        self.ln(after - gap)

    # ------------------------------------------------------------ headings
    def title_block(self, kicker: str, title: str, subtitle: str, meta: str):
        self.md.append(f"# {title}\n\n{subtitle}\n\n{kicker}. {meta}\n")
        self.set_y(21)
        self.body_font("B", 8.6, ACCENT)
        self.cell(0, 4.5, kicker.upper(), new_x="LMARGIN", new_y="NEXT")
        self.ln(2.2)
        self.body_font("B", 23)
        self.multi_cell(self.text_w, 9.6, title, align="L", new_x="LMARGIN", new_y="NEXT")
        self.ln(1.2)
        self.body_font("", 12.5, SOFT)
        self.multi_cell(self.text_w, 6.2, subtitle, align="L", new_x="LMARGIN", new_y="NEXT")
        self.ln(2.4)
        self.body_font("", 8.8, SOFT)
        self.multi_cell(self.text_w, 4.5, meta, align="L", new_x="LMARGIN", new_y="NEXT")
        self.ln(2.6)
        self.set_draw_color(*ACCENT)
        self.set_line_width(0.6)
        self.line(self.l_margin, self.get_y(), self.l_margin + 26, self.get_y())
        self.set_line_width(0.2)
        self.set_draw_color(*RULE)
        self.ln(5.5)

    def section(self, number: str, title: str, lede: str = "", new_page: bool = False):
        self.section_name = f"{number}. {title}"
        self.md.append(f"## {number}. {title}\n" + (f"\n{lede}\n" if lede else ""))
        if new_page or self.get_y() > 0.7 * self.h:
            self.add_page()
        else:
            self.ln(7)
        self.body_font("B", 9, ACCENT)
        self.cell(0, 4.5, f"SECTION {number}", new_x="LMARGIN", new_y="NEXT")
        self.ln(1)
        self.body_font("B", 19)
        self.multi_cell(self.text_w, 8.4, title, align="L", new_x="LMARGIN", new_y="NEXT")
        self.ln(1.5)
        self.set_draw_color(*ACCENT)
        self.set_line_width(0.5)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.set_line_width(0.2)
        self.set_draw_color(*RULE)
        self.ln(3.8)
        if lede:
            self.para(lede, size=10.6, lead=5.4, colour=SOFT, after=2.6, record=False)

    def question(self, text: str, keep: float = 26):
        """A question from the brief, set as the heading of its answer."""
        self.md.append(f"### {text}\n")
        if self.get_y() > self.t_margin + 1:
            self.ln(2.1)
        self.need(keep)
        y = self.get_y()
        self.set_fill_color(*ACCENT)
        self.rect(self.l_margin, y + 0.9, 1.1, 4.6, style="F")
        self.body_font("B", 11.6)
        self.set_xy(self.l_margin + 3.4, y)
        self.multi_cell(self.text_w - 3.4, 6.2, text, align="L", new_x="LMARGIN", new_y="NEXT")
        self.ln(1.5)

    def label(self, text: str):
        self.need(12)
        self.body_font("B", 8.6, SOFT)
        self.cell(0, 4.6, text.upper(), new_x="LMARGIN", new_y="NEXT")
        self.ln(0.8)

    # ------------------------------------------------------------ boxes
    def callout(
        self,
        title: str,
        blocks: list[tuple[str, str]],
        tint=ACCENT_TINT,
        bar=ACCENT,
        size: float = BODY,
        lead: float = LEAD,
        after: float = 4.0,
        numbered: bool = False,
    ):
        """A tinted box. `blocks` is a list of ("p" | "b", text)."""
        pad_x, pad_y, hang = 5.0, 4.0, 5.6
        lines, k = [f"> **{title}**"] if title else [], 0
        for kind, text in blocks:
            k += kind == "b"
            lines.append(
                f"> {k}. {text}"
                if (kind == "b" and numbered)
                else (f"> - {text}" if kind == "b" else f"> {text}")
            )
        self.md.append("\n".join(lines) + "\n")
        inner = self.text_w - 2 * pad_x - 1.2
        height = pad_y * 2
        if title:
            height += 6.4
        for kind, text in blocks:
            width = inner - (hang if kind == "b" else 0)
            height += self.height_of(text, width, size, lead) + 1.5
        height -= 1.5
        self.need(height + 2)
        x, y = self.l_margin, self.get_y()
        self.set_fill_color(*tint)
        self.rect(x, y, self.text_w, height, style="F")
        self.set_fill_color(*bar)
        self.rect(x, y, 1.2, height, style="F")
        self.set_xy(x + pad_x + 1.2, y + pad_y)
        if title:
            self.body_font("B", 10.6, bar)
            self.cell(inner, 5.2, title, new_x="LEFT", new_y="NEXT")
            self.ln(1.2)
        n = 0
        for kind, text in blocks:
            yy = self.get_y()
            if kind == "b":
                n += 1
                self.body_font("B", size, bar)
                self.set_xy(x + pad_x + 1.2, yy)
                self.cell(hang, lead, f"{n}." if numbered else "•")
                self.body_font("", size)
                self.set_xy(x + pad_x + 1.2 + hang, yy)
                self.multi_cell(
                    inner - hang,
                    lead,
                    text,
                    align="L",
                    markdown=True,
                    new_x="LMARGIN",
                    new_y="NEXT",
                )
            else:
                self.body_font("", size)
                self.set_xy(x + pad_x + 1.2, yy)
                self.multi_cell(
                    inner, lead, text, align="L", markdown=True, new_x="LMARGIN", new_y="NEXT"
                )
            self.ln(1.5)
        self.set_y(y + height + after)

    # ------------------------------------------------------------ tables
    def grid(
        self,
        headers: list[str],
        rows: list[list],
        widths: list[float],
        size: float = 9.0,
        lead: float = 4.5,
        after: float = 4.0,
        zebra: bool = False,
        first_bold: bool = True,
        aligns: list[str] | None = None,
        question: str = "",
    ):
        """A table with light horizontal rules. A cell may be a string or (text, chip_kind)."""
        total = sum(widths)
        widths = [w * self.text_w / total for w in widths]
        plain = [[c[0] if isinstance(c, tuple) else c for c in cells] for cells in rows]
        self.md.append(
            "\n".join(
                ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
                + ["| " + " | ".join(cells) + " |" for cells in plain]
            )
            + "\n"
        )
        aligns = aligns or ["LEFT"] * len(headers)
        # A table may run over a page (its heading row is repeated), but it never starts with less
        # than its heading and first two rows, and its question is never left alone above it.
        self.body_font("", size)
        heights = []
        for cells in rows:
            tallest = 0.0
            for cell, width in zip(cells, widths, strict=True):
                text = cell[0] if isinstance(cell, tuple) else cell
                tallest = max(tallest, self.height_of(text, width - 4.2, size, lead))
            heights.append(tallest + 3.1)
        whole = lead + 3.2 + sum(heights)
        start = lead + 3.2 + sum(heights[:2]) + (11.0 if question else 0.0)
        remaining = self.page_break_trigger - self.get_y()
        fits = whole + (11.0 if question else 0.0) <= remaining
        if not fits and (start > remaining or whole < 60):
            self.add_page()
        if question:
            self.question(question, keep=0)
        self.body_font("", size)
        self.set_draw_color(*RULE)
        head = FontFace(emphasis="BOLD", color=INK, fill_color=HEAD_FILL, size_pt=size - 0.3)
        with self.table(
            col_widths=widths,
            width=self.text_w,
            align="LEFT",
            text_align=aligns,
            line_height=lead,
            headings_style=head,
            borders_layout="HORIZONTAL_LINES",
            markdown=True,
            padding=(1.2, 2.0, 1.2, 2.0),
            v_align="TOP",
            first_row_as_headings=True,
            repeat_headings=1,
        ) as table:
            row = table.row()
            for h in headers:
                row.cell(h)
            for r, cells in enumerate(rows):
                row = table.row()
                for c, cell in enumerate(cells):
                    fill = ZEBRA if (zebra and r % 2 == 1) else WHITE
                    if isinstance(cell, tuple):
                        text, kind = cell
                        bg, fg = CHIPS[kind]
                        row.cell(
                            text,
                            style=FontFace(emphasis="BOLD", color=fg, fill_color=bg),
                            align="CENTER",
                            v_align="MIDDLE",
                        )
                    elif c == 0 and first_bold:
                        row.cell(cell, style=FontFace(emphasis="BOLD", color=INK, fill_color=fill))
                    else:
                        row.cell(cell, style=FontFace(color=INK, fill_color=fill))
        self.ln(after)
        self.body_font()

    # ------------------------------------------------------------ steps and figures
    def step(self, number: int, title: str, body: str, meta: str = ""):
        hang = 9.0
        width = self.text_w - hang
        self.md.append(
            f"**Step {number}. {title}** {body}" + (f" _({meta})_" if meta else "") + "\n"
        )
        height = 6 + self.height_of(body, width) + (5 if meta else 0)
        self.need(height + 2)
        y = self.get_y()
        self.set_fill_color(*ACCENT)
        self.ellipse(self.l_margin, y + 0.2, 6.2, 6.2, style="F")
        self.set_font("cant", "B", 10)
        self.set_text_color(255, 255, 255)
        self.set_xy(self.l_margin, y + 0.2)
        self.cell(6.2, 6.2, str(number), align="C")
        self.body_font("B", 10.6)
        self.set_xy(self.l_margin + hang, y)
        self.multi_cell(width, 5.6, title, align="L", markdown=True, new_x="LMARGIN", new_y="NEXT")
        self.ln(0.6)
        self.body_font()
        self.set_x(self.l_margin + hang)
        self.multi_cell(width, LEAD, body, align="L", markdown=True, new_x="LMARGIN", new_y="NEXT")
        if meta:
            self.ln(0.8)
            self.body_font("I", 8.9, SOFT)
            self.set_x(self.l_margin + hang)
            self.multi_cell(
                width, 4.4, meta, align="L", markdown=True, new_x="LMARGIN", new_y="NEXT"
            )
        self.ln(2.9)
        self.body_font()

    def figure(
        self, path: str | Path, caption: str, width: float | None = None, after: float = 4.0
    ):
        from PIL import Image

        width = width or self.text_w
        with Image.open(path) as im:
            height = width * im.height / im.width
        self.need(height + 3 + self.height_of(caption, self.text_w, SMALL, 4.3))
        self.image(str(path), x=self.l_margin + (self.text_w - width) / 2, y=self.get_y(), w=width)
        self.set_y(self.get_y() + height + 1.6)
        self.md.append(f"[Figure: {Path(path).name}] {caption}\n")
        self.para(caption, size=SMALL, lead=4.3, colour=SOFT, after=after, record=False)
