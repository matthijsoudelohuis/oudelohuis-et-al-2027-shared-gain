# -*- coding: utf-8 -*-
"""
Shared helpers for building publication-ready figure PDFs.

Implements the print specification documented in CLAUDE.md ("Publication figure pipeline"):
final print size in mm, 300 dpi, Arial, editable vector text, 0.5-1.5 pt lines, and
reading-order (left-to-right, top-to-bottom) capital-letter panel labels.

Every fig_*.py / fig_s*.py script under figures/ should build its canvas through the
functions here so sizing and labeling stay consistent across the whole figure set.
"""

import os

import matplotlib.pyplot as plt

MM_PER_INCH = 25.4

# Cell Press / Nature-style page and column dimensions (mm).
PAGE_WIDTH_MM = 183
PAGE_HEIGHT_MM = 247
COLUMN_WIDTHS_MM = {
    1: 85,    # single column
    1.5: 114,  # 1.5 columns
    2: 174,   # full page width (two-column layout)
}


def mm2inch(mm):
    """Convert millimeters to inches (matplotlib figure sizes are always in inches)."""
    return mm / MM_PER_INCH

def new_page_figure(width_mm=PAGE_WIDTH_MM, height_mm=PAGE_HEIGHT_MM):
    """Create a blank figure canvas sized exactly at final print dimensions (mm)."""
    return plt.figure(figsize=(mm2inch(width_mm), mm2inch(height_mm)))

def add_panel_label(ax, letter, fontsize=8):
    """Add a bold capital panel label just outside the top-left corner of `ax`."""
    ax.text(-0.12, 1.06, letter, transform=ax.transAxes,
             fontsize=fontsize, fontweight='bold', va='bottom', ha='left')

def add_top_row_panels(fig, letters=('a', 'b', 'c', 'd'), panel_size_mm=32, pitch_mm=40,
                        top_margin_mm=15, page_width_mm=PAGE_WIDTH_MM, placeholder=True):
    """Place square placeholder panels along the top row of `fig`.

    Panels are `pitch_mm` apart (left-edge to left-edge), centered on `page_width_mm`, and
    each labeled with its panel letter via add_panel_label. Returns the axes in the same
    order as `letters`, ready to be replaced with real panel content.
    """
    n = len(letters)
    row_width_mm = (n - 1) * pitch_mm + panel_size_mm
    left_margin_mm = (page_width_mm - row_width_mm) / 2

    fig_width_mm = fig.get_size_inches()[0] * MM_PER_INCH
    fig_height_mm = fig.get_size_inches()[1] * MM_PER_INCH

    axes = []
    for i, letter in enumerate(letters):
        left_mm = left_margin_mm + i * pitch_mm
        width_frac = panel_size_mm / fig_width_mm
        height_frac = panel_size_mm / fig_height_mm
        left_frac = left_mm / fig_width_mm
        bottom_frac = 1 - (top_margin_mm / fig_height_mm) - height_frac

        ax = fig.add_axes([left_frac, bottom_frac, width_frac, height_frac])
        add_panel_label(ax, letter)

        if placeholder:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
            ax.text(0.5, 0.5, f'panel {letter}', ha='center', va='center',
                     fontsize=6, color='0.6', transform=ax.transAxes)

        axes.append(ax)
    return axes


def save_pdf(fig, path):
    """Save `fig` as a vector PDF with editable text, at exactly its current figure size.

    Deliberately does not use bbox_inches='tight': that would resize the canvas away from
    the intended print dimensions.
    """
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(path, format='pdf')
    plt.close(fig)
    return path


def compose_pdf_panels(rows, path, width_mm=PAGE_WIDTH_MM, margin_mm=3, hgap_mm=1, vgap_mm=3,
                       label_fontsize=8):
    """Assemble a figure from existing panel PDFs, placed at their native (print) size.

    Panels are embedded as vector content (text stays editable), not rasterized and not
    rescaled, so they must already be drawn at final print size (fonts 6-8 pt, sizes in cm).

    rows: list of rows, each a list of (label, pdf_path) in reading order. Panels in a row
          are placed left to right, top-aligned; rows are stacked top to bottom. The page
          height is set to fit the content (max 247 mm).
    path: output PDF path.
    Returns the page size (width_mm, height_mm).
    """
    import io
    from pypdf import PdfReader, PdfWriter, Transformation

    pt = 72 / MM_PER_INCH  # points per mm
    LABEL_OFFSET_MM = 2    # panels start this far right of their label

    # 1) layout: native panel sizes (mm), positions from the top-left of the page
    placed = []
    y = margin_mm
    for row in rows:
        x = margin_mm
        row_h = 0
        for label, pdf_path in row:
            page = PdfReader(pdf_path).pages[0]
            w, h = float(page.mediabox.width) / pt, float(page.mediabox.height) / pt
            placed.append((label, page, x, y, w, h))
            x += LABEL_OFFSET_MM + w + hgap_mm
            row_h = max(row_h, h)
        if x - hgap_mm + margin_mm > width_mm:
            raise ValueError('Row %s is %.1f mm wide, exceeds page width %.1f mm'
                             % ([l for l, _ in row], x - hgap_mm + margin_mm, width_mm))
        y += row_h + vgap_mm
    height_mm = min(y - vgap_mm + margin_mm, PAGE_HEIGHT_MM)

    # 2) canvas with the panel labels (matplotlib, so labels use the same Arial / pdf.fonttype 42)
    fig = new_page_figure(width_mm, height_mm)
    for label, _, x, y, w, h in placed:
        fig.text(x / width_mm, 1 - y / height_mm, label, fontsize=label_fontsize, fontweight='bold',
                 fontfamily='Arial', ha='left', va='top')
    buf = io.BytesIO()
    fig.savefig(buf, format='pdf')
    plt.close(fig)
    writer = PdfWriter(clone_from=PdfReader(buf))  # pypdf>=7: page must belong to the writer to merge onto it
    canvas = writer.pages[0]

    # 3) place every panel onto the canvas (pdf origin = bottom-left, units = points);
    #    labels sit in the top-left corner, panels are shifted right by a label width
    for label, page, x, y, w, h in placed:
        tx = (x + LABEL_OFFSET_MM) * pt
        ty = (height_mm - y - h) * pt
        canvas.merge_transformed_page(page, Transformation().translate(tx, ty))

    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, 'wb') as fh:
        writer.write(fh)
    return width_mm, height_mm


# --------------------------------------------------------------------------------------------------
# Figure legends. Every fig_*.py writes <Figure_N>_legend.md next to its PDF, built from the statistics
# that the numbered scripts save as legend_stats.csv (columns: tag, key, value) in their 2_pipeline out/
# folder, so the numbers in the legend always match the panels. Format: Neuron / Nature Communications style
# (bold title sentence, then one entry per panel, then data and statistics).

def save_legend_stats(rows, path):
    """Write statistics for figure legends: rows is a list of (tag, key, value)."""
    import pandas as pd
    pd.DataFrame(rows, columns=['tag', 'key', 'value']).to_csv(path, index=False)


def load_legend_stats(*paths):
    """Read legend_stats.csv files into a dict: stats[tag][key] -> value (floats where possible)."""
    import pandas as pd
    stats = {}
    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError('%s not found: run the numbered script that makes it first' % path)
        for tag, key, value in pd.read_csv(path).itertuples(index=False):
            try:
                value = float(value)
            except (TypeError, ValueError):
                pass
            stats.setdefault(tag, {})[key] = value
    return stats


def fmt_p(p):
    """p value for a legend: 'p = 0.012', 'p = 3 × 10⁻⁵', 'p < 10⁻³⁰⁰' (underflow)."""
    import math
    sup = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')
    if p <= 0:
        return '*p* < 10⁻³⁰⁰'
    if p >= 0.001:
        return '*p* = %.2g' % p
    exp = int(math.floor(math.log10(p)))
    mant = p / 10**exp
    if round(mant) == 10:  # 9.8e-4 -> 1 x 10^-3, not 10 x 10^-4
        mant, exp = 1, exp + 1
    return '*p* = %.0f × 10%s' % (mant, str(exp).translate(sup))


def fmt_n(n):
    """Integer with thousands separator, as used in legends (10,263)."""
    return '{:,}'.format(int(round(n)))


def fmt_pct(x, digits=1):
    """Fraction as a percentage for a legend ('5.2%'); values that round to zero print as '0.0%' (no '-0.0%')."""
    v = round(100 * x, digits)
    return '%.*f%%' % (digits, 0.0 if v == 0 else v)


def save_legend(text, path):
    """Write a figure legend (markdown) and print it. Line breaks inside a paragraph are joined, so the source
    text in the fig script can be wrapped freely; paragraphs are separated by blank lines."""
    paragraphs = [' '.join(line.strip() for line in par.splitlines()) for par in text.strip().split('\n\n')]
    text = '\n\n'.join(paragraphs)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    try:
        print(text)
    except UnicodeEncodeError:  # Windows console without UTF-8
        print(text.encode('ascii', 'replace').decode())
    return path
