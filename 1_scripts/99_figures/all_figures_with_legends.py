"""
All existing publication figures in one PDF, one figure per A4 page with its legend below it.
Reads 3_output/figures/Figure_<n>.pdf and Figure_<n>_legend.md (made by the fig_*.py scripts) and writes
docs/figures_with_legends.pdf. Figures stay vector and at native print size. Re-run after any fig_*.py.
"""

#%%
import io
import os
import re
import matplotlib.pyplot as plt
from fontTools.ttLib import TTFont
from matplotlib import font_manager as fm
from pypdf import PdfReader, PdfWriter, Transformation
from sharedgain.figlib import new_page_figure
from sharedgain.paths import output_dir

FIGDIR  = output_dir('figures')
OUTPATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(FIGDIR))), 'docs', 'figures_with_legends.pdf')

PAGE_W, PAGE_H = 210, 297       # A4 (mm)
TOP, BOTTOM, GAP = 10, 8, 4     # margins and space between figure and legend (mm)
TEXT_W    = 177                 # legend width (mm)
FONTSIZES = [7.5, 7, 6.5, 6]    # the largest size that fits the page is used
PT = 72 / 25.4                  # points per mm

plt.rcParams.update({'pdf.fonttype': 42, 'font.family': ['Arial', 'DejaVu Sans']})  # DejaVu: glyphs not in Arial

#%% Word widths from the font files (bold / italic / regular, with the DejaVu fallback)
STYLES = {'b': dict(fontweight='bold'), 'i': dict(fontstyle='italic'), 'r': {}}
fonts = {}
for key, sty in STYLES.items():
    fonts[key] = []
    for family in ['Arial', 'DejaVu Sans']:
        prop = fm.FontProperties(family=family, weight=sty.get('fontweight', 'normal'),
                                 style=sty.get('fontstyle', 'normal'))
        tt = TTFont(fm.findfont(prop, fallback_to_default=False))
        fonts[key].append((tt.getBestCmap(), tt['hmtx'], tt['head'].unitsPerEm))


def text_width(s, style, size):
    """Advance width of s in mm."""
    w = 0
    for c in s:
        for cmap, hmtx, upem in fonts[style]:
            if ord(c) in cmap:
                w += hmtx[cmap[ord(c)]][0] / upem
                break
        else:
            raise ValueError('No glyph for %r' % c)
    return w * size / PT


def layout(text, size):
    """Wrap markdown (**bold**, *italic*) to TEXT_W: list of (x, y, string, style) in mm, and the total height."""
    line_h, par_gap = 1.25 * size / PT, 0.6 * size / PT
    out, y = [], 0
    for par in text.strip().split('\n\n'):
        # split into words, each a list of (string, style) pieces (e.g. bold 'a' followed by a regular ',')
        words = [[]]
        for tok in re.findall(r'\*\*.+?\*\*|\*.+?\*|[^*]+', par):
            style = 'b' if tok.startswith('**') else 'i' if tok.startswith('*') else 'r'
            for part in re.split(r'(\s+)', tok.strip('*')):
                if part.isspace():
                    words.append([])
                elif part:
                    words[-1].append((part, style))
        x = 0
        space = text_width(' ', 'r', size)
        for word in filter(None, words):
            w = sum(text_width(s, sty, size) for s, sty in word)
            if x > 0 and x + w > TEXT_W:
                x, y = 0, y + line_h
            for s, sty in word:
                out.append((x, y, s, sty))
                x += text_width(s, sty, size)
            x += space
        y += line_h + par_gap
    return out, y - par_gap


#%% Existing figures: main figures first, then supplementary
names = [m.group(1) for f in os.listdir(FIGDIR) if (m := re.fullmatch(r'Figure_(S?\d+)\.pdf', f))]
names.sort(key=lambda n: (n.startswith('S'), int(n.lstrip('S'))))

writer = PdfWriter()
for name in names:
    page  = PdfReader(os.path.join(FIGDIR, 'Figure_%s.pdf' % name)).pages[0]
    fig_w, fig_h = float(page.mediabox.width) / PT, float(page.mediabox.height) / PT
    legendpath = os.path.join(FIGDIR, 'Figure_%s_legend.md' % name)
    if os.path.exists(legendpath):
        with open(legendpath, encoding='utf-8') as f:
            text = f.read()
    else:
        text = '**Figure %s** | [no legend available yet]' % name
        print('Figure %s: no legend file' % name)

    y0 = TOP + fig_h + GAP
    for size in FONTSIZES:
        words, h = layout(text, size)
        if y0 + h <= PAGE_H - BOTTOM:
            break
    else:
        raise ValueError('Figure %s: legend does not fit below the figure' % name)

    fig = new_page_figure(PAGE_W, PAGE_H)
    ascent = 0.9 * size / PT
    for x, y, s, sty in words:
        fig.text(((PAGE_W - TEXT_W) / 2 + x) / PAGE_W, 1 - (y0 + y + ascent) / PAGE_H, s, fontsize=size,
                 ha='left', va='baseline', parse_math=False, **STYLES[sty])
    buf = io.BytesIO()
    fig.savefig(buf, format='pdf')
    plt.close(fig)

    canvas = writer.add_page(PdfReader(buf).pages[0])
    canvas.merge_transformed_page(page, Transformation().translate((PAGE_W - fig_w) / 2 * PT,
                                                                   (PAGE_H - TOP - fig_h) * PT))
    writer.add_outline_item(title='Figure %s' % name, page_number=len(writer.pages) - 1)
    print('Figure %s: legend %.1f pt, content ends at %.0f of %d mm' % (name, size, y0 + h, PAGE_H))

writer.write(OUTPATH)
print('Saved %s (%d pages)' % (OUTPATH, len(names)))
