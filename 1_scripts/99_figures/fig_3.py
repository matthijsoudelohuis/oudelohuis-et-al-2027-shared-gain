"""
Publication Figure 3 (scaffold): supra-Poisson variability (overdispersion) follows from additive
population input to a nonlinear transfer function. Panel plan in docs/figures.md.
"""

import os
from sharedgain.figlib import new_page_figure, add_top_row_panels, save_pdf
from sharedgain.paths import output_dir

# Figure output directory. Override by editing this path (or reassigning FIGDIR before calling
# make_figure()/save_pdf if importing this module elsewhere).
FIGDIR = output_dir('figures')


def make_figure():
    """Build Figure 3 at final print size (183 x 247 mm, full page).

    Currently just a placeholder scaffold: four top-row panels (a-d), spaced 40 mm apart,
    labeled and ready to be replaced with real panel content. Additional rows of panels
    should be added below as the figure is fleshed out.
    """
    fig = new_page_figure()
    axes = add_top_row_panels(fig, letters=('a', 'b', 'c', 'd'))
    # TODO: replace placeholder axes[i] content with real panels per the plan above.
    return fig


if __name__ == '__main__':
    fig = make_figure()
    save_pdf(fig, os.path.join(FIGDIR, 'Figure_3.pdf'))
