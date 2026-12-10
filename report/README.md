# Final report

- `Dubbing_NPTEL_Final_Report_IEEE.pdf`: the submitted report, IEEE two-column format (33 pages).
- `Dubbing_NPTEL_Final_Report_full.pdf`: the long version (77 pages) with every section, the cluster-jobs appendix and a glossary.

## Sources

- `src/`: the long report as HTML parts (`00_front.html` to `10_end.html`) with `style.css`.
  `build.py` prints it to PDF with headless Chrome. `make_figs.py` draws the figures in `figs/` from the result files in `../results`.
- `ieee/`: the IEEE version. `convert.py` turns the HTML parts into LaTeX (`body/`), `post.py`, `trim.py` and `fixrefs.py`
  add equations, shorten the text to IEEE length and repair cross-references, and `figs_ieee.py` redraws the figures at column width.
  `build.sh` runs the whole chain and compiles `main.tex` with XeLaTeX (IEEEtran class; needs the Times New Roman,
  Nirmala UI and Consolas fonts that ship with Windows).
