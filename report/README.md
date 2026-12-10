# Final report

- `Dubbing_NPTEL_Lectures_into_Indian_Languages.pdf`: the submitted report, IEEE two-column format.
- `Dubbing_NPTEL_Lectures_into_Indian_Languages_Extended_Version.pdf`: an earlier, longer version (77 pages) with extra detail on each study.

Demonstration videos referenced in the report are in [`../demo`](../demo).

## Sources

- `ieee/`: LaTeX source of the submitted report (IEEEtran class). `main.tex` includes the sections in `body/`.
  Run `build.sh` to compile with XeLaTeX; it needs the Times New Roman, Nirmala UI and Consolas fonts that ship with Windows.
  `figs_ieee.py` redraws the figures at column width.
- `src/`: HTML source of the longer version, with `style.css`. `build.py` prints it to PDF with headless Chrome,
  and `make_figs.py` draws the figures in `figs/` from the result files in `../results`.
