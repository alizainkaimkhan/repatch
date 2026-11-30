# CSE 694 final report: RePatch

Overleaf-ready LaTeX source.

- `main.tex`, `refs.bib`: the report (compile with pdfLaTeX + BibTeX; Overleaf does this automatically)
- `figures/method.tex`: Figure 1 (TikZ); `figures/*.pdf`: Figures 2-3
- `tables/*.tex`: Tables 2-6, generated from the evaluation files
- `scripts/make_figures.py`: regenerates `tables/` and `figures/*.pdf` from the repo's `runs/` folder:
  `python scripts/make_figures.py --runs <repo>/runs --out .`

Before submitting, replace the placeholder repository URL in `\repourl` (top of `main.tex`).
