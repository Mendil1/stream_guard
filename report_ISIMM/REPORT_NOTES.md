# StreamGuard ISIMM Report — Delivery Notes

## Files created

- `StreamGuard_Report_ISIMM.tex` — main LaTeX report (ready to compile).
- `references.bib` — BibTeX bibliography (18 entries; cited software/documentation entries included).
- `figures/` — copies of the 18 regenerated project plots (`01_...png` to `18_...png`), used by the report.
- `screenshots/` — real dashboard captures:
  - `dashboard_overview.png`
  - `dashboard_candidates.png`
  - `dashboard_benchmark.png`
  - `dashboard_explain.png`
  - `dashboard_methods.png`
- `StreamGuard_Report_ISIMM.pdf` — compiled PDF (58 pages at final verification).
- `Report_PTD.pdf` — alternate compiled copy present in this folder (68 pages); the canonical source is the `.tex` file above.
- `REPORT_NOTES.md` — this file.

## Compile

No system LaTeX was installed on the machine (`pdflatex`/`xelatex`/`latexmk` missing), so verification used a portable Tectonic 0.17.0 binary downloaded to the temp folder. Equivalent standard commands:

```powershell
cd report_ISIMM
tectonic StreamGuard_Report_ISIMM.tex
```

or, with a full TeX installation:

```powershell
cd report_ISIMM
pdflatex -interaction=nonstopmode StreamGuard_Report_ISIMM.tex
bibtex StreamGuard_Report_ISIMM
pdflatex -interaction=nonstopmode StreamGuard_Report_ISIMM.tex
pdflatex -interaction=nonstopmode StreamGuard_Report_ISIMM.tex
```

Final verification: Tectonic exit code 0, PDF 58 pages, no undefined references/citations in the log. Remaining log messages are minor underfull/overfull box warnings (largest previously fixed; only small ones remain).

## Cover-page names

Cover names were supplied by the team and inserted in `StreamGuard_Report_ISIMM.tex`:

- Student 1: MENDIL Mohamed Ali
- Student 2: KLAI Arij
- Student 3: JAZIRI Ines
- Supervisor: Dr. GZARA Mariem

No jury members or logos were fabricated; the cover remains typographic.

## Conventions adopted

Web research covered ISIMM/University of Monastir and Tunisian PFE-style guides. No single official ISIMM LaTeX template was found in the searched sources, so the report adopts a conservative Tunisian academic structure: formal cover page (République Tunisienne / Université de Monastir / ISIMM), dédicaces, remerciements, résumé + abstract, contents, lists of figures/tables, abbreviations, numbered chapters, bibliography, and appendices. The cover uses typographic institutional headings only; no fake university logo was drawn.

Main body language: polished academic English, consistent with the existing project report/README, with a French résumé on the preliminary pages.

## Figures, diagrams, screenshots

- All 18 project plots are copied into `figures/` and used/discussed (plots 01–06 exploratory data analysis; 07–08 candidates; 09–11 benchmark; 12/16 explainability; 13/14/17 forest views; 15 cross-validation; 18 ablation).
- TikZ diagrams created in the LaTeX source: end-to-end pipeline, Isolation Forest schematic, temporal split/rolling-origin diagram, and pre-registered ablation flowchart. The wide tree-0 figure is placed on a landscape page for legibility.
- Dashboard screenshots are real captures from the local Streamlit app (`http://127.0.0.1:8503`, routes `/`, `/candidates`, `/benchmark`, `/explain`, `/methods`) taken with headless Chrome/Puppeteer at 1680×1050 CSS viewport (device scale factor 1.5) after the pages finished rendering. They were visually inspected: sidebar date-qualified hour pills and KPIs show the final data; no DID, post text, or URL is visible.

## Numbers used (verified from regenerated artifacts)

- Corpus: 2,139,064 normalised events; 469,482 account-window rows; 227,428 feature accounts; 70 five-minute windows; 14 hour blocks.
- Split: train 367,098; validation 43,054 (+431 planted); test 59,330 (+593 planted).
- Isolation Forest: threshold 0.088031; test PR-AUC 0.7248 [0.6855, 0.7615]; precision 0.759; recall 0.8921; F1 0.8202.
- Rules: precision 0.4971, recall 1.000 (by construction), F1 0.6641.
- Robust z-score: PR-AUC 0.0074, F1 0.0214 (collapse discussed).
- Ablation: enriched NOT promoted — validation PR-AUC improves 0.6918 → 0.8164, but BURST_SPAM recall drops 0.2297 and DELETE_REPOST drops 0.1345 (> 0.05 gate). Base features remain deployed.

Stale-number grep on the final `.tex` returns zero hits for `175,718`, `0.8004`, `0.076625`, `96,878`, `44,144`, `34,696`. The value `258,041` appears once, explicitly labelled as the historical October subset, not as the final total.

## Blockers / assumptions

1. **Official template/logos:** no official ISIMM LaTeX template or logo files were available locally; the cover is typographic. If ISIMM provides an official `page de garde` model/logo, insert it and adjust the cover accordingly.
2. **LaTeX toolchain:** system TeX is not installed; the PDF was verified with portable Tectonic. On a machine with MiKTeX/TeX Live, use the pdflatex sequence above.
3. **Git:** committed and pushed at the owner's request after final verification.
