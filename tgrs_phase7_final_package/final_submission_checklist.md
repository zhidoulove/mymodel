# Phase 7 Final Submission Checklist

## Generated Files

- `manuscript_tgrs_ieee.tex`: IEEEtran LaTeX manuscript source.
- `references.bib`: BibTeX reference database using IEEE-style keys.
- `manuscript_tgrs_clean.md`: cleaned Markdown manuscript with the unresolved reference TODO removed from the final text.
- `figures/`: qualitative comparison figures copied into the package.
- `cover_letter.md`: editable journal cover letter draft.
- `ai_disclosure_statement.md`: editable AI-use disclosure draft.

## Must Fix Before Submission

- Replace placeholder author names, affiliations, correspondence, funding, and acknowledgments in the LaTeX file.
- Verify whether TGRS requires a specific AI disclosure location or wording in ScholarOne.
- Verify DINOv3 bibliographic metadata if the arXiv record changes before submission.
- Add official Sentinel-2 data documentation citation if the final journal checklist requires data-source documentation beyond Google Earth Engine and CEMS.
- Decide whether to add a boundary-specific metric or boundary zoom-in figure; this is non-blocking but would strengthen the boundary-improvement claim.
- Consider an explicit validation split for the public EU_BA release if time permits.

## Formatting Notes

- The LaTeX source uses `IEEEtran` journal mode and external BibTeX references.
- Figure paths are relative to the package root, e.g., `figures/fig_cbas_main_qualitative.png`.
- The package could not be compiled locally because LaTeX/Pandoc tools are not installed in the current environment.
