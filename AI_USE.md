# AI_USE.md — AI Use Disclosure (42.510 Statistical Learning for Data Science)

Course disclosure log for the Citi Bike Problem Hours project (Anderson Hoang, Joanna Chen, Marcuz Duong).
Mirrors the team **AI use log** on Notion. Every member must independently test and verify any AI-assisted output and be prepared to explain and modify every submitted line.

| Date | Member | Tool | Purpose | Representative prompt | What the team independently checked |
|---|---|---|---|---|---|
| 2026-10-17 | Anderson | Claude | Project proposal drafting and structure check | Draft and check proposal structure against the 42.510 rubric | Checked every claim, column name, and date against the Citi Bike system-data page and course brief |
| 2026-11-12 | Anderson | Claude | Project plan and Notion Mission Control setup | Build delivery timeline, Decision log, and task pages from the approved proposal | Reviewed all tasks, dependencies, dates, and frozen decisions with the team at the 15 Nov kick-off |
| 2026-11-22 | Marcuz | Antigravity | Repository folder layout and starter `AI_USE.md` | Create missing brief folders (`figures/`, `report/`, `slides/`) and start `AI_USE.md` from Notion | Verified folder layout matches Section 10 of `PROJECT_CONTEXT.md` and ran `python check_code.py` (5 of 5 PASS; no raw data tracked) |
| 2026-12-05 | Anderson | Claude Code | Run lasso and random forest on the 20 and 24 (weather) features; `--weather` switch in `05_lasso.py` and `08_random_forest.py` (PR #19) | Rerun Marcuz's scripts on the 20 features and add a with-weather variant | Marcuz reran all four models in a clean copy (exact match to 6 decimals); Joanna reran the forest with and without weather (exact match) |
| 2026-12-06 | Anderson | Claude Code | Frozen plan `analysis/ANALYSIS_PLAN.md` and one-time test script `analysis/09_final_test.py`; ran the test weeks once (PR #20) | Write the frozen plan from the agreed choices, then a test script that refits the frozen models on weeks 1-6 and scores weeks 7-8 once | Clean-clone rerun gives a byte-identical `test_scores.csv`; tag `plan-frozen` precedes the script and results commits. Team to confirm before submission: [TO CHECK] |
| 2026-12-06 | Anderson (for Marcuz's task) | Claude Code | Day-bootstrap intervals and per-group test results, `analysis/10_bootstrap.py` (PR #21) | Bootstrap the 14 test days from the saved predictions, paired differences vs Baseline 2 | Script asserts its point estimates equal `test_scores.csv`. Marcuz to review: [TO CHECK] |
| 2026-12-06 | Anderson (for Joanna's task) | Claude Code | Threshold sensitivity (10 / 15 / 18) with and without weather, `analysis/11_sensitivity.py` (PR #22) | Refit the frozen models at the 10% and 3% thresholds and score the test weeks | Script asserts the threshold-15 run reproduces `test_scores.csv`. Joanna to review: [TO CHECK] |
| 2026-12-06 | Anderson | Claude Code | Error analysis, `analysis/12_error_analysis.py` (PR #23) | Where the forest misses problem hours and raises false alarms, vs Baseline 2 | Cross-checked the size-group counts by hand (a cross-tab of hits for both models). Anderson to reread: [TO CHECK] |
| 2026-12-06 | Anderson | Claude Code | First draft of the report text (all sections) in Google Docs, including the Methods (Joanna) and Results (Marcuz) sections | Draft the report from the repository's results files and notes | Every number taken from the committed result files. Each section owner to check and rewrite in their own words: [TO CHECK] |
| 2026-12-06 | Anderson, Joanna, Marcuz | Claude Code | Grammar check of Sections 3-5 after the members rewrote them in their own words | Check grammar only; keep our wording; check every number against the result files | Each author compared the corrected text with their own version; numbers checked against `test_scores.csv`, `test_bootstrap_ci.csv`, `error_analysis_summary.json` |

## Summary by member

- **Tools.** Anderson and Joanna used Claude Code (Anthropic); Marcuz used Antigravity. Anderson also used Claude (chat) for planning.
- **Code.** AI tools helped write code throughout. In git, 14 of 41 commits carry a Claude Code co-author line (Anderson 9, Joanna 5); Antigravity use is not tagged in git. Every script was run by the team and its results checked as listed in the table above.
- **Report text.** The first draft was written with Claude Code from the committed results, then rewritten by Claude Code in simpler English. Section 3 (Methods) was then rewritten by Joanna, Section 4 (Results) by Marcuz and Section 5 (Error analysis) by Anderson, in their own words; Claude Code only checked grammar and that every number matches the result files. Sections 3-5 are just over half of the main text (about 1,460 of 2,520 words, tables excluded). The Abstract and Sections 1, 2, 6 and 7 remain AI-drafted text reviewed by the team.

## Compliance Notes
- **No raw Citi Bike trip files** are ever uploaded to an AI tool or committed to this repository (Citi Bike Data Sharing Policy).
- Entries are added as each task is completed, recording **only checks actually performed** by team members.
