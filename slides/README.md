# Presentation decks

Open either HTML file in a browser. Both work offline; no install needed.

| File | Use |
|---|---|
| `CitiBike_PresentationDeck.html` | The deck we present (18 slides, about 11 minutes). |
| `CitiBike_LearningDeck.html` | Same slides plus a notes panel: script with cue lines, what is going on, numbers to remember, likely questions and traps. Starts with a run sheet (who speaks when) and ends with two Q&A practice slides and a glossary. |

Keys: left/right arrows or space to move, **F** full screen, **D** dark mode, **P** practice mode (blurs the script; click to reveal), **T** per-slide timer, **R** replay a slide's animation.

## Rebuilding

Both decks come from one source, `deck_template.html`, so they stay in sync.

1. `python slides/make_chartdata.py` (run from the repo root): recomputes `slides/chartdata.json` from `data_processed/` (the committed station-hour table, split dates and test predictions). No raw trip data is used.
2. `cd slides` then `python build.py`: writes both HTML decks.

The decks were built with Claude Code; see `AI_USE.md`.
