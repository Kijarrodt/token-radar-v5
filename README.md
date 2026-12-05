[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/Kijarrodt/token-radar-v5/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/Kijarrodt/token-radar-v5/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

# Token Radar v5 (radar-6)

A token launch radar for the make.fun bounty **token-radar-01**. It reads the
sealed DefiLlama snapshot (`input/snapshot.json`, 758 protocols, 40-protocol
watchlist, floor $50M, as of 2026-11-14) and writes a ranked board of
pre-token protocols, a sortable/filterable dashboard, a detail view per
protocol, and a costed farm plan for every row.

## How to run

```sh
mkdir -p out
MAKEFUN_OUTPUT_DIR=out node main.ts --input ../token-radar-01-kit/input/snapshot.json
```

Node 22.18+ (tested on Node 24). Standard library only; no network. The
program writes `out/board.json`, `out/data.js`, `out/dashboard/` (3 files),
`out/screenshots/` (4 images) and `out/dossier.json`. Two runs produce
byte-identical output (verified with `diff -r`).

## What the board says (measured on the sealed snapshot)

- **196 rows**: the 40-protocol watchlist plus 156 early pre-token protocols.
  402 live-token protocols are set aside as the model's training set, and all
  758 protocols are accounted for.
- **Top row**: Steakhouse Financial, $409.3M implied. Board total implied
  $3.36B; expected value (implied x launch odds) $953.0M.
- **Value model** — Huber robust regression of log(mcap/TVL) on log TVL,
  log age, log chain count, a young-protocol term (<180 days) and an
  Ethereum-only term, plus one empirical-Bayes shrunk effect per category,
  fitted to 120 live-token protocols:
  - fit 2.58x, leave-one-out 3.08x, walk-forward 4.46x, 10-fold 2.80x,
    time-split 3.96x (cutoff 2025-05-19), Spearman rank 0.725,
    conformal 80% intervals cover 83.3% held-out.
- **Launch odds** — fitted logistic regression on the value features plus the
  category's live fraction, winsorised 7-day growth and a known-listing-date
  dummy: 10-fold AUC **0.727**, Brier **0.213**, against a peer-fraction
  baseline of 0.646 / 0.229.
- **Every value term was tested held-out twice** (leave-one-out and
  walk-forward), and the verdicts are shown on the dashboard with both
  numbers: 6 kept (log TVL, log age, log chains, young, Ethereum-only,
  category effect), 2 dropped (7-day growth; per-category TVL slope).
  The category effect is kept on rank + time-split, not on median error:
  without it Spearman falls 0.725 -> 0.581 and the time-split worsens
  3.96x -> 4.66x. The dropped slope improves only the time-split
  (3.34x vs 3.96x) and costs LOO (3.21x vs 3.08x), 10-fold (2.88x vs 2.80x)
  and rank (0.729 vs 0.725) — one check better, three worse.

## What changed vs radar-5 (v4)

- The **value model is unchanged**: a per-category TVL slope candidate was
  fitted (guarded: n>=5, an e-fold of TVL spread, raw slope clamped to
  [-1, 1], shrink K=15) and dropped on the held-out evidence above.
- The **odds model is new in two terms**: winsorised 7-day growth and the
  known-listing-date dummy lift 10-fold AUC 0.702 -> 0.727 and Brier
  0.222 -> 0.213 on the same folds.
- The **term-test table is the evidence**: every value term's two held-out
  tests, with the reason for each verdict stated in numbers.
- **Smaller dossier**: 545,171 bytes (v4: 921,180), dashboard source
  55,869 bytes — the dossier text (56,135 bytes) fits whole under the
  65,536-byte cap, nothing cut.
- Four real screenshots of the dashboard (1280x800): board, detail view
  (Steakhouse Financial), Dexs-filtered view, model view.

## Gate

All seven rows of the gate in RULES.txt were checked locally against the
program's output (script in the build notes, not shipped): dashboard_files,
board_file, sorted_by_value, coverage (40/40), farm_steps (196/196),
screenshots (4 JPEGs, 72–112 KB, 1280x800), dossier_matches. All pass.

`grade-local` cannot run for this competition: the kit's CLI answers that
token-radar-01 is a program/v1 competition whose scorer and reference data
are not published in the kit — the house grades it from its own competition
directory. The numbers above are the entry's own held-out measurements, not
a local grade.

## Layout

- `main.ts` — entrypoint: read the snapshot, score the board, write the outputs.
- `lib/model.ts` — board construction, farm plans, coverage/self-checks.
- `lib/regression.ts` — Huber value fit, odds fit, all held-out validations,
  conformal intervals, per-term ablation suite.
- `vendor/makefun-board.ts` — the kit's dossier builder (unmodified).
- `dashboard/` — `index.html`, `app.css`, `app.js`: the page. No network:
  no external address in any attribute, stylesheet or import.
- `screenshots/` — board, detail, filtered, model views of the dashboard.

## License

MIT — see `LICENSE`. Owner claim in `.makefun/owner.json`.
