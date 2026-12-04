# u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/narraalsava-oss/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/narraalsava-oss/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Undervisited Radar — rank the next Roblox breakout. Given one snapshot of small games (each with 14 daily visit counts), predict which eligible games (under 25,000 total visits) will pass 100,000 visits within the next 30 days, likeliest first.

## How it works

Naive rankings (most visits yesterday, most total visits, fastest raw growth) fail: one-day spikes dominate any "recent level" ranking, and breakouts accelerate hard *after* the snapshot, so the snapshot only shows the growth phase starting. What actually predicts a breakout: a sustained, spike-cleaned recent level of roughly 300–1,000 visits/day, a positive robust trend, a high share of visits that became favorites, long sessions, and young age — plus the snapshot's platform drift, which separates no-breakout weeks cleanly (the whole platform drifts down hardest when nothing breaks out).

The program is a logistic regression over 17 spike-robust features per game:

- **Spike-cleaned series**: a day is replaced by the median of its ±2-day neighbours when it exceeds 3× that median and is over 50.
- **Level / trend**: mean of the active (post-release) days, mean of the last 3 days, log-ratios of recent vs early days and of second vs first half of the active window.
- **Headroom**: `need = (100,000 − visits) / 30`, and the gaps between level/recent and need in log space.
- **Quality signals**: favorites share, average session length, log age, young-age flags (≤5, ≤14 days).
- **Spike trap**: max daily / median non-zero daily (a huge spike with a flat base scores against a game).
- **Platform drift**: mean log change of the top-30 games' daily visits (last 7 vs first 7 days, spike-cleaned).

Weights were fitted on all 2,325 eligible games of the 12 public practice snapshots (68 breakouts) with L2-regularised gradient descent (λ=10, 500 iterations). The decision threshold (0.16) was chosen by leave-one-snapshot-out validation: 11 of 12 practice snapshots score ≥ 0.4 (mean 0.66), and all three no-breakout weeks correctly output an empty list. The decision rule outputs the top 10 games with P ≥ 0.16, or an empty list when no game reaches the threshold — an empty list is the only passing answer on a no-breakout week.

## Run it locally

```sh
mkdir -p /tmp/in /tmp/out
cp <snapshot>.in /tmp/in/
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out node main.ts
cat /tmp/out/<snapshot>.out
```

Node 22, stdlib only, no dependencies, no network. Deterministic: two runs produce identical bytes. Runs in well under the 2-second per-case cap.

## Files

- `main.ts` — the program (reads `MAKEFUN_INPUT_DIR`, writes `MAKEFUN_OUTPUT_DIR`).
- `weights.json` — fitted logistic weights + standardisation means/sds + decision constants.
- `LICENSE` — MIT.
- `.makefun/owner.json` — entry ownership claim.

---

<sub>Entered on [make.fun](https://make.fun/?ref=gfeqjfrp&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
