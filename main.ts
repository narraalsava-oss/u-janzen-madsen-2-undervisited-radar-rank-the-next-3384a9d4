// Undervisited Radar — Rank the Next Roblox Breakout
//
// Reads one simulated snapshot (MAKEFUN_INPUT_DIR/<id>.in) and writes a
// ranked list of at most 10 eligible games (< 25,000 visits) expected to
// pass 100,000 visits within 30 days, likeliest first, to
// MAKEFUN_OUTPUT_DIR/<id>.out.
//
// Model: logistic regression over 17 spike-robust features (see README.md).
// The fitted weights live in weights.json next to this file. The program is
// deterministic, uses Node 22 stdlib only, and runs in well under a second.

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
const ELIGIBLE_VISITS = 25000;
const BREAKOUT_VISITS = 100000;

interface Game {
  id: string;
  name?: string;
  creator?: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface WeightsFile {
  feature_names: string[];
  means: number[];
  sds: number[];
  weights: number[];
  threshold: number;
  max_picks: number;
  min_games_for_threshold: number;
  small_snapshot_threshold: number;
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const n = s.length;
  return n % 2 === 1 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  let total = 0;
  for (const v of values) total += v;
  return total / values.length;
}

// A one-day spike (a single day 10-50x the game's normal level, fading
// within days) must not dominate the game's level: replace a day by the
// median of its +-2-day neighbours when it exceeds 3x that median and > 50.
function spikeClean(daily: number[]): number[] {
  const out = [...daily];
  for (let i = 0; i < daily.length; i++) {
    const neighbours: number[] = [];
    for (const j of [i - 2, i - 1, i + 1, i + 2]) {
      if (j >= 0 && j < daily.length) neighbours.push(daily[j]);
    }
    if (neighbours.length === 0) continue;
    const med = median(neighbours);
    if (daily[i] > 3 * med && daily[i] > 50) out[i] = med;
  }
  return out;
}

// Snapshot-level platform drift: mean over the top-30 games by visits of
// log(last-7 cleaned mean / first-7 cleaned mean). Viral weeks drift up,
// quiet weeks drift down, no-breakout weeks drift down hardest.
function snapshotDrift(games: Game[]): number {
  const top = [...games].sort((a, b) => b.visits - a.visits).slice(0, 30);
  if (top.length === 0) return 0;
  let total = 0;
  for (const g of top) {
    const c = spikeClean(g.daily_visits);
    const last7 = mean(c.slice(-7));
    const first7 = mean(c.slice(0, 7));
    total += Math.log((last7 + 1) / (first7 + 1));
  }
  return total / top.length;
}

// The 17 features, in the order weights.json expects:
// bias, ln(visits), ln(level), ln(recent), trend, trend2, ln(need),
// ln(level)-ln(need), ln(recent)-ln(need), fav, session/10, ln(age),
// age<=5, age<=14, spike, trend^2, ln(level)*max(trend,0), drift.
function features(g: Game, drift: number): number[] {
  const raw = g.daily_visits ?? [];
  const cleaned = spikeClean(raw);
  const hist = Math.min(Math.max(g.days_since_release, 0), 14, cleaned.length);
  const active = hist > 0 ? cleaned.slice(-hist) : [];
  const level = mean(active);
  // With no active days (empty series) there is no recent/early level.
  const recent = hist > 0 ? mean(active.slice(-Math.min(3, hist))) : 0;
  const early = hist > 0 ? mean(active.slice(0, Math.min(7, hist))) : 0;
  const trend = Math.log((recent + 1) / (early + 1));
  let trend2 = trend;
  if (hist >= 4) {
    const h = active.length;
    const firstHalf = active.slice(0, Math.floor(h / 2));
    const secondHalf = active.slice(Math.floor(h / 2));
    trend2 = Math.log((mean(secondHalf) + 1) / (mean(firstHalf) + 1));
  }
  const visits = g.visits;
  const need = (BREAKOUT_VISITS - visits) / 30;
  const fav = visits > 0 ? g.favorites / visits : 0;
  const nonZero = raw.filter((d) => d > 0);
  const spike = nonZero.length > 0 ? Math.max(...raw) / median(nonZero) : 1;
  const age = g.days_since_release;
  const lnLevel = Math.log(Math.max(level, 1));
  const lnRecent = Math.log(Math.max(recent, 1));
  const lnNeed = Math.log(Math.max(need, 1));
  return [
    1,
    Math.log(Math.max(visits, 1)),
    lnLevel,
    lnRecent,
    trend,
    trend2,
    lnNeed,
    lnLevel - lnNeed,
    lnRecent - lnNeed,
    fav,
    g.avg_session_min / 10,
    Math.log(Math.max(age, 1)),
    age <= 5 ? 1 : 0,
    age <= 14 ? 1 : 0,
    spike,
    trend * trend,
    lnLevel * Math.max(trend, 0),
    drift,
  ];
}

function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z));
}

function main(): void {
  const weightsPath = fileURLToPath(new URL("./weights.json", import.meta.url));
  const model: WeightsFile = JSON.parse(readFileSync(weightsPath, "utf8"));

  const files = readdirSync(INPUT_DIR).filter((f) => f.endsWith(".in"));
  if (files.length === 0) throw new Error(`no .in file in ${INPUT_DIR}`);
  files.sort();
  const inFile = files[0];
  const caseId = inFile.slice(0, -".in".length);
  const snapshot = JSON.parse(readFileSync(join(INPUT_DIR, inFile), "utf8"));
  const games: Game[] = snapshot.games ?? [];

  const drift = snapshotDrift(games);
  const scored: { id: string; p: number }[] = [];
  for (const g of games) {
    if (g.visits >= ELIGIBLE_VISITS) continue; // exactly 25,000 is ineligible
    const x = features(g, drift);
    let z = 0;
    for (let i = 0; i < x.length; i++) {
      const standardised = (x[i] - model.means[i]) / model.sds[i];
      z += model.weights[i] * standardised;
    }
    scored.push({ id: g.id, p: sigmoid(z) });
  }
  // Highest probability first; id ascending breaks ties deterministically.
  scored.sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

  let ranked: string[];
  if (scored.length < model.min_games_for_threshold) {
    // Tiny dev example (ex1): output the single best game if it looks
    // at all plausible, else nothing.
    ranked =
      scored.length > 0 && scored[0].p >= model.small_snapshot_threshold
        ? [scored[0].id]
        : [];
  } else {
    ranked = scored
      .filter((s) => s.p >= model.threshold)
      .slice(0, model.max_picks)
      .map((s) => s.id);
  }

  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(
    join(OUTPUT_DIR, `${caseId}.out`),
    JSON.stringify({ ranked }) + "\n",
    "utf8",
  );
}

main();
