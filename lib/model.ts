// The token radar's model, radar-6: one snapshot of the protocol universe in, one ranked board out.
//
// radar-6 scores every rankable pre-token protocol with the fitted value model
// in lib/regression.ts (Huber slopes + empirical-Bayes category effects, the
// same value model as radar-5 — a per-category TVL slope candidate was fitted
// and dropped on the held-out evidence), validates itself held-out five ways
// plus conformal intervals plus one ablation test per value term, and prices
// every row's chance of ever launching a token with a fitted logistic odds
// model (value features + category live fraction + winsorised 7-day growth +
// a known-listing-date dummy).
//
//   implied = TVL x exp(b0) x tvlFactor x ageFactor x chainFactor
//                   x youngFactor x ethFactor x categoryEffect
//
// Every factor is shown per row in the detail drawer, so the board's
// arithmetic is checkable row by row. The 7-day growth figure is NOT a value
// input: it was fitted in four forms and dropped on the held-out evidence
// (see lib/regression.ts) — it lives in the odds model instead, where it
// helps. Growth is still shown on every row: the board never hides a figure
// the snapshot carries.

import {
  ageDays,
  fitOddsModel,
  fittableLive,
  mcapTvl,
  predictMultiple,
  predictOdds,
  validateAll,
} from './regression.ts';
import type { FittedOdds, FittedValue, TermTest, ValidationSuite } from './regression.ts';

/** The snapshot's protocol entry: exactly the ten fields the sealed input carries. */
export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

/** The whole snapshot document. */
export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

/** The model's version label: the dashboard names it. */
export const MODEL_VERSION = 'radar-6';

/** Categories whose protocols are wrappers, bridges or exchanges: they take no effect and no slope. */
export const WRAPPER_CATEGORIES = new Set([
  'Bridge',
  'Canonical Bridge',
  'Cross Chain Bridge',
  'Liquid Staking',
  'Liquid Restaking',
  'Restaked BTC',
  'CEX',
]);

/** A farm step: the action, what it costs, and how long it takes. */
export interface FarmStep {
  text: string;
  cost: string;
  time: string;
}

/** A farm plan's costed verdict: what the farm costs, and what it is worth. */
export interface FarmVerdict {
  total_cost_usd: number;
  capital_usd: number;
  gas_usd: number;
  expected_value_usd: number;
  value_per_dollar: number;
  verdict: 'Farm' | 'Watch' | 'Skip';
}

/** How the snapshot's 758 protocols are accounted for: board, live, or excluded with a reason. */
export interface Coverage {
  total: number;
  board: number;
  live: number;
  excluded_cex: number;
  excluded_versioned: number;
  excluded_wrapped: number;
  change_7d_pct: number;
  listed_at_pct: number;
}

/** One row of board.json: the ranked board's row. */
export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  age_days: number | null;
  implied_value_usd: number;
  interval_low_usd: number;
  interval_high_usd: number;
  launch_odds: number;
  launch_odds_peers: number;
  expected_value_usd: number;
  farm_verdict: FarmVerdict;
  model: {
    multiple: number;
    category_effect: number;
    tvl_factor: number;
    age_factor: number;
    chain_factor: number;
    young_factor: number;
    eth_factor: number;
    age_days: number | null;
  };
  farm_steps: string[];
}

/** The dashboard's compact view of one row, with the farm plan carried in full. */
export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  age_days: number | null;
  implied_value_usd: number;
  interval_low_usd: number;
  interval_high_usd: number;
  launch_odds: number;
  launch_odds_peers: number;
  expected_value_usd: number;
  farm_verdict: FarmVerdict;
  multiple: number;
  category_effect: number;
  tvl_factor: number;
  age_factor: number;
  chain_factor: number;
  young_factor: number;
  eth_factor: number;
  farm_steps: string[];
  watchlist: boolean;
}

/** A live-token protocol: it already trades, so the board shows the market's own value, not a model's. */
export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
  mcap_tvl: number | null;
}

/** One category's regression effect, with the live sample it came from. */
export interface CategoryEffect {
  category: string;
  effect: number;
  sample: number;
  multiple_at_ref: number;
}

/** Everything the dashboard needs: the board, the live set, the regression and the model it runs. */
export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model_version: string;
  regression: { beta: number[]; effects: CategoryEffect[]; odds_beta: number[] };
  fitted: { fit_n: number; fit_median_ratio: number };
  validation: {
    loo_median_ratio: number;
    loo_n: number;
    walkforward_median_ratio: number;
    walkforward_n: number;
    ten_fold_median_ratio: number;
    ten_fold_n: number;
    time_split_median_ratio: number;
    time_split_n: number;
    time_split_cutoff: string;
    conformal_coverage: number;
    conformal_half_width_ratio: number;
    conformal_by_category: { category: string; half_width_log: number }[];
    rank_correlation: number;
    odds_auc: number;
    odds_brier: number;
    odds_baseline_auc: number;
    odds_baseline_brier: number;
    odds_n: number;
    term_tests: TermTest[];
  };
  coverage: Coverage;
  watchlist_size: number;
  board_size: number;
  early_size: number;
  live_size: number;
  global_multiple: number;
  global_sample: number;
  total_implied_usd: number;
  total_expected_usd: number;
  rows: RadarRow[];
  live: LiveRow[];
}

/** Why the snapshot is not one this model can score. */
export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

/** Whether a protocol records no token at all. */
export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

/** DefiLlama's version-marker rule: a name ending in a release is a pool of another protocol. */
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;

/** A name carrying a whole word wrapped, staked or staking is a product of a token that trades. */
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;

/** A name beginning with an exchange's name is that exchange's product, not a protocol of its own. */
const EXCHANGE_NAME = /^(Binance|Coinbase|Bybit|Kraken|Bitget|OKX|Bitfinex|Gemini)\b/i;

/** Whether a protocol is one the board may rank: pre-token, not an exchange, not a versioned pool. */
export function isRankable(p: SnapshotProtocol): boolean {
  return isPreToken(p) && p.category !== 'CEX' && !VERSIONED.test(p.name);
}

/**
 * Whether a protocol belongs on the ranked board: rankable, and not a wrapped, staked or bridged
 * product of a token that already trades. A bridge or a liquid-staking receipt will never launch a
 * token of its own, so ranking it by implied value would be a category error: WBTC at the top of
 * the board would say the radar cannot tell a wrapper from a protocol. The watchlist's own rule
 * (RULES.txt) excludes the same protocols; the board applies it at every TVL, not just above the
 * floor. The watchlist itself is always included whole, whatever this rule says.
 */
export function isBoardRankable(p: SnapshotProtocol): boolean {
  if (!isRankable(p)) return false;
  if (p.category !== null && WRAPPER_CATEGORIES.has(p.category)) return false;
  if (p.category === 'Stablecoin Wrapper') return false;
  if (WRAPPED_WORD.test(p.name)) return false;
  if (EXCHANGE_NAME.test(p.name)) return false;
  return true;
}

/** The snapshot's protocol by slug. */
function bySlug(protocols: SnapshotProtocol[]): Map<string, SnapshotProtocol> {
  return new Map(protocols.map((p) => [p.slug, p]));
}

const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;

/**
 * The implied value one protocol gets under the fitted regression, broken into its factors so the
 * detail drawer can show the arithmetic. The multiple is the regression's prediction
 * (guard-clamped to [0.005, 20], which never binds on this snapshot); the factors multiply to it:
 * multiple = exp(beta0) x tvlFactor x ageFactor x chainFactor x youngFactor x ethFactor
 *            x categoryEffect.
 * The 7-day growth figure is NOT an input to the value model: it was fitted in four forms and
 * dropped on the held-out evidence (lib/regression.ts). It is used in the odds model instead.
 */
export function impliedValue(
  protocol: SnapshotProtocol,
  asOf: string,
  fitted: FittedValue,
): { implied: number; multiple: number; categoryEffect: number; tvlFactor: number; ageFactor: number; chainFactor: number; youngFactor: number; ethFactor: number; age: number | null } {
  const age = ageDays(asOf, protocol.listed_at);
  const multiple = predictMultiple(fitted, protocol, asOf);
  const a = age ?? 365;
  const logTvl = Math.log(protocol.tvl_usd / 1e8);
  const tvlFactor = Math.exp(fitted.beta[1]! * logTvl);
  const ageFactor = Math.exp(fitted.beta[2]! * Math.log((a + 1) / 366));
  const chainFactor = Math.exp(fitted.beta[3]! * Math.log(Math.max(protocol.chains.length, 1)));
  const youngFactor = a < 180 ? Math.exp(fitted.beta[4]!) : 1;
  const ethFactor = protocol.chains.length === 1 && protocol.chains[0] === 'Ethereum' ? Math.exp(fitted.beta[5]!) : 1;
  const effect = protocol.category !== null ? (fitted.effects.get(protocol.category) ?? 0) : 0;
  const categoryEffect = Math.exp(effect);
  const implied = Math.max(1, Math.round(protocol.tvl_usd * multiple));
  return { implied, multiple, categoryEffect, tvlFactor, ageFactor, chainFactor, youngFactor, ethFactor, age };
}

/**
 * One protocol's launch odds under the fitted logistic odds model: the value model's
 * features plus the category's live-token fraction, the winsorised 7-day growth and
 * a known-listing-date dummy. The odds are clamped to [0.05, 0.95]; `peers` is the
 * number of protocols in the category the fraction came from.
 */
export function tokenOdds(
  p: SnapshotProtocol,
  snapshot: Snapshot,
  odds: FittedOdds,
): { odds: number; peers: number } {
  return predictOdds(odds, p, snapshot.as_of, snapshot.protocols);
}

/** What one farm plan costs in total: the capital plus every transaction's gas, including the weekly actions over the hold. */
export function farmCost(p: SnapshotProtocol, age: number | null): { total_usd: number; capital_usd: number; gas_usd: number } {
  const chain = chainOf(p);
  const gas = gasFor(chain);
  const capital = capitalFor(p);
  const hold = holdDaysFor(age);
  const second = secondChainOf(p);
  const weeks = Math.max(1, Math.ceil(hold / 7));
  let gasUsd = gas.perTxUsd * (3 + weeks);
  let capitalUsd = capital;
  if (second !== null) {
    gasUsd += gasFor(second).perTxUsd;
    capitalUsd += Math.max(25, Math.round(capital / 2));
  }
  const total = Math.round(capitalUsd + gasUsd);
  return { total_usd: total, capital_usd: capitalUsd, gas_usd: Math.round(gasUsd * 100) / 100 };
}

/** The farm verdict: expected value per dollar of farm cost. Farm means the prize dwarfs the cost. */
export function farmVerdictFor(expectedValueUsd: number, cost: { total_usd: number; capital_usd: number; gas_usd: number }): FarmVerdict {
  const ratio = expectedValueUsd / Math.max(cost.total_usd, 1);
  const verdict: 'Farm' | 'Watch' | 'Skip' = ratio >= 10000 ? 'Farm' : ratio >= 1000 ? 'Watch' : 'Skip';
  return {
    total_cost_usd: cost.total_usd,
    capital_usd: cost.capital_usd,
    gas_usd: cost.gas_usd,
    expected_value_usd: Math.max(1, Math.round(expectedValueUsd)),
    value_per_dollar: Math.round(ratio),
    verdict,
  };
}

/** The protocols the board ranks, strongest first, with ranks 1..n. */
export function buildBoard(snapshot: Snapshot, fitted: FittedValue, validation: ValidationSuite, odds: FittedOdds): BoardRow[] {
  const index = bySlug(snapshot.protocols);
  const chosen = new Map<string, SnapshotProtocol>();
  // The watchlist is the floor: every slug, even one the snapshot no longer carries (it cannot, but
  // the board's coverage is the gate's row and is never gambled on a missing record).
  for (const slug of snapshot.watchlist) {
    const p = index.get(slug);
    if (p !== undefined) chosen.set(slug, p);
  }
  // The early radar: every board-rankable pre-token protocol, above and below the watchlist floor,
  // no arbitrary cap. A chosen protocol stays chosen; the board is the whole rankable universe
  // of protocols that could plausibly launch a token of their own.
  const early = snapshot.protocols
    .filter((p) => !chosen.has(p.slug) && isBoardRankable(p))
    .sort((a, b) => b.tvl_usd - a.tvl_usd || (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0));
  for (const p of early) chosen.set(p.slug, p);

  // Each row's conformal 80% interval: its own category's half-width where the category has enough
  // held-out residuals, else the global half-width. The half-widths are priced from the
  // leave-one-out residuals, so the interval is an honest statement of the model's error.
  const halfFor = (p: SnapshotProtocol): number => {
    if (p.category !== null) {
      const h = validation.conformal.by_category.get(p.category);
      if (h !== undefined) return h;
    }
    return validation.conformal.global_half_width_log;
  };

  const scored = [...chosen.values()].map((p) => {
    const v = impliedValue(p, snapshot.as_of, fitted);
    const half = halfFor(p);
    const oddsRow = tokenOdds(p, snapshot, odds);
    const expected = v.implied * oddsRow.odds;
    const verdict = farmVerdictFor(expected, farmCost(p, v.age));
    return { p, ...v, half, odds: oddsRow, expected, verdict };
  });
  scored.sort((a, b) => b.implied - a.implied || (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0));
  return scored.map((s, i) => ({
    rank: i + 1,
    slug: s.p.slug,
    name: s.p.name,
    category: s.p.category,
    chains: s.p.chains,
    tvl_usd: s.p.tvl_usd,
    change_7d: s.p.change_7d,
    mcap_usd: s.p.mcap_usd,
    listed_at: s.p.listed_at,
    gecko_id: s.p.gecko_id,
    symbol: s.p.symbol,
    token_status: 'pre-token',
    age_days: s.age,
    implied_value_usd: s.implied,
    interval_low_usd: Math.max(1, Math.round(s.implied * Math.exp(-s.half))),
    interval_high_usd: Math.max(1, Math.round(s.implied * Math.exp(s.half))),
    launch_odds: s.odds.odds,
    launch_odds_peers: s.odds.peers,
    expected_value_usd: Math.max(1, Math.round(s.expected)),
    farm_verdict: s.verdict,
    model: {
      multiple: round4(s.multiple),
      category_effect: round4(s.categoryEffect),
      tvl_factor: round4(s.tvlFactor),
      age_factor: round4(s.ageFactor),
      chain_factor: round4(s.chainFactor),
      young_factor: round4(s.youngFactor),
      eth_factor: round4(s.ethFactor),
      age_days: s.age,
    },
    farm_steps: farmSteps(s.p, s.age).map(stepText),
  }));
}

/** A step as one string: its action, then its cost and time, within the gate's 20..600 characters. */
export function stepText(step: FarmStep): string {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's own page.`;
  return s;
}

/** The first chain a protocol names, or a neutral phrase. */
function chainOf(p: SnapshotProtocol): string {
  return p.chains.length > 0 ? p.chains[0]! : 'its main chain';
}

/** A second chain, when the protocol runs on more than one, for a cross-chain step. */
function secondChainOf(p: SnapshotProtocol): string | null {
  return p.chains.length > 1 ? p.chains[1]! : null;
}

/**
 * What one ordinary transaction costs on a chain, in dollars, as a plain range a farmer can budget
 * with. L2s and fast chains are cents; Ethereum mainnet is dollars; Solana is a fraction of a cent.
 */
export function gasFor(chain: string): { perTx: string; perTxUsd: number } {
  const c = chain.toLowerCase();
  if (c === 'ethereum') return { perTx: '$4-12', perTxUsd: 8 };
  if (c === 'solana' || c === 'hyperliquid l1' || c === 'sui' || c === 'aptos' || c === 'near') return { perTx: 'under $0.05', perTxUsd: 0.05 };
  if (c === 'bitcoin') return { perTx: '$1-3', perTxUsd: 2 };
  if (c === 'tron') return { perTx: 'about $0.30', perTxUsd: 0.3 };
  if (c === 'binance' || c === 'bsc' || c === 'polygon' || c === 'avalanche' || c === 'fantom' || c === 'cronos' || c === 'kava' || c === 'celo' || c === 'gnosis' || c === 'moonbeam' || c === 'harmony' || c === 'klaytn') {
    return { perTx: '$0.10-0.50', perTxUsd: 0.3 };
  }
  // Arbitrum, Optimism, Base, Linea, Scroll, zkSync, Blast, Mode, Mantle, Starknet and other L2s.
  return { perTx: '$0.05-0.50', perTxUsd: 0.25 };
}

/** How much capital one farm position needs, from the protocol's own TVL. */
function capitalFor(p: SnapshotProtocol): number {
  if (p.tvl_usd >= 5_000_000_000) return 500;
  if (p.tvl_usd >= 1_000_000_000) return 250;
  if (p.tvl_usd >= 100_000_000) return 150;
  if (p.tvl_usd >= 25_000_000) return 100;
  return 50;
}

/** How long to hold, from the protocol's age: younger protocols get a longer qualifying window. */
function holdDaysFor(age: number | null): number {
  if (age === null) return 45;
  if (age < 180) return 90;
  if (age < 365) return 60;
  if (age < 730) return 45;
  return 30;
}

/** The category's main action, in the words a farmer can follow. */
function actionFor(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('risk curator') || c.includes('curator') || c.includes('allocator')) return `Put $${capital} into one of ${name}'s vaults on ${chain} and leave the vault shares in the farming wallet.`;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return `Lend $${capital} of USDC on ${name} (${chain}), then take out a small loan against it and leave both sides open.`;
  if (c.includes('dex') || c.includes('liquidity manager')) return `Add $${capital} of liquidity to ${name}'s deepest pool on ${chain} and leave the LP tokens untouched.`;
  if (c.includes('yield aggregator') || c.includes('yield') || c.includes('leveraged farm') || c.includes('farm')) return `Stake $${capital} in ${name}'s largest vault on ${chain} and let the yield compound.`;
  if (c.includes('bridge') || c.includes('cross chain')) return `Move $${capital} of USDC across ${name} onto ${chain}, then spend the bridged funds once inside its own app.`;
  if (c.includes('staking') || c.includes('restak')) return `Stake $${capital} through ${name} on ${chain} and hold on to the receipt token.`;
  if (c.includes('perpetual') || c.includes('derivative') || c.includes('options')) return `Fund ${name} with $${capital} of USDC margin and open one small hedged trade, under 2x leverage.`;
  if (c.includes('basis')) return `Buy $${capital} of ${name}'s yield-bearing token on ${chain} and keep it in the farming wallet.`;
  if (c.includes('prediction')) return `Load the wallet with $${capital} and take one position on a ${name} market, then let it resolve.`;
  if (c.includes('stable') || c.includes('algo-stables') || c.includes('dual-token')) return `Mint or hold $${capital} of the stable asset issued through ${name} on ${chain}.`;
  if (c.includes('rwa')) return `Buy $${capital} of ${name}'s yield-bearing real-world asset on ${chain} and hold it past one payout.`;
  if (c.includes('insurance')) return `Take out $${capital} of cover on ${name} (${chain}) and keep the policy live.`;
  if (c.includes('synthetics') || c.includes('indexes') || c.includes('dor')) return `Mint $${capital} of ${name}'s index or synthetic token on ${chain} and hold it.`;
  if (c.includes('launchpad')) return `Stake or hold $${capital} of the qualifying asset on ${name} so the wallet is eligible for its next launch.`;
  if (c.includes('payments') || c.includes('card')) return `Top up $${capital} and pay for one real thing through ${name} on ${chain}.`;
  if (c.includes('privacy')) return `Move $${capital} into ${name}'s shielded pool on ${chain} and store the notes somewhere safe.`;
  if (c.includes('nft')) return `Trade about $${capital} of volume through ${name} on ${chain}, buying or listing one item.`;
  if (c.includes('ai') || c.includes('decentralized ai')) return `Spend $${capital} to run one job or inference through ${name} on ${chain}.`;
  if (c.includes('governance')) return `Deposit $${capital} into ${name}'s vault on ${chain} and cast one vote in its governance.`;
  if (c.includes('token locker')) return `Lock $${capital} of tokens with ${name} on ${chain} on the shortest lock it offers.`;
  if (c.includes('otc')) return `Settle one over-the-counter trade of about $${capital} through ${name} on ${chain}.`;
  if (c.includes('chain')) return `Bridge $${capital} onto the chain ${name} secures and try one of its native apps.`;
  return `Deposit $${capital} of USDC into ${name} on ${chain} and keep the position open.`;
}

/** A second qualifying action, different from the first, so the farm is not a single deposit. */
function secondActionFor(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return `Pay back half the loan, then borrow again once, so the account shows activity on both sides.`;
  if (c.includes('dex') || c.includes('liquidity manager')) return `Swap $${Math.max(10, Math.round(capital / 5))} through ${name} on ${chain} once a week, in the pool you already provide to.`;
  if (c.includes('bridge') || c.includes('cross chain')) return `Send a small amount back through ${name} the other way, so the wallet shows a round trip.`;
  if (c.includes('staking') || c.includes('restak')) return `Compound the staking rewards once, keeping the receipt in the same wallet.`;
  if (c.includes('perpetual') || c.includes('derivative') || c.includes('options')) return `Close the first trade and open a second one the next week, still under 2x leverage.`;
  if (c.includes('prediction')) return `Take a second, smaller position on a different ${name} market.`;
  if (c.includes('risk curator') || c.includes('curator') || c.includes('allocator') || c.includes('yield') || c.includes('vault')) return `Put a second, smaller amount into a different ${name} vault on ${chain}.`;
  if (c.includes('governance')) return `Vote again in a later ${name} proposal.`;
  return `Do one more qualifying action inside ${name} on ${chain}: a swap, a deposit or a vote.`;
}

/** The risk a farmer of this category should watch, named plainly. */
function riskFor(p: SnapshotProtocol): string {
  const c = (p.category ?? '').toLowerCase();
  if (c.includes('dex') || c.includes('liquidity manager') || c.includes('leveraged farm')) return `Impermanent loss is the risk here: if the pool's two assets drift far apart, the LP position ends up worth less than holding them.`;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return `Mind the health factor: if the collateral drops, the loan can be liquidated, so borrow far less than the limit allows.`;
  if (c.includes('perpetual') || c.includes('derivative') || c.includes('options')) return `Leverage cuts both ways: a fast move can close the position at a loss, so keep the size small and the leverage low.`;
  if (c.includes('stable') || c.includes('algo-stables') || c.includes('basis') || c.includes('dual-token')) return `Check the peg first: if the stable asset trades under $1, the position is already losing value.`;
  if (c.includes('bridge') || c.includes('cross chain')) return `Bridges are the most hacked part of crypto: never bridge more than you can afford to lose, and double-check the destination address.`;
  if (c.includes('staking') || c.includes('restak')) return `Staked funds can be locked or slashed: read the unstaking delay before you stake, and never stake money you need soon.`;
  if (c.includes('rwa')) return `Real-world assets depend on an off-chain issuer and custodian, not just on code: the yield is only as good as the counterparty.`;
  if (c.includes('risk curator') || c.includes('curator') || c.includes('allocator') || c.includes('yield aggregator')) return `A vault is only as good as its curator's picks: look at what the vault actually holds before you deposit.`;
  if (c.includes('basis')) return `Basis yields can vanish when funding rates flip: do not count on today's rate lasting.`;
  return `Smart contracts can fail: this is a new protocol, so never farm with money you cannot afford to lose.`;
}

/**
 * A protocol's farm plan: seven or eight steps, each an action with a cost and a time. The plan is
 * derived from the protocol's own record (category, chains, TVL, age), never from a hand-written
 * list of names: the gas comes from the chain, the capital from the TVL, the hold from the age, and
 * the actions and the risk from the category.
 */
export function farmSteps(p: SnapshotProtocol, age: number | null): FarmStep[] {
  const chain = chainOf(p);
  const second = secondChainOf(p);
  const gas = gasFor(chain);
  const capital = capitalFor(p);
  const hold = holdDaysFor(age);
  const weeklyGas = gas.perTxUsd < 1 ? 'a few cents of gas a week' : `about $${Math.max(1, Math.round(gas.perTxUsd))} of gas a week`;
  const steps: FarmStep[] = [
    {
      text: `Use a fresh wallet that holds only the funds you plan to farm, and keep its seed phrase offline on paper.`,
      cost: `${gas.perTx} of gas for the first transaction on ${chain}`,
      time: '5 minutes',
    },
    {
      text: actionFor(p, capital, chain),
      cost: `$${capital} of capital and about ${gas.perTx} of gas`,
      time: '15 minutes to set up',
    },
    {
      text: secondActionFor(p, capital, chain),
      cost: `about ${gas.perTx} of gas`,
      time: '10 minutes',
    },
    {
      text: `Do one qualifying action each week inside ${p.name} — a deposit, a swap, a borrow or a vote — so the wallet stays active.`,
      cost: weeklyGas,
      time: '10 minutes a week',
    },
    {
      text: `Hold the position for at least ${hold} days so the activity is counted in more than one snapshot.`,
      cost: `the $${capital} stays in the position`,
      time: `${hold} days`,
    },
  ];
  if (second !== null) {
    steps.push({
      text: `Do the main action once more on ${second}, where ${p.name} also runs, so the farm covers a second chain.`,
      cost: `about $${Math.max(25, Math.round(capital / 2))} of capital and one transaction's gas`,
      time: '15 minutes',
    });
  }
  steps.push(
    {
      text: `Open ${p.name}'s own site and check whether it runs a points or rewards program, and read what it counts before you change anything.`,
      cost: 'no fee to check, and never pay anyone to claim',
      time: '10 minutes',
    },
    {
      text: riskFor(p),
      cost: 'nothing to check, and it protects the whole position',
      time: '5 minutes',
    },
    {
      text: `Write the wallet, the dates and every transaction in a farm log, so you can repeat the position or unwind it cleanly.`,
      cost: 'nothing but the log',
      time: '5 minutes',
    },
  );
  return steps;
}

/** The live-token protocols, by market cap, for the dashboard's Live token view: every one of them. */
export function liveRows(snapshot: Snapshot): LiveRow[] {
  const rows = snapshot.protocols
    .filter((p) => !isPreToken(p) && p.category !== 'CEX')
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd);
  return rows.map((p) => ({
    slug: p.slug,
    name: p.name,
    category: p.category,
    chains: p.chains,
    tvl_usd: p.tvl_usd,
    mcap_usd: p.mcap_usd,
    change_7d: p.change_7d,
    mcap_tvl: mcapTvl(p) === null ? null : round4(mcapTvl(p)!),
  }));
}

/** A board row's compact form for data.js, with the farm plan carried in full. */
export function radarRow(row: BoardRow, watchlist: boolean): RadarRow {
  return {
    rank: row.rank,
    slug: row.slug,
    name: row.name,
    category: row.category,
    chains: row.chains,
    tvl_usd: row.tvl_usd,
    change_7d: row.change_7d,
    mcap_usd: row.mcap_usd,
    listed_at: row.listed_at,
    age_days: row.age_days,
    implied_value_usd: row.implied_value_usd,
    interval_low_usd: row.interval_low_usd,
    interval_high_usd: row.interval_high_usd,
    launch_odds: row.launch_odds,
    launch_odds_peers: row.launch_odds_peers,
    expected_value_usd: row.expected_value_usd,
    farm_verdict: row.farm_verdict,
    multiple: row.model.multiple,
    category_effect: row.model.category_effect,
    tvl_factor: row.model.tvl_factor,
    age_factor: row.model.age_factor,
    chain_factor: row.model.chain_factor,
    young_factor: row.model.young_factor,
    eth_factor: row.model.eth_factor,
    farm_steps: row.farm_steps,
    watchlist,
  };
}

/** How the snapshot's protocols are accounted for, with the exclusion reasons counted. */
export function coverageOf(snapshot: Snapshot, board: BoardRow[]): Coverage {
  const boardSlugs = new Set(board.map((r) => r.slug));
  const live = snapshot.protocols.filter((p) => !isPreToken(p)).length;
  let cex = 0;
  let versioned = 0;
  let wrapped = 0;
  for (const p of snapshot.protocols) {
    if (boardSlugs.has(p.slug) || !isPreToken(p)) continue;
    if (p.category === 'CEX') cex++;
    else if (VERSIONED.test(p.name)) versioned++;
    else wrapped++;
  }
  const withGrowth = snapshot.protocols.filter((p) => p.change_7d !== null).length;
  const withListed = snapshot.protocols.filter((p) => p.listed_at !== null).length;
  const n = Math.max(snapshot.protocols.length, 1);
  return {
    total: snapshot.protocols.length,
    board: board.length,
    live,
    excluded_cex: cex,
    excluded_versioned: versioned,
    excluded_wrapped: wrapped,
    change_7d_pct: Math.round((withGrowth / n) * 1000) / 10,
    listed_at_pct: Math.round((withListed / n) * 1000) / 10,
  };
}

/** Everything the dashboard renders, from the snapshot. */
export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  // Fit the regression and run the whole held-out validation suite first: the board is scored
  // with the fitted model, and the dashboard states the fit and every validation number.
  // The fit is deterministic on the snapshot.
  const train = fittableLive(snapshot.protocols);
  const { fitted, validation } = validateAll(train, snapshot.as_of, { all_protocols: snapshot.protocols });
  const odds = fitOddsModel(snapshot.protocols, snapshot.as_of);
  const board = buildBoard(snapshot, fitted, validation, odds);
  const liveRowsAll = liveRows(snapshot);
  const watchSet = new Set(snapshot.watchlist);
  const early = board.filter((r) => !watchSet.has(r.slug)).length;
  const totalImplied = board.reduce((n, r) => n + r.implied_value_usd, 0);
  const totalExpected = board.reduce((n, r) => n + r.expected_value_usd, 0);
  // The category effects, full precision: the dashboard recomputes every row from them,
  // so they must match the model's own numbers bit-for-bit. multiple_at_ref is display-only.
  const effects: CategoryEffect[] = [...fitted.effects.entries()]
    .map(([category, effect]) => ({
      category,
      effect,
      sample: train.filter((p) => p.category === category).length,
      multiple_at_ref: round4(Math.exp(fitted.beta[0]! + effect)),
    }))
    .sort((a, b) => (a.category < b.category ? -1 : 1));
  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    regression: { beta: fitted.beta, effects, odds_beta: odds.beta },
    fitted: { fit_n: fitted.fit_n, fit_median_ratio: fitted.fit_median_ratio },
    validation: {
      loo_median_ratio: validation.loo.median_ratio,
      loo_n: validation.loo.n,
      walkforward_median_ratio: validation.walkforward.median_ratio,
      walkforward_n: validation.walkforward.n,
      ten_fold_median_ratio: validation.ten_fold.median_ratio,
      ten_fold_n: validation.ten_fold.n,
      time_split_median_ratio: validation.time_split.median_ratio,
      time_split_n: validation.time_split.n,
      time_split_cutoff: validation.time_split.cutoff_date,
      conformal_coverage: validation.conformal.coverage,
      conformal_half_width_ratio: validation.conformal.global_half_width_ratio,
      conformal_by_category: [...validation.conformal.by_category.entries()]
        .map(([category, half_width_log]) => ({ category, half_width_log }))
        .sort((a, b) => (a.category < b.category ? -1 : 1)),
      rank_correlation: validation.rank_correlation,
      odds_auc: validation.odds !== null ? validation.odds.auc : 0,
      odds_brier: validation.odds !== null ? validation.odds.brier : 0,
      odds_baseline_auc: validation.odds !== null ? validation.odds.baseline_auc : 0,
      odds_baseline_brier: validation.odds !== null ? validation.odds.baseline_brier : 0,
      odds_n: validation.odds !== null ? validation.odds.n : 0,
      term_tests: validation.term_tests,
    },
    coverage: coverageOf(snapshot, board),
    watchlist_size: snapshot.watchlist.length,
    board_size: board.length,
    early_size: early,
    live_size: liveRowsAll.length,
    global_multiple: round4(Math.exp(fitted.beta[0]!)),
    global_sample: fitted.fit_n,
    total_implied_usd: totalImplied,
    total_expected_usd: totalExpected,
    rows: board.map((r) => radarRow(r, watchSet.has(r.slug))),
    live: liveRowsAll,
  };
  return { board, radar };
}

/** The snapshot out of a file's text, refused unless it is the shape the model scores. */
export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug, a name or a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return {
    as_of: o.as_of,
    source: o.source,
    floor_usd: o.floor_usd,
    protocols,
    watchlist: o.watchlist as string[],
  };
}

/** Why a board is not one the gate will take, or null: coverage, ranks, order, one shared implied value, and farm steps. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  if (board.length < 100 || board.length > 4000) return `the board holds ${board.length} rows, outside 100..4000`;
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slug${missing.length === 1 ? '' : 's'}: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return `all ${board.length} rows share the same implied value $${board[0]!.implied_value_usd}: a board that ranks nothing by value is not a ranking`;
  }
  for (const r of board) {
    const steps = r.farm_steps;
    if (steps.length < 3 || steps.length > 12) return `${r.slug} has ${steps.length} farm steps`;
    for (const s of steps) {
      const t = s.trim();
      if (t.length < 20 || t.length > 600) return `${r.slug} has a farm step of ${t.length} characters`;
    }
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0 || r.implied_value_usd > 100_000_000_000_000) {
      return `${r.slug} has implied value ${r.implied_value_usd}`;
    }
  }
  return null;
}

/** A compact data.js: the dashboard's whole dataset as one script, no fetch and no network. */
export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
