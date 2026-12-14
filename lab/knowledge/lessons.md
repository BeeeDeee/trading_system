# Lessons from the lab's hypotheses

Written by the Librarian, rendered by the framework. Qualitative on purpose: no metrics.

## H-0001 – Turn-of-month equity timing - SPY during the month-end/month-start flow window, IEF otherwise

- family: `turn-of-month-flows` · mechanism: calendar · instruments: SPY around the month turn, IEF the rest of the month, one side at a time, daily ETFs 2002 to 2020
- outcome: rejected at G1: Sharpe far below the stock-bond benchmark on the point estimate; bootstrap bound looks inconsistent (flagged)
- lesson: The design handicapped itself: equities are held only in a short window, so average equity weight is far below the benchmark's and the rest of the month is spent in intermediate Treasuries, which earned little in this period. For the rule to win, the window would have to carry nearly all of the equity premium; it did not. This does not show the window effect is absent: the mechanism checks (window vs outside, random windows) never ran. The calendar was known in advance, so no look-ahead; the Builder's calendar approximations are minor.
- avoid: Do not re-propose full switching between SPY and IEF on a calendar window benchmarked against a constant stock-bond mix, nor re-tune the window or swap in IVV/TLT: same design, same handicap. Lower drawdown is no reason to retry.
- open questions: To test the calendar premium itself, keep average equity exposure equal to the benchmark (constant mix plus a tilt inside the window) or compare window vs outside equity returns against random-window placebos. Other calendar effects (option expiry, index rebalancing, pre-holiday) are untested.
- related: H-0002, H-0003

## H-0002 – Front-running month-end 60/40 rebalancing - SPY vs IEF spread in the last days of the month, direction set by month-to-date drift

- family: `rebalancing-flow-pressure` · mechanism: flow_structural · instruments: half-weight SPY vs IEF spread through the last days of each month, flat otherwise, daily ETFs 2002 to 2020
- outcome: rejected at G1: barely above T-bills, below the card's absolute Sharpe bar; bootstrap bound below zero
- lesson: Not a coverage problem: it traded every month and was invested about a quarter of the time, yet the month-to-date-drift sign rule carried almost no edge in liquid ETFs. The source paper measures a next-day price impact on futures; holding a whole window dilutes a one-day effect, and a half-weight ETF spread earns little per unit of gross. Implementation deviated: the engine cannot exit at the close, so the position was exited at the next month's first open, carrying it into the first-day inflow period the card wanted to avoid. That cannot by itself explain a missing edge, but the card was not tested exactly as written.
- avoid: Do not re-run the same SPY/IEF month-end window with another direction rule or window length: it is already covered by H-0001 and this card. Do not rely on close-of-day execution without checking the engine supports it.
- open questions: Does the pressure exist at all? A diagnostic on next-day returns after rebalancing-sign days, on futures-like or higher-impact instruments, would separate a one-day effect from a weekly hold. The paper is from 2025, so the holdout is the only out-of-publication check.
- related: H-0001

## H-0003 – Volatility-timed equity exposure - SPY when short-term SPY volatility is below its long-run level, IEF otherwise, weekly

- family: `volatility-managed-exposure` · mechanism: volatility · instruments: SPY when short-run volatility is at or below its long-run level, IEF otherwise, weekly, daily ETFs 2003 to 2020
- outcome: rejected at G1: Sharpe below the stock-bond benchmark, bound well below zero, deeper drawdown, entries just under the minimum
- lesson: The rule is always fully invested in one asset, so in the calm state it carries more equity risk than a constant mix and gets caught by fast crashes and V-shaped rebounds; return was about level with the benchmark but the risk-adjusted return was not beaten. The vol state flips rarely, so weekly decisions on one asset pair cannot reach the entry minimum: a structural limit of slow binary switches. The volatility-timing premium itself was not isolated, because the mechanism checks never ran. An earlier G0 crash was a Builder bug, since fixed.
- avoid: Another whole-portfolio binary switch between SPY and IEF on a single state variable (trend, volatility, calendar): H-0001 and H-0003 both lost to the constant mix this way, and studies 2 and 9 point the same direction. Do not tune windows or the threshold to reach the entry count.
- open questions: Continuous scaling of risk exposure (the Moreira-Muir form) that keeps average exposure near the benchmark, applied across several risk assets so decisions and entries are plentiful, and judged against a static mix with the same average exposure.
- related: H-0001

## H-0004 – Crypto new-listing supply overhang - short recently listed Binance pairs, long seasoned pairs, dollar-neutral, weekly

- family: `new-listing-overhang` · mechanism: flow_structural · instruments: Binance USDT spot: short recent listings, long pairs listed over a year, dollar-neutral, weekly, 2017 to 2022
- outcome: rejected at G1: positive point estimate over T-bills but below the absolute Sharpe bar; bootstrap bound below zero
- lesson: A test that could not tell, more than a refutation. The dev window is only a few years of weekly data, so the Sharpe interval is wide. The card's own seasoned-leg rule forces cash for roughly the first year, and the strategy was invested only part of the time, which dilutes the measured Sharpe. The short leg was a spot-short simplification with no borrow or funding cost, so even a pass would have been flattered. The spread may also mix listing age with size, liquidity and beta rather than isolate overhang.
- avoid: Do not re-submit with a different age window or skip period: neighbors on the same few years add no information. Do not read the result as support for shorting alts; study 10 showed crypto short legs flipping sign between dev and holdout.
- open questions: An implementable version (perpetuals with funding costs) that controls for size and liquidity, on a longer history. It needs perp loaders that do not exist yet; without them later gates cannot say more.
- related: H-0005

## H-0005 – Stablecoin net issuance as crypto inflow gauge - hold liquid Binance coins only while aggregate USD stablecoin supply is growing, weekly

- family: `stablecoin-flow-pressure` · mechanism: flow_structural · instruments: inverse-volatility basket of ten liquid Binance coins, held only while stablecoin supply grew, weekly, 2018 to 2022
- outcome: rejected at G1: beat BTC on the point estimate, bootstrap bound below zero; first run voided (evaluator bug)
- lesson: Not a clean refutation: the point estimate was good but not reliable. Bitcoin finished the dev window near where it began, so almost any rule that sat out drawdown phases would beat it on excess return; only the noise-aware bound is informative. The strategy was invested most of the time because supply grew through most of the sample, leaving few independent risk-off episodes, and drawdown stayed close to the benchmark's. The comparison also confounds the signal with holding an altcoin basket instead of BTC; no always-on basket control was run, so the signal's contribution is unknown. The first G1 run (no exposure) was an evaluator bug and is not evidence.
- avoid: Do not pair a new flow signal with a different asset basket than the benchmark without an unconditional basket as control. Do not retune the lookback to move the bound.
- open questions: Stablecoin issuance as a conditioner on BTC and ETH only, with an always-on control and a price-trend regime control (study 9 found trend filters add little). Needs a longer sample with more than one supply contraction.
- related: H-0004

## H-0006 – Crypto liquidation-flush rebound - buy liquid coins after an extreme daily drop, only while BTC is in a weekly uptrend, hold 3 days

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: Binance USDT spot liquid coins, long only after extreme one-day drops, only in a BTC weekly uptrend, 2019-2022
- outcome: rejected at G1: beat the benchmark on the point estimate, but the bootstrap bound of the Sharpe difference was below zero; exposure below floor
- lesson: More a test that could not tell than a refutation. The book was in cash most of the time, so a few clustered episodes drove the result and the dev window (about three years, apparently cut to the start of the perp diagnostic data) left the Sharpe interval wide. Drawdown still exceeded the benchmark's despite low exposure: losses probably came from episodes where many coins triggered together while the lagging weekly BTC filter was still ON, the falling-knife risk the card named. The pre-registered diagnostics (regime, funding flush, cascade shape) were never reached, so the leverage-flush mechanism is untested.
- avoid: Do not retune the drop threshold, hold length or regime length, or widen the universe, to lift exposure or the bound: the grid reuses the same few episodes. Do not file another long-only crypto dip-buy gated by a BTC trend filter (studies 9 and 13 point the same way).
- open questions: Test the mechanism as an event study before any strategy: after extreme drops, do forward returns differ by falling funding versus not, or by jump-like versus diffuse drops, over the full spot history from 2017 and perps from 2019? A rule that does not depend on a diagnostic dataset would also get a longer dev window.
- related: H-0007, H-0005

## H-0007 – Intraday-component reversal confirmed by intraday-component momentum - weekly long/short in LIQ-500, buy last week's intraday losers among 12-month intraday winners, short the mirror

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: US liquid stocks, weekly dollar-neutral long/short on intraday-return reversal confirmed by intraday momentum, 1998-2020
- outcome: passed G1 narrowly; rejected at G2: primary was the grid peak, early-era concentration, no edge among S&P members
- lesson: A thin edge that is early-era and small-name. Return decayed across the three sub-periods, the earliest dominating, the same pattern as study 5. It vanished among S&P members, and it was fragile to costs: doubled costs left almost nothing, tripled costs made it negative. The random-entry check passed with random books deeply negative, so it is probably only measuring costs (flagged to the owner). The decomposition, confirmation and overnight-placebo checks never ran, so whether the intraday split adds anything over close-to-close reversal is unknown.
- avoid: Another weekly cross-sectional US stock reversal with a new conditioning variable (trend, VIX, intraday split, momentum confirmation): this is the third try after studies 5 and 7, and each time the profit sits in the early years and the less liquid names. Do not add grid points or lookbacks.
- open questions: Run the pre-registered mechanism checks as cheap diagnostics restricted to after 2005 and to large caps. Only a low-turnover or maker-style implementation could survive costs; a taker book at weekly turnover cannot (compare mrel-1h).
- related: H-0006, H-0008

## H-0008 – Earnings-announcement premium via volume seasonality - weekly LIQ-500 long/short, long stocks whose volume 52 and 13 weeks ago predicts an announcement next week

- family: `earnings-announcement-premium` · mechanism: calendar · instruments: US liquid stocks, weekly dollar-neutral: long predicted announcers (volume seasonality), short the rest, 1998-2020
- outcome: rejected at G1: lost money versus T-bills, bootstrap bound below zero; coverage was fine, so not a power problem
- lesson: A real negative on a long sample, not a power problem. Three explanations remain and none was separated, because the predictor check (are predicted weeks really high-volume announcement weeks?) and the six-week-shifted placebo never ran: (1) volume seasonality does not identify announcers (it also catches index rebalances, option expiries and other recurring spikes); (2) the premium is absent in large liquid names, or lives in a few days around the event and is diluted by a full-week hold; (3) a few equal-weight long names with jump risk against a broad equal-weight short is not matched on size or beta, so it measures more than the premium.
- avoid: Do not retune the volume threshold, the lags or the tolerance: a negative result over this many years has no peak to refine. Do not use a volume peak as a proxy for announcement dates again without validating it.
- open questions: The missing input is real earnings dates (filing dates in sf1 lag the press release, so they would not do); an Archivist task. With dates, run an event study of returns on announcement days against size- and beta-matched controls before any strategy. Check first whether the volume rule hits announcement weeks at all.
- related: H-0007, H-0001

## H-0009 – Disposition-gated news drift - after a stock-specific volume shock, follow the move only when it has the same sign as holders' 12-month capital gain, LIQ-500 long/short, hold 5 days

- family: `disposition-news-drift` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), daily long/short following volume-shock moves that agree with holders' capital gain or loss, short hold, 1998 to 2020
- outcome: rejected at G1: lost money outright, far below T-bills, deep drawdown, bootstrap bound well below zero; ample coverage, so not a power problem; mechanism checks never ran
- lesson: A clear negative on a long, dense sample: the book was mostly invested and traded constantly, yet lost steadily. Not separated: (1) wrong sign, since volume-driven moves in liquid stocks may partly reverse (K-0012, H-0007); (2) spread costs of a high-turnover taker book, plus short-side squeeze risk with no borrow cost modelled. Whether any drift exists before costs is unknown. No sign of a framework bug.
- avoid: Do not retune the volume threshold, reference window or hold, or swap the overhang for another gate: a long dense negative has no peak to refine. No other daily US large-cap event-follow book at this turnover.
- open questions: An event study first: forward returns after volume-shock days by news direction and overhang sign, against delayed-entry and misaligned placebos, gross of costs, by era and in large caps. Real announcement dates (K-0004) would isolate true news days.
- related: H-0007, H-0008, H-0006

## H-0010 – Ex-dividend price pressure - LIQ-500 neutral, long payers before predicted ex-day, short just after, 5 days

- family: `dividend-month-premium` · mechanism: flow_structural · instruments: US liquid stocks (LIQ-500), market-neutral: long regular quarterly payers in the sessions before a predicted ex-dividend day, short just after the ex-day, five-session windows, 1998 to 2020
- outcome: rejected at G1 on the mechanism test: abnormal return was inside the placebo cloud and a tiny fraction of the round-trip cost; no strategy run
- lesson: No ex-dividend price pressure visible in large liquid names. The event sample was large, so this is not a power problem. The pooled abnormal return faded across the three sub-periods (positive early, negative in the latest) and was far below the cost of trading every name twice per dividend cycle. Pre-ex and post-ex events were pooled in one test and the by-side run-up the card promised was not reported, so which leg is dead is unknown. The synthetic market has no dividends, so G0 look-ahead was vacuous and the regular-payer share was never reported.
- avoid: Do not re-run the ex-day clock with another window length, the pre-ex leg alone, or another payer-regularity rule: the gap to costs is too wide for tuning to close. Do not file the same ex-day events under a new name (dividend capture, high-yield pressure).
- open questions: The original dividend-month premium is monthly (predicted-dividend months against other months, month-long hold) and was not tested; it has a different cost profile but is likely weak in large caps. File it under the same family so the trials stay counted. A by-side diagnostic would tell whether the run-up exists at all.
- related: H-0011, H-0015

## H-0011 – 52-week-high anchoring - LIQ-500 market-neutral, long stocks that just broke through a stale 52-week high (not on a top-decile move day), short the rest, hold 5 days

- family: `52-week-high-anchoring` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), market-neutral: long stocks closing above a stale 52-week high on a non-extreme day, short the rest, five-day hold, 1998 to 2020
- outcome: rejected at G1 on the mechanism test: placebo sets of the same stocks earned more than the breakout events, and cost was not covered; no strategy run
- lesson: The positive point estimate is not evidence of a breakout effect. The placebo average (same stocks, shifted dates) was higher than the event average, so stocks that make 52-week highs simply tend to do well in any week, probably winner drift rather than anything special about the crossing day. The sub-periods disagreed in sign (early era negative, middle strongly positive), and events cluster on few bull-market dates, so the effective sample is smaller than the event count. Longer horizons look larger, but the placebo drifts too and they are slower than the brief allows.
- avoid: Do not retune gap_days, hold_days or the top-decile exclusion. Do not refile stale-high breakouts as momentum or near-high variants on the same universe: the card itself accepted that this is the breakout family of study 1.
- open questions: A fair test of the anchoring story must net out stock-identity drift, for instance comparing breakout stocks with stocks matched on prior-year return and distance to the high, and probably needs a monthly horizon where the literature places the effect.
- related: H-0009, H-0007

## H-0012 – Non-routine insider purchase drift - LIQ-500 market-neutral, long stocks with a first open-market insider purchase filing after a half-year without any, hold 5 days

- family: `insider-purchase-information` · mechanism: other · instruments: US liquid stocks (LIQ-500), market-neutral: long stocks with a first insider open-market purchase filing after a half-year quiet window, five-day hold, 2009 to 2020
- outcome: rejected at G1 on the mechanism test: abnormal return after the filing was slightly negative and below the placebo middle; no strategy run
- lesson: No post-filing drift in large liquid names. Entry is two sessions after the filing, the Form 4 is public at once and large caps are heavily followed, so any reaction is likely already in the price. Events are sparse and cluster in sell-offs, so the placebo distribution is wide: only an effect larger than costs could have shown, and none did. The middle sub-period was clearly negative, consistent with buying into declines that continued (the reversal confound the card named but never checked). The data holds only counts of purchase transactions, so the non-routine proxy is crude. G0 look-ahead was vacuous: the synthetic market produced no events.
- avoid: Do not retune the quiet window (91 or 365 days) or the hold. Do not read this as proof that insider buying is uninformative; it shows only that the filing-day drift is not harvestable in LIQ-500.
- open questions: Insider information may live in less-covered names, at longer horizons, or in features the loader lacks (purchase size, officer role, several insiders buying together). None is loadable today; size and role would be an Archivist task.
- related: H-0009, H-0013

## H-0013 – Peer lead-lag catch-up - LIQ-500 market-neutral, long stocks whose return-correlated peers rose last week while they themselves did not move much, short the mirror, hold 5 days

- family: `peer-lead-lag-diffusion` · mechanism: cross_asset_information · instruments: US liquid stocks (LIQ-500), weekly dollar-neutral: long stocks whose most return-correlated peers rose while they did not move, short the mirror, five-day hold, 1998 to 2020
- outcome: rejected at G1 on the mechanism test: abnormal return slightly negative, below the placebo middle, positive in at most one sub-period; no strategy run
- lesson: A clear negative on the largest event sample of the batch, so not a power problem. Statistically chosen correlation peers carry no usable catch-up over a week in LIQ-500; this agrees with the earlier cross-market lead-lag scan and with the idea that diffusion in well-covered names is over within about a day. Only the very shortest horizon leaned positive, and by far less than costs; this is not an invitation to a one-day version. The book would rotate nearly all names weekly, so even a weak real effect could not be harvested. G0 look-ahead was vacuous (the synthetic market has too few names for the book to trade); the Builder repeated the checks by hand on a larger market.
- avoid: Do not vary peers_k, formation_days or corr_window, and do not swap correlation peers for another clustering: it is the same test. No weekly full-rotation statistical-peer book.
- open questions: Diffusion along explicit economic links (suppliers, customers, parents) or in less-covered names might differ, but neither link data nor small caps are loadable.
- related: H-0007, H-0009

## H-0014 – High-volume visibility premium - LIQ-500 market-neutral, weekly, long abnormal-volume stocks and short abnormally quiet stocks matched on past-week return, hold 5 days

- family: `high-volume-visibility-premium` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), weekly market-neutral: long abnormal-volume stocks, short abnormally quiet ones, matched within past-week-return quintiles, five-day hold, 1998 to 2020
- outcome: rejected at G1 on the mechanism test: high-volume against quiet stocks showed essentially zero abnormal return, mid-placebo; no strategy run
- lesson: Flat result on the largest event sample in the lab, so not a power problem. The visibility premium of the literature builds over several weeks and sits in less visible firms; LIQ-500 stocks are always on screens, so a volume burst adds little new attention. The descriptive longer horizons did not turn positive either, so waiting longer would not help. The latest sub-period was negative. Matching on past-week return removed reversal by construction, and what remained was nothing, which suggests that earlier volume-based books owed their moves to returns, not volume. The long leg alone was not reported separately.
- avoid: Do not retune reference_days, leg_quantile or the hold. Do not file another abnormal-volume cross-section on LIQ-500 under a new attention story (visibility, most-active lists, volume shock): with H-0009 this is the second dead volume-signal book.
- open questions: Any volume effect probably lives in smaller or less covered names, or needs volume tied to an identified event; neither is loadable at present.
- related: H-0009, H-0008

## H-0015 – Filing-anchored earnings-announcement premium - LIQ-500 dollar-neutral, long stocks whose predicted announcement (last year's SF1-validated reaction day) is 3 days ahead, hold 5 days

- family: `earnings-announcement-premium` · mechanism: calendar · instruments: US liquid stocks (LIQ-500), dollar-neutral: long before a predicted earnings reaction day, five-day hold, 1998 to 2020
- outcome: rejected at G1 on the mechanism test: positive abnormal return, but no larger than placebo sets of the same stocks; no strategy run
- lesson: Second trial of the family, and it did not settle the question left by H-0008. The placebo average was almost as high as the event average, so the positive number belongs to which stocks are picked (names with a clean earnings-day volume spike year after year), not to the dates. The card's own proxy check (do predicted days really show a volume spike) was not computed because the Builder had no output channel, so we still cannot say whether the date prediction worked or the premium is absent in large caps. Treat as: no evidence of an exploitable premium, proxy quality unknown.
- avoid: Do not file a third volume-based date proxy, and do not tune lead_days or min_spike before the hit rate of the proxy is measured. Do not read a positive gross abnormal return without comparing it with the placebo average.
- open questions: Real earnings dates (Archivist task, see K-0004), or a framework change so that proxy hit-rate diagnostics reach the gate output. With true dates, test announcement days against size- and beta-matched controls.
- related: H-0008, H-0014

## H-0016 – Turn-of-month beta spread - LIQ-500 dollar-neutral, long the top beta quintile and short the bottom quintile only over the 5-day month turn, flat otherwise

- family: `turn-of-month-flows` · mechanism: calendar · instruments: US liquid stocks (LIQ-500), dollar-neutral: long the top beta quintile, short the bottom quintile, only over a five-session window at the month turn, flat otherwise, 1998 to 2020
- outcome: mechanism test passed; rejected at G1 on the strategy: Sharpe far below the bar and the bootstrap bound against T-bills below zero
- lesson: The first card to pass the mechanism check and then be simulated, so it separates the two questions: the month-turn window does reward high beta over low beta in LIQ-500 more than at other dates, but the premium is too small to trade alone. The book is invested about a fifth of the time, a beta spread at gross one has a net beta well under one, and the rest of the year earns cash, so the window's own Sharpe is the ceiling, as the card warned. The effect was weakest in the latest third of the sample, which fits publication decay. A passing mechanism with a failing strategy is not a refutation of the calendar flow.
- avoid: Do not retune post_days, beta_lookback or the quintile cut to lift the Sharpe, and do not build another stand-alone window book against cash. Do not return to SPY/IEF switching (H-0001).
- open questions: Use the window as a tilt on an always-invested benchmark (overweight equity or beta inside the window, same average exposure otherwise), judged against the constant mix as K-0005 asks. Several calendar windows (pre-holiday, option expiry) in one low-turnover overlay would raise exposure; each is a separate card with its own trial count.
- related: H-0001, H-0002

## H-0017 – Index-inclusion price-pressure reversal - S&P 500 universe, short stocks in their first days as index members, long the other members, hold 5 days

- family: `index-inclusion-price-pressure` · mechanism: flow_structural · instruments: S&P 500 members: short stocks in their first sessions after joining the index, long the other members as hedge, five-day hold, 1998 to 2020
- outcome: rejected at G1 on the mechanism test by a hair: right sign in every sub-period and cost covered, but the placebo percentile was just under the bar
- lesson: The closest call of the batch and more a 'cannot tell' than a refutation. Only a few hundred events on fewer dates make the placebo distribution wide, so a gate that works for tens of thousands of events is close to a coin flip for a real effect of this size. In its favour: the right sign in every sub-period, a gross effect far above cost, and larger descriptive moves at longer horizons, which suggests the reversal runs slower than the five-day hold. Against: it faded from the early to the late sub-period, as expected once the effect is published, and a short book of a few single names is idiosyncratic. The gate stays the gate.
- avoid: Do not resubmit the same events with hold 3 or 10, a changed seasoning filter or any tweak aimed at the percentile: that is a retry on the same data and counts as new trials.
- open questions: A different card with many more events and a slower horizon where the reversal seems to live, or both additions and deletions in one test. Other index-driven events with more occurrences (annual reconstitutions) would raise power, but no such membership data is loadable today.
- related: H-0002, H-0016

## H-0018 – Index-change price-pressure reversal, both directions - S&P 500, short new members and long just-deleted stocks, hedged with other members, hold 5 days

- family: `index-inclusion-price-pressure` · mechanism: flow_structural · instruments: S&P 500 members: short new members and long just-deleted stocks, hedged with the other members, five-day hold (never run)
- outcome: parked before any gate: the deletion leg needs weights outside the S&P 500 universe, which the engine refuses (g0_outside_universe). Nothing was simulated.
- lesson: A feasibility failure, not evidence about index-change pressure. The card named the risk and asked for a loud G0 failure instead of a silent drop of the deletion leg, and the Builder did that. The deletion side, where the literature finds the fuller reversal, cannot be tested under the sp500 universe kind, because a deleted stock stops being a member the day it becomes an event. The question H-0017 left open (more power through both directions) is still open.
- avoid: Do not file a card whose key leg needs weights outside the declared universe (deleted index members, names dropped after the event): it stalls at G0 again. Do not drop the deletion leg quietly and resubmit addition-only events under a new id.
- open questions: Can deletions be read inside a liq_n universe that uses S&P membership as an input? That loses additions outside the liquid set and needs a Chair or owner decision first. Other index-driven events with more occurrences are untested.
- related: H-0017

## H-0019 – Trading-window net flow - LIQ-500 dollar-neutral, after a new quarterly filing long net repurchasers and short net stock-compensation issuers, hold 5 days

- family: `trading-window-flows` · mechanism: flow_structural · instruments: US liquid stocks (LIQ-500), dollar-neutral: after each new quarterly filing long net repurchasers and short heavy stock-compensation issuers, five-day hold, 1998 to 2020
- outcome: mechanism test passed clearly (the strongest in the lab so far); rejected at G1 on the strategy: net Sharpe about level with T-bills, far below the absolute bar, bootstrap bound below zero.
- lesson: Best mechanism result so far, still no strategy. The event average sat far above the placebo cloud and average, and gross covered the round-trip cost about twice. But the effect faded across all three sub-periods, the latest near the placebo level and below cost; longer horizons were as large, so it reads as a slow filing-linked drift (news or earnings season) more than a temporary flow concession; and clustered filings mean a book invested part of the time with small weights, plus daily re-equalising turnover the event cost ratio omits. Net return was about cash. No sign of a bug.
- avoid: Do not retune quantile or hold_days, and do not refile it as buyback yield or net issuance. Do not read the mechanism pass as a tradable edge (K-0027).
- open questions: Is the spread flow or news? A control matched on return around the filing would tell; true earnings dates (K-0004) would separate filing from announcement. If real, it needs a slow low-turnover tilt on an always-invested book against a same-exposure benchmark.
- related: H-0016, H-0012, H-0015, H-0010

## H-0020 – Option-expiration hedge-unwind cycle - LIQ-500 beta-neutral, long the most option-active (most liquid) names and short the least liquid through the monthly expiration week, reversed the week after

- family: `option-expiration-hedging-flows` · mechanism: flow_structural · instruments: US liquid stocks (LIQ-500), beta-neutral: long the most liquid names and short the least liquid through the monthly option-expiration week, reversed the week after, 1999 to 2020
- outcome: rejected at G1 on the mechanism test: pooled abnormal return positive but tiny, inside the placebo cloud (percentile below the bar), gross a small fraction of the round-trip cost; strategy not run.
- lesson: No visible dealer-hedging cycle between the most and least liquid names, and not a power problem: the event count was huge, the placebo cloud narrow and its upper bar far below trading cost, so any tradable effect would have shown. The earliest sub-period leaned positive, the middle was about zero, the latest barely positive, which fits fading after publication and weekly options. Dollar volume only proxies option open interest, so no hedge pressure and a poor proxy are not separated. The expiration-week-only check the card promised was not reported.
- avoid: Do not retune leg_n or lookback_days, drop the reversed week, or swap in another liquidity or size sort on the same dates. Many events do not mean power: they share a few dates and one cross-section.
- open questions: A fair test needs option open interest (not loadable). Other pre-announced calendar flows (index reconstitution, pre-holiday) are separate cards and better tested as a tilt on an always-invested book (K-0027).
- related: H-0016, H-0001, H-0017

## H-0021 – IPO lockup-expiry supply overhang - LIQ-500 beta-neutral, short stocks around the 180th calendar day after their first trading day, hedged with the other members, hold 5 days

- family: `new-listing-overhang` · mechanism: flow_structural · instruments: US liquid stocks (LIQ-500), beta-neutral: short each stock around the end of its standard six-month IPO lockup, hedged with the other members, five-day hold, 1998 to 2020 (no event ever fired)
- outcome: rejected at G1 on the event count: no lockup events at all in dev, so no mechanism result and no strategy run. Untestable, not refuted.
- lesson: The test could not tell. A point-in-time liquid universe apparently never holds a stock when its lockup ends: recent IPOs are not among the most liquid names after six months, or the liquidity pool needs more history. The Builder's literal rule (fire only if the stock is a member on the first eligible day, otherwise never) makes a miss permanent. The card named this risk and the gate reported the empty set as designed. Nothing is learned about lockup pressure. G0 look-ahead was vacuous.
- avoid: Do not resubmit lockup events in LIQ-500 or the S&P 500 with another lead, hold or lockup length: an empty event set stays empty. Do not infer that lockups carry no price effect.
- open questions: A cheap feasibility count of listing age at membership, before any card, would show whether the lab sees young stocks at all. Lockup events likely need a wider or listing-age-aware universe, which RAM limits (K-0003) may forbid: an owner or Chair decision. Borrow cost of recent IPOs is not modelled either.
- related: H-0004, H-0018, H-0022

## H-0022 – S&P 500 change price-pressure reversal, both directions, read inside LIQ-500 - long liquid stocks just deleted from the index, short just-added ones, dollar-neutral, hold 5 days

- family: `index-inclusion-price-pressure` · mechanism: flow_structural · instruments: US liquid stocks (LIQ-500) with S&P 500 membership as input: long just-deleted, short just-added, dollar-neutral, five-session hold, 1998 to 2020
- outcome: rejected at G1: right sign, gross several times cost, but placebo percentile just under the bar; strategy not run
- lesson: Second near miss in the family, now with both legs. Right sign, gross well above cost, placebo mean near zero, so not stock selection. But the placebo bar also lay above cost, so the gate could not separate a tradable effect from noise: a 'cannot tell' (K-0034), like H-0017. Against it: the latest third was about zero (K-0060), and the effect grew with horizon, so the reversal is slower than the hold. Events are sparse, and G0 counted more than G1 measured, unexplained. Deletions alone were not reported.
- avoid: Do not resubmit the same S&P changes with another hold, seasoning rule or weighting to push the percentile: a third trial on the same sparse events. Two near misses with a fading latest third are the same evidence twice.
- open questions: Only a design that changes power is worth a card: a slower horizon argued from the build-up seen here, or many more events. State the latest-third fade as a kill condition. Whether deletions alone carry the effect needs a by-side output.
- related: H-0017, H-0018, H-0021

## H-0023 – Earnings-announcement premium on real 8-K dates - LIQ-500 dollar-neutral, long a 5-session window around last year's Item 2.02 date + 52 weeks

- family: `earnings-announcement-premium` · mechanism: calendar · instruments: US liquid stocks (LIQ-500), dollar-neutral, long a five-session window around the predicted release date
- outcome: rejected at G1 on the mechanism test: right sign, many events, but inside the placebo cloud and gross below round-trip cost; strategy not run
- lesson: First test with real release dates, so it settles what H-0008 and H-0015 could not. Many events, right sign, no fade, yet indistinguishable from placebo windows of the same stocks, and the placebo upper bar sits about at the round-trip cost while the event gross is below it. Any effect in LIQ-500 is smaller than the cost of trading it this way; not a power problem. The one-session horizon was negative, so no pre-announcement run-up shape. The card's date hit-rate was never reported, and the dataset misses some firms.
- avoid: Do not retune window_days, the lead or the 45-day rule, nor refile the same dates as a run-up or attention premium: a fourth trial of the same test. Do not read the positive gross as support (K-0025).
- open questions: The premium may sit in less covered names or in the release session itself, which a five-session LIQ-500 window cannot see. Surprise or date-shift conditioning is a different claim and must name its mechanism (Chair decision on H-0024/H-0019).
- related: H-0008, H-0015, H-0024, H-0019

## H-0024 – Concurrent-filing earnings-surprise drift - LIQ-500 dollar-neutral, long/short top/bottom quintile earnings change at filings that coincide with a volume spike, hold 5 days

- family: `post-earnings-announcement-drift` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), dollar-neutral: long the best and short the worst earnings-change quintile at quarterly filings that coincide with a volume spike, five-day hold, 1998 to 2020
- outcome: rejected at G1 on the mechanism test: abnormal return positive, cost covered, many events, but the placebo percentile stayed under the bar. The strategy was not run.
- lesson: Nearer 'cannot tell' than refuted. Unlike H-0011 and H-0015 the placebo average was near zero, so this is not stock selection. But the placebo upper bar lay above the round-trip cost and the gross was only modestly above cost, so the effect could miss the bar. Dense events share a few earnings seasons, so the cloud stays wide (K-0031). Sub-periods were unstable, not fading: first and latest positive, middle negative. Longer horizons were not smaller, which fits drift. Whether the volume filter finds the release day is unknown (K-0028).
- avoid: Do not retune quantile or vol_mult, or move to the longer horizon the descriptive numbers seem to favour: same events, new trials aimed at the percentile. A part-time clustered book would earn little even if real (K-0030).
- open questions: True announcement dates (H-0023 waits on them) would replace the volume proxy. Is this the same filing-season news drift that H-0019 saw as a net-flow spread? A control conditioning on filing window and surprise together would separate them. Follow-ups should be slow tilts on an always-invested book.
- related: H-0019, H-0009, H-0015, H-0008, H-0023, H-0017

## H-0025 – Turn-of-month beta rotation, always invested - LIQ-500 long-only, high-beta quintile over the month turn (day -1 to +3), low-beta quintile the rest of the month

- family: `turn-of-month-flows` · mechanism: calendar · instruments: US liquid stocks (LIQ-500), long-only: high-beta quintile over the month turn, low-beta quintile otherwise
- outcome: mechanism test passed; rejected at G1 on the strategy: Sharpe margin over SPY a hair under the fixed bar, bootstrap bound above zero. G2 not reached.
- lesson: The always-invested tilt asked for by K-0027 did far better than the flat-otherwise book of H-0016, but do not read the miss as promising. The pooled spread decayed across eras and was negative in the latest third, so G2's sub-period and publication checks would likely have killed it. Drawdown was as deep as the benchmark's. The comparison is confounded: an equal-weight liquid-stock book against cap-weighted SPY, with no static low-beta control and no switch A/B split (no channel). Full rotation twice a month leaves costs close to the gross effect.
- avoid: Do not retune post_days, beta_lookback or leg_quantile, or change the benchmark, to close the margin: new trials on the same data. No fourth month-turn beta book without a new reason.
- open questions: Is it the month-turn flow or low beta plus an equal-weight tilt? Only a same-universe control separates them. A small month-turn tilt on an always-invested cap-weighted book would cost far less; other calendar windows are separate cards.
- related: H-0016, H-0001, H-0019

## H-0026 – Overdue earnings release - LIQ-500 market-neutral, short stocks whose Item 2.02 release is several sessions past last year's same-quarter date, hedged with the other members, hold 5 days

- family: `earnings-date-delay-signal` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), market-neutral: short stocks whose earnings release is late versus last year's date, hedged with other members
- outcome: rejected at G1: right sign on average, but under the placebo bar and gross below round-trip cost; strategy not run
- lesson: Not a power problem: the placebo upper bar lies below the round-trip cost, so a tradable effect would have cleared it (K-0034). Overdue stocks underperformed slightly on average, but the latest third reversed sign (one of the card's own kill conditions) and the one-session horizon was wrong-signed. The flag fires on a sizeable share of firm-quarters, so benign delays (calendar shifts, other filing items, dataset gaps) probably dilute it. Large-cap release dates are pre-announced, so lateness is likely priced. The rule's hit rate was never reported (K-0036).
- avoid: Do not retune delay_sessions or hold_days, or move to the longer horizon that looks larger descriptively: new trials on the same events. Do not refile the same anniversary rule as late reporter or disclosure-timing; it shares data and date prediction with earnings-announcement-premium, so those trials count together.
- open questions: A cleaner delay event (explicit late-filing notice, or announced versus expected dates) might behave differently, but neither is loadable today. Less-covered names are untested. The release-session reaction after an overdue flag was not isolated.
- related: H-0023, H-0024, H-0015, H-0008, H-0019

## H-0027 – Release-anchored trading-window net flow - LIQ-500 dollar-neutral, at each real 8-K earnings release long net repurchasers and short net stock-compensation suppliers, hold 5 days

- family: `trading-window-flows` · mechanism: flow_structural · instruments: US liquid stocks (LIQ-500), dollar-neutral: at each real earnings release long net repurchasers and short net stock-compensation suppliers, five-session hold, 2004 to 2020
- outcome: rejected at G1 on the mechanism test: placebo percentile under the bar, gross just under round-trip cost, latest third wrong sign; strategy not run
- lesson: The release-anchored version did not reproduce H-0019's pass, so that pass was probably filing-linked drift, not a flow concentrated just after the trading window opens. The effect built slowly with the horizon (nothing in the first sessions, larger at the longest horizons), the slow-drift shape the card named as a kill condition; the latest third reversed sign, another declared kill condition. Gross sat just under round-trip cost and the placebo bar about at cost, so the percentile miss is a near miss, but the two declared failures make it a refutation of the window-flow story in this form.
- avoid: Do not retune leg_quantile, hold_days or the net-flow score, move to the longer horizon that looks larger, or refile the same events as buyback yield, net issuance or insider selling after the release: a third trial of the same idea. Do not read the positive gross as support (K-0025).
- open questions: If net-flow information exists it is slow and style-like (repurchasers versus issuers), so it would need a low-turnover tilt on an always-invested book against a same-exposure benchmark (K-0027, K-0030), and it should be argued as a style premium, not a calendar flow. Event-matched controls were not run.
- related: H-0019, H-0028, H-0023

## H-0028 – Earnings-reaction drift on real 8-K release dates - LIQ-500 dollar-neutral, follow the sign of a large standardized release-session reaction, hold 5 days

- family: `post-earnings-announcement-drift` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), dollar-neutral: follow the sign of a large release-session reaction on real earnings dates, five-session hold, 2004 to 2020
- outcome: mechanism test passed clearly; rejected at G1 on the strategy: net Sharpe below T-bills and the bootstrap bound of the difference below zero, with a deep drawdown for a market-neutral book
- lesson: Strongest mechanism result in the lab, and the book still lost to T-bills. Following a large standardized release-session reaction earned same-direction abnormal returns, far above the placebo cloud, above cost, positive in every third including the latest, mostly in the first sessions after entry. Yet the dollar-neutral book, invested about half the time, earned less than cash. This is not the fade or thin exposure of H-0016/H-0019, so the gap is unexplained: event weights shrink when many names report together, hedge-basket turnover, and a generic cost tier for names that just moved several deviations. The gate output has no gross/net split.
- avoid: Do not retune z_threshold or hold_days, and do not refile the same reaction-following events as earnings momentum or announcement-return continuation: they share events and count together. Do not read the mechanism pass as a tradable edge (K-0030).
- open questions: Reconcile event study and book first: gross by sleeve, event-weighted versus equal-weighted, cost of the hedge basket, and cost on reaction-day opens. The market's own reaction looks like a better surprise measure than the accounting change of H-0024. A lower-turnover implementation, or a tilt on an always-invested book, is the natural next form.
- related: H-0024, H-0023, H-0026, H-0019

## H-0029 – Turnover-conditioned short-term momentum - LIQ-500 dollar-neutral, weekly: among the highest-turnover stocks of the past month, long the past-month winners and short the past-month losers, hold 5 days

- family: `short-term-momentum` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), weekly dollar-neutral: among the highest-turnover stocks of the past month, long past-month winners and short losers, five-session hold, 1998 to 2020
- outcome: rejected at G1 on the mechanism test: small positive gross, inside the placebo cloud, gross a small fraction of round-trip cost, latest third negative; strategy not run
- lesson: The turnover-split momentum claim is not visible in LIQ-500 at a weekly horizon. Not a power problem: the event sample was very large, the placebo bar sat below round-trip cost and gross covered only a fraction of cost, so a tradable effect would have shown. The first two thirds leaned positive and the latest reversed, the early-era pattern of the other one-month-return books (study 5, H-0007, K-0012), and the descriptive horizons were not monotone. The paper forms and holds monthly; here selection rolls weekly with heavy overlap, so even a real effect would face high turnover.
- avoid: Do not add turnover, volume or size conditioners to the one-month return sort in LIQ-500 (high-turnover momentum, low-turnover reversal, size splits): another look at the same cross-section. Do not retune formation_days or quantile.
- open questions: A monthly-rebalanced version has a different cost profile but the latest-third reversal and the wide gap to cost give it a low prior. The conditioning may live in less-covered names, which are not loadable.
- related: H-0007, H-0009, H-0014, H-0030

## H-0030 – No-news shock reversal in the S&P 500 - dollar-neutral, buy peer-adjusted daily losers and sell winners on sessions without an 8-K earnings release, staggered 5-day hold, 2005-2020

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: S&P 500 members, daily dollar-neutral: long peer-adjusted one-day losers, short winners, on sessions without an earnings release, staggered five-session hold, 2005 to 2020
- outcome: rejected at G1: the no-news reversal cleared the placebo test, but gross per event covered only a fraction of round-trip cost; strategy not run
- lesson: The reversal exists but is untradable at this horizon. Removing earnings sessions and netting out correlated peers left a real effect, positive in all three blocks, with a huge event set, so not a power problem; but it is well under the cost of trading each cohort in and out. It was strongest early, nearly absent in the middle and partly back late, and it grew with the horizon, unlike a fast liquidity concession: a five-session hold may be too short. Other news (M&A, guidance) stays in the sample. Strategy gates were not reached. G0 was vacuous until the Builder altered the flag test (K-0045).
- avoid: Do not refile this sort with another conditioner (more news filters, peer count, leg size, hold of three or seven sessions): K-0044 says conditioning changes significance, not size relative to cost. No daily-rebalanced taker book on it.
- open questions: Does the reversal live at a monthly or slower horizon with much lower turnover? That would be one new trial in the same family, argued from the slow build seen here, not tuned. Whether the peer adjustment or the news exclusion carried the significance was not separated.
- related: H-0007, H-0029, H-0006, H-0028

## H-0031 – Earnings-reaction drift, fixed risk-scaled event slots - LIQ-500, follow large 8-K release-session reactions, no gross normalization, liquid net hedge, hold 5 days

- family: `post-earnings-announcement-drift` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), market-neutral: follow large standardized release-session reactions with fixed risk-scaled slots, net hedge in the 100 most liquid members, five-session hold, 2004 to 2020
- outcome: mechanism test passed clearly again; rejected at G1 on the strategy: net Sharpe below T-bills, bootstrap bound of the difference below zero, exposure above the floor
- lesson: The reaction drift passed again, far above the placebo cloud, above cost and positive in every third, yet the fixed-slot book, invested a bit under half the time, earned less than cash. Un-normalized slots were the main fix proposed after H-0028, so weight normalization is not what separates study from book. Gross covered cost by only a modest multiple, so the hedge, higher costs on names that just moved several deviations and the T-bill hurdle left nothing. The gap is still not decomposed: the gate gives no gross/net or long/short split.
- avoid: The card's own stop rule has fired: no further market-neutral reaction-following book with a new weighting, hedge basket, z_threshold, hold_days or event_weight. Do not read the mechanism pass as a tradable edge.
- open questions: Gate output with gross versus net and long versus short sleeves would show where the return went. The long-only tilt on an always-invested core (H-0033) came much closer, which points at the short side, hedge or cash handling as the main suspects.
- related: H-0028, H-0033, H-0024

## H-0032 – Fundamental anomalies resolved at earnings news - LIQ-500 dollar-neutral, long good-composite / short bad-composite stocks only in a 5-session window around their predicted 8-K release, hold 5 days

- family: `anomalies-at-earnings-news` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), dollar-neutral: long good / short bad accruals-profitability-asset-growth composite, held only in a five-session window around the predicted 8-K release, 2005 to 2020
- outcome: rejected at G1 on the mechanism test: event average above the placebo average but under the placebo 95th-percentile bar, gross below round-trip cost, latest third negative; strategy not run
- lesson: No sign that fundamental anomalies concentrate at earnings news in LIQ-500. The window earned more than the always-on placebo average but stayed below its upper bar, and the bar sat about at cost, so this is not tradable in this form and not just a power problem. It faded era by era and turned negative in the latest third, a declared kill condition that fits decay after publication. The first session was flat and the effect grew with the horizon: the slow shape of an always-on anomaly, not an announcement-day jump. The hit rate of the predicted dates was never reported, so some dilution is possible.
- avoid: Do not retune half_window or leg_quantile, add anomalies, or refile the composite as quality or accruals at earnings: the predicted-date rule is shared with H-0023 and H-0026, so those trials count together. No short-window books on slow fundamentals in LIQ-500.
- open questions: If the composite earns anything it is a slow style tilt at low turnover on an always-invested book, not a window effect. Measuring how often the predicted window contains the real release would settle the dilution question.
- related: H-0023, H-0026, H-0028, H-0019

## H-0033 – Positive earnings-reaction tilt on a cap-weighted core - LIQ-500 long-only, overweight stocks after a large positive 8-K release-session reaction for 5 days, no shorts, no hedge basket

- family: `post-earnings-announcement-drift` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), long-only: cap-weighted core plus an overweight on large positive release-session reactions, five-session hold, vs SPY
- outcome: rejected at G1: mechanism passed, the book beat SPY on the point estimate and the bootstrap bound of the Sharpe difference was above zero, but the margin stayed under the fixed bar
- lesson: Closest the family has come. The positive side alone shows the drift, above the placebo bar, well above cost, positive in all thirds, so H-0028's pass did not live only in the short side. But the effect weakened from each third to the next, and the tilt is a limited share of a core that mostly tracks the market, so the extra risk-adjusted return was too small for the margin. No core-only or random-tilt control is reported, so how much of the difference to SPY is tilt and how much is the liquid core is unknown. A G2 sub-period check would probably have been hard.
- avoid: Do not enlarge the tilt budget, max_name_weight, z_threshold or hold_days to close the margin: new trials on the same events, with more tracking error and cost. Do not bring shorts or a hedge basket back (H-0028, H-0031).
- open questions: A control that separates the tilt from the core, and a cheaper or slower way to take the same long-side drift, deserve a card. The era decay needs to be looked at on its own before more PEAD trials are spent.
- related: H-0028, H-0031, H-0024

## H-0034 – Non-earnings 8-K news-reaction drift - LIQ-500, follow large standardized reactions on sessions with a non-earnings 8-K filing, fixed event slots, hold 5 days

- family: `post-earnings-announcement-drift` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), follow large reactions on sessions with a non-earnings 8-K, fixed slots, five-session hold, 2004 to 2020
- outcome: rejected at G1: average slightly wrong-signed, far under the placebo bar, below cost; strategy not run
- lesson: Clean negative on a dense event set, so not a power problem: narrow placebo cloud, wrong-signed average, positive in only one third. Following large reactions on days with a filed non-earnings 8-K gives no drift; longer horizons leaned negative, far below cost. Filing-identified news did not turn reversal into drift, so the earnings result (H-0028) seems tied to earnings releases, not to filed news. Untested dilution: item types are pooled, and the filing session can trail the press release by days.
- avoid: Do not re-slice the same events by item type, threshold or hold, and do not trade the mirror: its sign is dev-selected and far below cost. Do not refile as news drift or headline momentum on the same 8-K flag. Filing under the earnings-drift family makes this failure count against it.
- open questions: A card on one filing type with a surprise argued in advance is a different claim with its own trials. Press-release timestamps would remove the timing doubt but are not loadable.
- related: H-0028, H-0030, H-0033, H-0009

## H-0035 – Intraday liquidation-cascade rebound on Binance perps - fade 1-hour moves of 4+ sigma on 3x volume dominated by aggressive takers, both sides, hold 2 hours

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: Binance USD-M perps, top liquid names, 15-minute candles, both sides, two-hour hold
- outcome: passed G1; rejected at G2: net Sharpe at doubled costs was not positive and the last third of dev lost, so one block carried more than all the profit
- lesson: Passed G1 but died at G2 on cost and era. Modeled costs took about half of gross, so doubling them left nothing. The first two thirds of dev earned and the last lost, so one block carried more than the whole profit. Neighbors paid more with larger moves and shorter holds, and a one-candle delay roughly halved the result: the rebound is real but front-loaded, and a late taker pays for the first part. Random-timed books lost heavily, mostly cost drag, so that pass says little about timing. A position leaving the universe mid-hold broke G0; the Builder closed such trades early, a small deviation from the card.
- avoid: Do not refile the rule with the best-looking neighbor (higher threshold, shorter hold): dev-selected, a new trial on the same events. Do not trust modeled slippage at cascade moments.
- open questions: Why did the last third of dev lose: cascades running on in a persistent crash? An era split of the same events would tell; the holdout is untouched. A maker-style entry cannot be simulated here.
- related: H-0006, H-0007, H-0030

## H-0036 – Day-of-week mood in speculative stocks - LIQ-500 beta-neutral, long high-idiosyncratic-volatility stocks over the last session of the week, short them over the first session, flat otherwise

- family: `day-of-week-mood` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), beta-neutral: long the high idiosyncratic-volatility fifth over the last session of the week, short it over the first session of the next week, flat otherwise, 1998 to 2020
- outcome: rejected at G1 on the mechanism test: the event study cleared the placebo bar by a wide margin with the right sign, but gross per event stayed just under the round-trip cost; strategy not run
- lesson: The weekday effect on speculative stocks exists in LIQ-500 at the session level: far above the placebo cloud, concentrated in the first session and smaller at longer horizons, as Birru places it. But gross landed just under the round-trip cost, and the first two thirds of dev carried it: the latest third was flat to slightly negative, the card's own decay condition, consistent with a 2018 publication. The cost ratio prices only the speculative leg; the real book also trades a hedge basket, so net would be worse. A near miss on cost plus decay, not an absent mechanism and not a power problem.
- avoid: Do not retune ivol_lookback_days or leg_quantile, add other weekdays, or refile as a Friday or Monday effect on the same sort to close the small cost gap: the latest third says the effect has already faded, and a taker book that turns over twice a week cannot get it back.
- open questions: Only a much cheaper way to take the same side (a small weekday tilt on an always-invested book, or a maker-style entry) could matter, and the decay makes even that unattractive. The weekday pattern of the index itself is a different and weaker claim. The post-publication years were seen only through the latest third.
- related: H-0016, H-0030, H-0029, H-0007

## H-0037 – Twin-ETF premium reversion - market-neutral, fade a large price gap between two US ETFs holding the same basket (HY credit, aggregate bonds, TIPS, EM and developed equity), hold 5 days

- family: `etf-premium-arbitrage` · mechanism: liquidity_provision · instruments: five pairs of US ETFs on the same basket (credit, bonds, TIPS, EM and developed equity), market-neutral twin-gap fade, five-session hold, 2007 to 2020
- outcome: rejected at G1 on the mechanism test: right sign in every third, but under the placebo bar and gross about half of round-trip cost; strategy not run
- lesson: Wrapper gaps close slowly in the right direction, but the gain is small and inside the placebo cloud. The placebo bar sits just under the cost and the gross is well under it, so this is mostly an effect too small to trade, with some power loss from few events on few dates. The spread built up to five sessions and was smaller at ten, so it is not an index-difference drift. It was largest in the earliest third, which includes the 2008 credit stress, and weaker afterwards. Borrow fees and index differences between twins were not modelled; both would lower a pass.
- avoid: Do not retune lookback_days or z_entry, move the cost floor, or add pairs after seeing results. Do not add exact twins on liquid underlyings (the card excluded them: arbitrage there is intraday). Do not call another daily fade of a recent deviation a new mechanism without wrapper evidence.
- open questions: The AP-band story is about price against NAV or intraday premium, which the catalog does not hold; daily closes of two wrappers mostly measure noise common to both. A stress-only version has too few events for the placebo gate (K-0026).
- related: H-0006, H-0030, H-0035

## H-0038 – Treasury auction supply cycle - short TLT in the 3 sessions up to each 5y-30y coupon auction cluster, long TLT in the 3 sessions after it, flat otherwise (SHY as duration control)

- family: `treasury-auction-supply-concession` · mechanism: flow_structural · instruments: TLT short before and long after 5y to 30y Treasury coupon auction clusters, flat otherwise, SHY as duration control, 2002 to 2020
- outcome: rejected at G1 on the event count: zero events in the mechanism test although G0 counted events; untestable, not refuted
- lesson: The test could not tell, and the cause is unknown. G0 passed with a real event count while G1 saw none, which looks like a framework or design mismatch rather than a market result. Candidate causes, unconfirmed: the abnormal-return step needs a peer set and the universe holds only TLT and SHY; the event mask is cut by a tradable or universe field the generic auction dataset lacks; or the first-session-of-short-state event is lost between diagnostic and gate. The Builder had warned its harness showed no events. Nothing is learned about a supply concession.
- avoid: Do not refile with another window_days, extra instruments or a calendar proxy for auction dates (the H-0008 mistake) before the zero-event cause is known. A plain re-run after a fix is a Chair decision on trial counting, not a new idea.
- open questions: Once events register: does TLT lag SHY before the auctions and recover after? Split mid-month (10y, 30y) from end-of-month (5y, 7y) clusters, as the card asked and the Builder did not implement. The dataset shows an auction only about a week ahead, so a longer pre-window cannot be tested.
- related: H-0037, H-0002, H-0008

## H-0039 – Perp leverage-crowding unwind - top-20 Binance perps, dollar-neutral, short the highest and long the lowest trailing funding within past-week-return halves, hold 5 days

- family: `perp-leverage-crowding` · mechanism: flow_structural · instruments: Binance USD-M perps, PIT top twenty, dollar-neutral: short highest and long lowest trailing funding within past-week-return halves, five-day hold, 2020 to 2022 dev
- outcome: rejected at G1 on the mechanism test: price-only event study just cleared the placebo bar, but gross stayed under the round-trip cost; strategy not run
- lesson: The crowding signal has a positive price effect that barely clears the placebo bar, but it is not tradable in this form and it is one episode: the middle third of dev earned many times the first and the latest third lost. The placebo bar lay below cost, so it is not just a power problem. The effect grew with the horizon and was smallest at one session, so it reads as a multi-day unwind, not a one-day reversal. Cautions: many perps sit at the default funding rate, so ties broken by liquidity can make the score a liquidity sort; no volatility-matched control; funding received by the short leg would flatter any strategy.
- avoid: Do not retune funding_days or hold_days, or add the volatility control or a longer hold as a rescue on the same events: new trials on the same data. Do not read a placebo pass as support when the latest block flips sign. Do not rank on funding values tied at the default rate.
- open questions: Does the unwind exist outside the 2021 leverage boom? A per-era report and a tie-free score (funding relative to its own history or to basis) would say; the holdout is untouched. The Builder built its own top-twenty universe because the gate supplied none.
- related: H-0035, H-0006, H-0004

## H-0040 – BTC-led catch-up in lagging altcoins - after a 1-hour BTC jump of 3+ sigma, long each top-volume altcoin that has moved less than half as much, hold 4 hours

- family: `btc-lead-altcoin-lag` · mechanism: cross_asset_information · instruments: Binance USD-M perps, 15-minute candles: long lagging top-volume altcoins after a large one-hour BTC upward jump, four-hour hold, dev 2020 to 2022
- outcome: passed G1; rejected at G2: neighbours too far below the primary, and one dev third carried most of the return
- lesson: Strong at the primary setting and robust where short-horizon crypto rules usually die: it survived doubled costs and a one-candle later fill, and every neighbour stayed positive. It failed on stability. The edge rose with the jump threshold, so the lowest threshold in the grid lost most of it, and one third of dev carried most of the return while the latest third lost. Trades cluster on BTC jump days, so independent episodes are far fewer than the trade count. Earlier owner research saw the same weakness in later years, so the 2023 to 2026 holdout is contaminated and cannot arbitrate.
- avoid: Do not narrow the grid to the higher thresholds, switch the leader to spot BTC or ETH, add the short side, or change the lag ratio or hold after seeing this: dev-selected variants of a rule already tried in dozens of earlier configurations (research 15 to 17) are new trials, not rescues (K-0058). Do not refile it as altcoin beta catch-up or leader-follower under another name.
- open questions: The owner's forward paper test (from 2026-10-01) is the only clean out-of-sample evidence; wait for it. A new card could ask whether the lag lives in particular follower liquidity tiers, or needs a news-driven BTC jump rather than a liquidation cascade (overlaps H-0035). An episode split of the losing block is untested.
- related: H-0035, H-0039, H-0013, H-0006

## H-0041 – Flight-to-safety reversal - after a session where US stocks fall sharply while long Treasuries rally, tilt a 60/40 SPY/IEF book to 100 % SPY for 5 sessions

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: SPY, IEF and TLT daily ETFs 2002-2020: tilt of a stock-bond mix to all SPY for a week after stocks fall and TLT rises
- outcome: rejected at G1 (mechanism): gross above cost but placebo percentile under the bar, bar above cost; latest third negative
- lesson: Near miss, closer to 'cannot tell' than refuted: after sessions where stocks fell and long Treasuries rose, stocks beat Treasuries on average with gross above cost, but under the placebo bar, and the bar itself sat above cost. Random windows also favour equities over Treasuries, so part of the raw number is generic drift. The first two thirds of dev were positive and the latest third negative, a declared kill condition, possibly selloffs that kept going in crash episodes (unverified). The effect also grew with the horizon, so it looks more like slow drift than a quick unwind. The card's key control could not be reported.
- avoid: Do not retune the multiple, hold or TLT condition, or add a VIX or credit conditioner: same events, new trials. Do not refile stress rebounds of equities against bonds under a new name; studies 6 and 7 share the mechanism. Do not mark every universe instrument as an event.
- open questions: Is this only the market bounce after stress of studies 6 and 7, and does the Treasuries-up condition add anything? The control (equity drops with Treasuries falling) could not be reported and needs its own card. A per-episode view (2008, 2020) would show if the latest-third loss is one crash.
- related: H-0003, H-0006, H-0030, H-0035, H-0038

## H-0042 – Macro-announcement beta premium - shift IEF into the 3 highest-beta ETFs over scheduled CPI, payrolls and FOMC days, 2 sessions

- family: `macro-announcement-premium` · mechanism: risk_premium · instruments: ten US ETFs: high-beta against low-beta over two sessions around CPI, payrolls and FOMC days, 2002 to 2020
- outcome: rejected at G1 on the mechanism test: right sign and positive in every third of dev, but under the placebo upper bar, and gross per event was below the round-trip cost; strategy not run
- lesson: The announcement-day beta spread across ETFs is positive in every third of dev but sits inside the cloud of time-shifted placebo windows of the same ETFs, and gross is below round-trip cost. The placebo upper bar is itself below cost, so this is an effect too small to trade in this form, not a power problem. The placebo average was positive too (equities beat bonds and gold in any window), so part of the raw gain is generic drift. The gain shows at the two-session horizon only and is gone at three and five sessions: it sits on the announcement session and is not kept. Weakest in the latest third. The tilt never ran.
- avoid: Do not retune tilt, beta_lookback or the window, and do not split the same events into CPI, payrolls and FOMC subsets after seeing this: new trials on the same dates. Do not refile as pre-FOMC drift or announcement-day beta on these ten ETFs.
- open questions: A beta sort inside equities on announcement days removes the equity-versus-bond drift, but the month-turn beta spread faded (K-0038): state the latest-third sign as a kill condition. A split by release type could not be reported by the gate.
- related: H-0016, H-0025, H-0023, H-0041

## H-0043 – Credit-ETF gap to its bond index - tilt the IEF sleeve of a 60/40 book into HYG/JNK/LQD for 5 days after the ETF falls well below what its ICE BofA OAS and Treasury yields imply

- family: `etf-premium-arbitrage` · mechanism: liquidity_provision · instruments: HYG, JNK and LQD tilted out of the IEF sleeve of a SPY/IEF mix after the ETF falls below what ICE BofA spreads and Treasury yields imply; SPY, IEF, TLT and SHY as unmarked peers; 2003 to 2020
- outcome: rejected at G1 on the event count: zero events in the mechanism test and already zero at G0, so no mechanism result and no strategy run. Untestable, not refuted.
- lesson: The test could not tell, and a zero here looks like a data or pipeline fault, not a market result. A two-sigma residual gap should fire regularly in any healthy series over many years, so an empty set points at the inputs: the lab's copy of the ICE BofA spread series may start late or be thin, the valid-day rule (all four FRED series present and changed) may drop most days, or gaps may blank the 252-session regression window. The Builder could not enforce the card's coverage check at G0 and asked for verification. Nothing is learned about credit-ETF gaps to bond value.
- avoid: Do not refile with other z_entry or gap_days values: the empty set does not depend on them, and a lower threshold cannot fix missing data. Do not resubmit before the cause is known; a plain rerun after a data fix is a Chair decision on trial counting. Do not count this as evidence against H-0037's open question.
- open questions: Once the spread series are confirmed to cover the period, the card's question stands: does the wrapper's excess move against bond value revert, or does the ETF lead the evaluated index (the death the card predicted)? A cheap event-count and coverage check by year before filing would avoid another empty run.
- related: H-0037, H-0038, H-0021, H-0041

## H-0044 – Month-end FX hedge-rebalancing flow - equity month-to-date performance gaps (US vs six home markets) predict the currency move against the dollar into the month-end fix, currency ETFs, last 5 sessions

- family: `rebalancing-flow-pressure` · mechanism: flow_structural · instruments: six currency ETFs against the dollar, last five sessions of each month, 2007 to 2020
- outcome: rejected at G1 on the strategy: lost money before costs, bound below zero; the mechanism test passed narrowly
- lesson: Mechanism test passed only narrowly: the move into the fix day beat the placebo bar by a hair, gross was a little above cost, and the bar itself sat above cost, so effect and luck cannot be told apart. The horizon shape fits a fix-day build and the latest third was positive, but the middle third, around the 2015 reform, was wrong-signed. The book lost before costs with both legs negative, though the event study is positive on nearly the same window. Possible causes: weights set by equity-gap size, one common dollar bet when all six gaps share a sign, exit at the next open. Unreconciled: construction or bug.
- avoid: Do not refile the same month-ends with another entry_lead, another equity-gap proxy or other country ETFs, or a fix-window variant: same events, new trials. Do not read the narrow pass as a tradable edge: one window a month, flat in between (K-0027). Do not resubmit the gap-weighted book unchanged.
- open questions: Reconcile event study and book first: equal weight by sign versus gap weight, exit at the fix-day close versus the next open, gross by sleeve. The flow trades intraday around the fix, which daily ETF opens cannot show; intraday FX or currency futures are not loadable. The decay-after-reform kill condition did not fire (latest third positive, middle negative), so era is not the explanation.
- related: H-0002, H-0046, H-0050, H-0062, H-0070

## H-0045 – FOMC-cycle equity tilt - 60/40 SPY/IEF book overweight SPY in even weeks and underweight in odd weeks of FOMC cycle time, weekly switches

- family: `macro-announcement-premium` · mechanism: risk_premium · instruments: SPY against IEF in a 60/40 book, overweight SPY in even weeks and underweight in odd weeks of FOMC cycle time; TLT, SHY, LQD as unmarked peers; daily ETFs 2002 to 2020
- outcome: rejected at G1: gross covered cost, but the placebo percentile was just under the bar, which itself lies above cost; latest third negative; strategy not run
- lesson: No reliable FOMC-cycle premium of SPY over bonds in 2002-2020. Marking both even weeks (long) and odd weeks (short) left the placebo mean near zero, so this is not generic equity drift. Gross cleared cost but stayed just under a placebo bar that itself lies above cost: closer to 'cannot tell' than refuted. Against it: nothing at one session (so it is not the H-0042 announcement day), gone at ten, the first two thirds carried it and the latest third, after publication, reversed, and doubled costs would very likely have erased it.
- avoid: Do not retune tilt, offset or the week definition, split the same dates by cycle week or by FOMC meeting, or refile as pre-FOMC drift, Fed-information premium or even-week effect: same dates, new trials that count under macro-announcement-premium. Do not read the positive gross as support without the placebo bar and the latest-third sign.
- open questions: The paper's effect may sit in the equity premium itself, not against Treasuries: an equity-only even-versus-odd test is a different card. An era split of the latest third is untested; ETFs have no forward data, so G4 is the ceiling.
- related: H-0042, H-0041, H-0025

## H-0046 – Threshold-rebalancing pressure - when a simulated 60/40 SPY/IEF book drifts past its band, tilt a 60/40 book against the rebalancers' next-session trade for one session

- family: `rebalancing-flow-pressure` · mechanism: flow_structural · instruments: a 60/40 SPY/IEF book tilted for one session against a simulated threshold rebalancer; event study on SPY, VTI, DIA and IWM against bond ETF peers; daily ETFs 2003 to 2020
- outcome: rejected at G1: mechanism test passed clearly (above placebo, gross several times cost), but the tilt book's Sharpe was below the 60/40 benchmark and the bootstrap bound was below zero
- lesson: Strongest placebo result in the lab and gross well above cost, yet an always-invested SPY/IEF tilt did not beat the plain mix, so thin exposure, shorts, hedges or cash are not the whole gap between study and book. Differences: four equity ETFs against four bond peers versus SPY and IEF only; the effect built over about five sessions and was gone by ten, so the fixed one-session hold caught part; it shrank each third. The generic reversal of the stock-minus-bond spread after large relative moves is unseparated. Benchmark-relative return, drawdown and Sharpe disagreed oddly (asked owner).
- avoid: Do not refile with a longer hold, another threshold_pp or tilt, other ETFs, or the same breach days under a new name (band breach, pension rebalancing): same events, new trials. Do not read the mechanism pass as a tradable edge or as proof that rebalancers cause it.
- open questions: A control card: large relative stock-bond moves that do not breach the band, and bond-driven versus equity-driven breaches, to separate rebalancing from generic spread reversal. An equity-only or futures test may fit the paper better.
- related: H-0002, H-0041, H-0044, H-0033, H-0025, H-0045

## H-0047 – Post-macro-release drift across asset classes - on CPI, payrolls and FOMC days, long the ETFs with the largest vol-standardized reaction and short the smallest, hold 5 sessions, dollar-neutral

- family: `post-macro-announcement-drift` · mechanism: cross_asset_information · instruments: 19 US asset-class ETFs, long/short by release-day reaction on CPI, payrolls and FOMC days, five-session hold, 2002 to 2020
- outcome: rejected at G1 on the mechanism test: abnormal return after the release-day reaction had the wrong sign, below the placebo cloud, negative in every third of dev; strategy not run
- lesson: The continuation claim failed in the wrong direction. Ranked by release-day reaction, the extreme ETFs did slightly worse than their unmarked peers, with the same sign in every third (no decay story), nothing at the first session and growing out to ten. Not a power problem: both sides were marked, so the placebo mean was near zero, and the placebo upper bar was at about round-trip cost. Slow-capital drift after macro news is not visible across asset-class ETFs, and the stock-level reaction drift (K-0046) does not carry over. The reversal is of the order of cost, so a mirror trade would roughly break even before any real friction.
- avoid: Do not flip the sign and refile as macro-release reversal or overreaction: a dev-selected variant on the same events, a new trial of this family. Do not retune top_k or hold_days, split by CPI, payrolls or FOMC, or swap ETFs.
- open questions: Release days are not separated from any large day: a reversal may be generic ETF behaviour (H-0037, H-0041, K-0056) and the calendar may add nothing. A non-release-day control would tell.
- related: H-0042, H-0045, H-0041, H-0037, H-0028, H-0033

## H-0048 – Month-end Treasury index-extension tilt - 60/40 SPY/IEF book that holds its bond sleeve in TLT instead of IEF over the last 2 sessions of each month

- family: `bond-index-extension-flow` · mechanism: flow_structural · instruments: 60/40 SPY/IEF book with the bond sleeve held in TLT over the last two sessions of each month; SHY, LQD, AGG, TIP as unmarked peers; daily ETFs 2002 to 2020
- outcome: rejected at G1: placebo bar cleared narrowly and positive in every third, but gross per event was about half of round-trip cost; strategy not run
- lesson: The month-end duration concession shows up in TLT minus IEF but is too small to trade. It cleared the placebo bar narrowly, with a placebo mean near zero (not generic duration drift), stayed positive in every third while shrinking toward the latest, and sat on the last session with a give-back at five and ten sessions, as the paper predicts. Gross was about half the round-trip cost and the placebo bar lies below cost, so this is not a power problem; gross also fell well short of the card's own forecast. A long-minus-belly pair probably cancels the common part of the concession, which IEF already earns.
- avoid: Do not retune window_sessions (the gain is bunched at the last session, the round trip is paid either way), swap in other long ETFs, or refile as index extension or month-end duration demand: same dates, new trials. No post-window short leg after seeing the give-back.
- open questions: Is the concession mainly in holding duration at all over the window (duration against bills), not long against belly? That changes average duration against the benchmark (K-0005) and needs its own exposure argument. ETFs have no forward data; G4 is the ceiling.
- related: H-0001, H-0002, H-0038, H-0046, H-0016

## H-0049 – Flushed vs unflushed crashes in crypto perps - after a large bottom-tercile daily drop, long coins whose perp funding collapsed, short coins whose funding held, BTC/ETH hedged, hold 3 days

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: Binance USD-M perps, top thirty by volume ex BTC/ETH: after big daily drops, long coins with collapsing funding, short coins with steady funding, BTC/ETH hedge, 2020 to 2022
- outcome: rejected at G1: code says event count (just under the minimum), but the mechanism was measured and failed: wrong-signed, inside the placebo cloud, cost not covered, latest third clearly negative
- lesson: Funding falling on a crash day did not separate rebounds from continuation. Pooled, flushed coins did slightly worse than unflushed ones: nothing at one day, wrong-signed at three and five. The first two thirds of dev leaned right but inside noise; the latest third (2022 bear market) held about half the events and was clearly wrong-signed, the card's own kill condition; negative funding there may mark persistent selling, not a one-off flush (unverified). The code says too few events, but the mechanism was measured and absent: more events would not fix the sign.
- avoid: Do not lower k_sigma to reach the event minimum, retune hold_days or the funding comparisons, or flip the sides (long unflushed, short flushed): a mirror trade chosen from a wrong-signed bear-market block is a dev-selected new trial. Do not refile as funding-conditioned dip-buy, liquidation-flush rebound or leverage-flush reversal: with H-0006 it is the same family and idea.
- open questions: The by-side result (flushed longs and unflushed shorts, each against unmarked peers) was not reported, so which leg failed is unknown. Whether any crash reversal exists in perps outside a bear regime cannot be told from one three-year dev window with a single boom-and-bust cycle. K-0049 suggests any payoff goes to those providing liquidity at the stress moment, not to a daily taker.
- related: H-0006, H-0039, H-0035, H-0040

## H-0050 – Volatility-control re-leveraging flow - tilt a 60/40 SPY/IEF book to all SPY for 2 sessions when an old large S&P day is about to leave the 20/60-session realized-vol windows

- family: `rebalancing-flow-pressure` · mechanism: flow_structural · instruments: SPY, IVV, VTI and DIA marked against IEF, TLT, SHY and AGG as unmarked peers; the unrun book was a 60/40 SPY/IEF mix tilted to all SPY for two sessions; daily ETFs 2003 to 2020
- outcome: rejected at G1: coded as event count, but the mechanism was also measured and failed (wrong-signed, inside the placebo cloud, latest third negative)
- lesson: No sign of a vol-control roll-off flow in daily ETFs. After an old large S&P day was due to leave the realized-vol windows, SPY did not beat the bond ETFs over two sessions: the average was slightly wrong-signed and well inside the placebo cloud, only the middle third was positive, and the latest third (most vol-control AUM) was negative, the card's own kill condition. The trigger fired on far fewer dates than forecast, so the test was thin and its placebo bar sat above the effect the book needed; but sign, horizon shape and era give no reason to expect a hidden effect.
- avoid: Do not lower the threshold, add EWMA or other vol-window variants, or change hold_days to raise the event count: same trigger, new trials. Do not flip the sign. Do not refile as vol-targeting or risk-parity deleveraging flow with the same SPY/IEF tilt (H-0041, H-0046 share it). State expected event dates and marked events separately.
- open questions: Rule-mandated flows may exist where they trade (index futures, closing auction), which daily ETF bars cannot show. A deleveraging trigger, when a large day enters the window, is a separate claim, confounded with stress rebounds (K-0056), low prior.
- related: H-0046, H-0041, H-0002, H-0003, H-0049

## H-0051 – Speculator-flow liquidity premium - CFTC futures positioning into commodity and currency ETFs, long what speculators sold, short what they bought, hold 5 days

- family: `speculator-flow-liquidity-provision` · mechanism: liquidity_provision · instruments: commodity, metal and currency ETFs sorted weekly on CFTC speculator flow, five-session hold, 2006 to 2020
- outcome: rejected at G1 on the mechanism test: wrong-signed average inside the placebo cloud, gross below cost; no strategy run
- lesson: No speculator-flow concession is visible in these ETFs at the report lag. Not a power problem: the event set was large and the sign was wrong, so this is not a near miss. Only the latest third had the predicted sign, the first two were wrong-signed, so there is no early-era decay to blame. The one- and two-session horizons were about zero and only the ten- and twenty-session horizons leaned the predicted way: the shape of slow drift, not a reverting concession. Entry is days after the Tuesday as-of date, so the fast part of any concession is gone, and the flow sort is tied to last week's return (reversal and beta confounds were not separated).
- avoid: Do not flip the sign, move to the twenty-session horizon that looks better descriptively, split commodities from currencies, or retune leg_fraction and z_window_weeks: dev-selected variants of the same events are new trials. Do not refile CFTC speculator positioning (changes, levels, extremes) under another name; H-0057 used the same data and ETFs and also found nothing.
- open questions: Two designs on CFTC positioning through ETFs have now ended without an effect, so further ETF-based cards have a low prior. Testing positioning against the futures returns themselves, or a design that controls for last week's return, would need data that is not loadable today. ETFs and COT have no forward source, so G4 would have been the ceiling.
- related: H-0057, H-0062, H-0035

## H-0052 – Macro-release volatility crush - short the VIX-futures ETP (VIXY) over the open-to-open step containing each scheduled CPI, payrolls or FOMC release plus one step, bond and gold ETFs as unmarked peers

- family: `macro-announcement-premium` · mechanism: volatility · instruments: VIXY (short-term VIX-futures ETP) short over each scheduled CPI, payrolls and FOMC release step; SHY, IEF, TLT, AGG and GLD as unmarked peers; daily ETFs 2011 to 2020
- outcome: rejected at G1 (mechanism): positive abnormal return, gross several times cost, but placebo percentile under the bar; strategy not run
- lesson: Release timing added little to ordinary short-VIXY carry. The event average was positive, but time-shifted placebo windows, which carry the same roll-down, already earned over half of it, so the event sat inside the placebo cloud. Gross was well above cost, yet the placebo bar was above cost too, so a coin-flip near miss (K-0034), not a refutation: VIXY's daily noise makes a few hundred events a weak test. Against the story: the first third of dev was about flat, the middle third carried most, and the effect kept growing with the horizon, the shape of roll-down drift, not of a release-time crush. The latest third stayed positive but smaller than the middle.
- avoid: Do not retune post_steps, split the dates by release type, swap in another VIX ETP or add a volatility conditioner: same dates, new trials. Do not read a positive gross without the placebo mean (K-0025). Jump risk and borrow cost of a short-volatility book are untested.
- open questions: A VIX ETP bundles the release effect with a structural roll cost that a placebo on the same instrument cannot fully net out. Implied volatility measured directly (index options, futures curve) would isolate the claim but is not loadable.
- related: H-0042, H-0045, H-0047

## H-0053 – Return seasonality net of seasonal reversal - LIQ-500 dollar-neutral, monthly: long same-month-minus-other-month winners, short losers, hold 1 month

- family: `return-seasonality` · mechanism: calendar · instruments: US liquid stocks (LIQ-500), monthly dollar-neutral: long strong same-calendar-month history, short weak, one-month hold
- outcome: rejected at G1 on the mechanism test: abnormal return after entry was wrong-signed in every third, far under the placebo bar; strategy not run
- lesson: The seasonal claim is absent in the most liquid US stocks, not just too small: stocks with the strongest same-month history did slightly worse than unmarked peers over the month, with the wrong sign in every third, the pre-publication years included, so this is not decay. The event count was very large and the placebo mean sat near zero as designed, so stock identity and power are not the story. Only the shortest horizons leaned faintly positive, far under round-trip cost. Builder deviations (holiday month-end handling, 'has a return' read as listed and tradable) are too small to flip a sign.
- avoid: Do not retune years_back or leg_quantile, restrict to January or single months, or flip the sign: a mirror trade chosen from a wrong-signed result is a dev-selected new trial. Do not refile quarterly or dividend-month variants as seasonality; they share mechanisms with the earnings and dividend families and count together.
- open questions: If seasonality exists it probably lives where the literature finds it strongest: smaller, less covered stocks (not loadable now, K-0003), or in aggregates such as asset-class ETFs (untested). The earnings-month component could be tested with real release dates, but K-0039 gives that a low prior in LIQ-500.
- related: H-0010, H-0023, H-0015, H-0054

## H-0054 – Residual momentum, beta-neutral - LIQ-500 monthly, long top / short bottom quintile of vol-scaled market-adjusted 12-2 month residual return

- family: `cross-sectional-momentum` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), monthly market-neutral: entries into top and bottom quintile of residual momentum, three-month horizon
- outcome: rejected at G1: right sign, gross well above cost, positive in all thirds, but placebo percentile under the bar; strategy not run
- lesson: Near miss, closer to 'cannot tell' than refuted. Entries into the residual-momentum legs earned a positive abnormal return over the long horizon, gross several times round-trip cost, positive in every third, placebo mean near zero, growing with the horizon (slow drift, not a quick reversal). The percentile stayed under the bar, which sits far above cost: monthly dates with overlapping long windows make the placebo cloud wide (K-0034). The earliest third carried most and the later two were small (K-0060). The event study uses no beta-neutral sizing, so the card's distinctive claim, beta removal, was never tested.
- avoid: Do not retune formation_months or leg_quantile, add a volatility or size conditioner, or move to the horizon that looks larger: same entries, new trials. Do not refile as total-return, twelve-month or industry momentum under a new name; the family carries the momentum trials of study 1 and the calibration run.
- open questions: If the drift is real it is a slow style premium, better argued as a low-turnover tilt on an always-invested book against a same-exposure benchmark (K-0027). A by-side report and an era split were not reported. The card itself expected the absolute Sharpe bar to be the likely strategy death.
- related: H-0029, H-0011, H-0033, H-0007

## H-0055 – Variance-risk-premium equity tilt - 60/40 SPY/IEF book, more SPY when VIX-implied variance is high relative to SPY realized variance, weekly

- family: `variance-risk-premium-timing` · mechanism: risk_premium · instruments: SPY against IEF, TLT, SHY, AGG peers; unrun book: weekly SPY/IEF tilt on VIX-implied minus realized variance, 2003 to 2020
- outcome: rejected at G1: right sign, gross well above cost, positive in all thirds, but placebo percentile under the bar; strategy not run
- lesson: Right direction, closer to 'cannot tell' than refuted. Marking both high and low premium weeks, the stock-over-bond spread was positive, gross several times cost, positive in every third including the latest, and it grew with the horizon, so it is not the quick stress bounce of K-0056. It stayed under a bar far above cost: weekly signals persist and long windows overlap, so independent episodes are few and the cloud is wide (K-0026). The middle third carried most. The placebo mean sat below zero, so generic drift did not fully cancel, and no by-side split was reported. The card's own estimate put the Sharpe gain under the required margin unless the effect was at the top of its range.
- avoid: Do not retune tilt, rank_days or the quintile cuts, or swap in realized-variance-only or VIX-level rules (H-0003 and studies 6 and 7 cover them). Do not add a trend or credit conditioner. Do not file a card whose own estimate of the gain on the traded pair is under the required margin without saying why the real effect should be larger.
- open questions: Which side earns it, the overweight after high premium or the underweight after low premium, and does it survive outside the post-crisis recovery? That needs a by-side and an era report. More equity-bond pairs add events but not independent episodes. Implied variance measured directly (options, futures) is not loadable. ETFs have no forward data, so G4 is the ceiling.
- related: H-0003, H-0041, H-0045, H-0046

## H-0056 – Oil-specific shock underreaction - weekly tilt of a 60/40 SPY/IEF book against the past month's WTI move not explained by the stock market, hold ~1 month

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: SPY against IEF, TLT, AGG, SHY peers; unrun book: weekly 60/40 SPY/IEF tilt on WTI shock net of stocks
- outcome: rejected at G1: mechanism wrong-signed, lower tail of the placebo cloud, same sign in all thirds; strategy not run
- lesson: The underreaction direction failed outright: after a large oil-specific rise SPY did not lag Treasuries, it led them, with the same sign in every third and a gap that widened with the horizon. The placebo mean was near zero (both signs marked), so this is neither generic drift nor a power problem, and the card's own latest-third condition failed too. The oil residual left after removing the stock move may mark reflation or risk-on news that equities keep pricing, not neglected news. Events cluster in few oil episodes, so a reliable reverse effect is not shown either.
- avoid: Do not flip the sign and refile as oil-shock momentum or a reflation tilt: a mirror chosen from a wrong-signed dev result is a new trial of this family. Do not retune lookback_days or tilt_per_z, change the residualization window, or swap WTI for Brent or oil futures. Do not refile other commodity-to-equity lead-lag (gold, copper, gas) on SPY/IEF without saying why the channel differs.
- open questions: Does the sign depend on why oil moved (inflation news versus demand), or on the side (rises versus falls)? The gate reports no by-side or by-cause split, so this is unknown. Sector-level responses (energy producers versus oil consumers) are untested. The published effect is reported to have weakened after 2008, so it may simply be gone in the post-publication years.
- related: H-0013, H-0040, H-0047, H-0053, H-0055, H-0041

## H-0057 – Hedging-pressure premium - CFTC positioning into commodity and currency ETFs, monthly dollar-neutral, long unusual speculator net long, short the mirror

- family: `hedging-pressure-premium` · mechanism: risk_premium · instruments: commodity, metal and G10 currency ETFs, monthly dollar-neutral on CFTC speculator positioning against its own history, 2007 to 2020
- outcome: rejected at G1 on the mechanism test: average about zero, mid placebo cloud, below cost; only the earliest third positive; strategy not run
- lesson: No monthly hedging-pressure premium shows when the positioning z-score is traded through ETFs. The event set was large and the placebo upper bar far above round-trip cost, so the effect the card forecast would have shown; the average was about zero with no consistent shape across horizons. Only the earliest third (few ETFs, commodity boom and bust) was clearly positive, the latest negative: the decay of K-0060. Likely dilution: futures-holding funds carry heavy roll and tracking noise, and physical metal and currency-deposit trusts do not earn the futures roll that is part of the premium. This does not refute the premium in futures themselves.
- avoid: Do not retune z_window_weeks, avg_reports or the return-half split, split commodities from currencies after seeing this, or flip the sign: a mirror trade chosen from a weak or wrong-signed block is a new trial. Do not refile the same CFTC level under another name (COT extremes, speculator positioning, insurance premium).
- open questions: The CFTC data now loads, so the weekly-change card H-0051 (opposite sign, short horizon, same data and almost the same ETFs) can be judged on its own; if filed, say why its trials count apart from this one. Testing positioning against futures returns rather than ETF returns is not possible with today's loaders.
- related: H-0051, H-0060

## H-0058 – Token vesting overhang on Binance perps - beta-neutral, short coins aged 30-365 days since listing, long coins listed over 2 years, weekly

- family: `new-listing-overhang` · mechanism: flow_structural · instruments: Binance USD-M perps, point-in-time top thirty: young listings as the short-side event set, other members as peers; weekly, 2020 to 2022
- outcome: rejected at G1 on the mechanism test: wrong sign, low in the placebo cloud; young coins led in the first two thirds and lagged only in the latest
- lesson: The overhang story was not visible: in the liquid top thirty, young coins did not lag seasoned ones; they led through the boom years and lagged only in the 2022 bear market. That fits a higher beta to the market direction better than vesting supply, and the G1 event study is raw, so the card's beta-neutral sizing, its distinguishing control, was never tested. The liquidity filter also admits only young coins that already drew volume, which favours winners. The placebo cloud was very wide for a quarter-long altcoin horizon. The marked count per date looked far above the forecast: possible misread of listing age (question to the owner).
- avoid: Do not resubmit with other min_age_days, young_max_days or leg sizes: a further trial of this family on the same few years. Do not flip to long young coins; the sign comes from one boom. Do not treat the top-N liquidity filter as a control for young-coin selection.
- open questions: A beta- and size-matched comparison of young against seasoned coins, plus a per-era report, would separate overhang from beta. Listing age from token launch or unlock data is not loadable. The dev window holds a single boom and bust (K-0006), so forward or holdout data is the next real evidence.
- related: H-0004, H-0021, H-0039

## H-0059 – R&D-increase underreaction - LIQ-500 long-only, hold for 12 months stocks whose trailing R&D spending and R&D intensity just rose sharply, monthly rebalance

- family: `rd-investment-underreaction` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), long-only: stocks whose R&D and R&D intensity just rose sharply, held for months, monthly, 1998 to 2020
- outcome: rejected at G1 on the mechanism test: positive and several times cost in every third, but equal to same-stock placebo windows; strategy not run
- lesson: The timing of the R&D increase adds nothing visible. The positive number belongs to which stocks are picked, not when: R&D-intensive stocks beat the other liquid names in almost any window of 1999 to 2020, so placebo windows of the same stocks earned nearly the same (K-0025). The placebo cloud was comparatively narrow, so this is not a power failure for an effect of the claimed size. The sign held in every third and grew with the horizon, so what exists looks like a slow style premium of R&D-heavy growth names, which a same-stock placebo removes by design. The test sees only the first quarter of a twelve-month drift claim.
- avoid: Do not retune growth_min, hold_months or the intensity floor, or refile as intangible investment, innovation or capitalized-R&D underreaction: same stocks, same events. Do not read the positive raw gross as support for the mechanism.
- open questions: If the object is the style premium of R&D-intensive stocks, it is a different card: a low-turnover tilt on an always-invested cap-weighted core judged against SPY with a same-exposure control (K-0005, K-0027), stating the growth-era and high-beta confound. A matched control of R&D-intensive stocks without an increase would separate timing from level.
- related: H-0032, H-0054, H-0033

## H-0060 – Cross-country long-term reversal - 21 country equity ETFs, long the 5 worst and short the 5 best 48-month returns skipping the last year, monthly

- family: `long-term-reversal` · mechanism: behavioral · instruments: SPY and iShares single-country equity ETFs, monthly long the worst and short the best multi-year performers with the last year skipped, 2003 to 2020
- outcome: rejected at G1 on the mechanism test: the average was slightly wrong-signed, low in the placebo cloud and below cost; wrong sign in the first two thirds, about zero in the latest; strategy not run
- lesson: No multi-year country reversal in this ETF set: long-term losers did not beat long-term winners over the following quarter, and both sides were marked, so generic drift is netted out. The placebo bar lay well above cost and its mean was below zero, so a modest effect would have been tested. Power for the real claim is limited, though: a four-year formation window leaves few independent cycles in eighteen years, and the test sees only one quarter of a drift claimed over years. Persistent US outperformance and the emerging-market cycle may have kept the legs in place (unverified). USD country ETFs also carry currency, so equity overshooting is not isolated.
- avoid: Do not retune formation_months, leg_size or the skip, add countries after the fact, or flip to country momentum because the sign was wrong: a mirror chosen from dev is a new trial, and momentum belongs to the cross-sectional-momentum family.
- open questions: Currency alone behaved differently (H-0062); whether the equity or the currency part drives country ETF returns is not separated, and no by-leg report was produced. G1 cannot test horizons beyond one quarter.
- related: H-0062, H-0054, H-0044

## H-0061 – Default-spread business-conditions tilt - 60/40 SPY/IEF book, more SPY when the Moody's Baa-Aaa spread is high against its own 5-year history, less when low, monthly, tilt persists for months

- family: `default-spread-risk-premium-timing` · mechanism: risk_premium · instruments: SPY marked against Treasury and aggregate-bond ETF peers on the Baa-Aaa spread versus its own history; unrun book: 60/40 SPY/IEF tilt, 2003 to 2020
- outcome: rejected at G1 on the mechanism test: slightly wrong-signed, low in the placebo cloud; the first third wrong-signed, later two small; strategy not run
- lesson: No default-spread premium appeared. When the spread was wide against its own history, SPY lagged Treasuries in the first third of dev, which holds the financial crisis: spreads widened and equities kept falling, the persistent-crash risk the card named. The later thirds were right-signed but small, well inside the placebo cloud, and nothing grew with the horizon. A wrong sign is not a near miss. Within one history, high compensation in bad states cannot be separated from persistent crashes. The event count fell short of the forecast, so signal history may not have warmed up the first years (question to the owner).
- avoid: Do not retune window_days or tilt, add a trend or volatility conditioner to avoid crashes (H-0003, H-0055, studies 2 and 9), or flip the sign. Do not refile term-spread, credit-spread or yield-curve timing of SPY against IEF under a new family: same events, same pair.
- open questions: More independent bets (several equity markets or sectors against bonds) would add cross-sections but not crises. The spread could be tested as a crash marker (drawdown reduction) rather than as a premium; that is a different claim.
- related: H-0055, H-0003, H-0041, H-0056

## H-0062 – G10 currency value (PPP reversion) - FRED spot vs its 5-year average, long 2 cheapest / short 2 richest currency ETFs, monthly

- family: `long-term-reversal` · mechanism: risk_premium · instruments: six G10 currency trust ETFs, monthly dollar-neutral: long two cheapest, short two richest against own five-year average spot, 2007 to 2020
- outcome: mechanism test passed; rejected at G1 on the absolute net Sharpe floor, though it beat T-bills with a reliable bootstrap bound
- lesson: First slow-horizon card to clear the placebo bar clearly: cheap currencies beat rich ones, building with the horizon, positive in the populated thirds, gross many times cost, placebo mean near zero. The low-volatility book beat T-bills reliably but missed the absolute Sharpe floor, as the card predicted. Caveats: the warm-up seems not fed by pre-ETF history, so the effective sample is about nine years, the first third is nearly empty and the publication check has little earlier data; carry is mixed in (rich currencies were low-yield); the score is nominal. Real in this sample, not established.
- avoid: Do not tune lookback_years or n_per_leg, add currencies, or lever or vol-target the book to clear the Sharpe floor: dev-selected rescues are new trials. Do not file a value score on the same six trusts under another name.
- open questions: Separate value from carry (value within carry-matched currencies, or inflation-adjusted anchors); more currencies or futures would add breadth but need data. Check what history the signal really received (question to the owner). ETFs have no forward data, so G4 is the ceiling.
- related: H-0060, H-0044, H-0051

## H-0063 – Stop-cascade breakout from compressed ranges on Binance perps - follow the first taker-dominated, high-volume 15m close outside an unusually narrow 24h range, both sides, hold 6 hours

- family: `stop-cascade-breakout` · mechanism: flow_structural · instruments: Binance perps top fifteen, 15-minute bars, long/short breakouts from compressed ranges, six-hour hold
- outcome: passed G1 narrowly; rejected at G2: neighbors unstable, one-candle delay erased it, doubled costs made it negative
- lesson: Gross per trade was only just above the card's own bar and modeled costs took most of it, so G1 was a thin pass. G2 shows the continuation is front-loaded: one candle later flipped the sign, which is the card's own condition for 'the card is wrong' (the H-0035 shape, now on the continuation side). The short-range neighbors lost money. All three dev thirds were positive, but the latest was clearly the weakest. A small fast edge that a taker reaches too late.
- avoid: Do not refile the better-looking wider-range or longer-hold neighbors, or tighter flow thresholds: dev-selected, a new trial on the same events. Do not relabel it as volatility squeeze, range expansion, Donchian or liquidation-follow breakout on the same 15-minute perps. Do not rely on a modeled next-open fill for a move defined by taker aggression.
- open questions: Does the continuation exist at a slower horizon (many hours to days) where a late fill matters less, or only for fast or maker fills that this engine cannot simulate? Untested: an episode split of the weak latest block, and whether market-wide state (all coins breaking at once) separates real runs from single-coin noise.
- related: H-0035, H-0040, H-0039, H-0006

## H-0064 – Pre-announcement liquidity-provision reversal - LIQ-500, long 3-session losers / short winners just before their predicted 8-K earnings release, hold 5 sessions

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: US liquid stocks (LIQ-500), unhedged long/short: three-session losers long, winners short, just before predicted 8-K release, five-session hold
- outcome: mechanism test passed clearly; rejected at G1 on the strategy: Sharpe beat T-bills reliably but stayed under the absolute floor, deep drawdown; latest third wrong-signed
- lesson: First conditioner on a return sort in LIQ-500 that lifted event gross clearly above cost (contrast H-0030, K-0044). But it decayed: strongest in the earliest third (financial-crisis rebounds), weaker in the middle, wrong-signed in the latest, a declared kill condition. It kept building from one to ten sessions, not a quick concession. The unhedged book earned far less than the event study implies, with a deep drawdown for a neutral book; the gap is undecomposed (no gross/net or sleeve split).
- avoid: Do not retune formation_days, the lead, leg_quantile or hold, nor add a hedge basket or long-only leg to reach the Sharpe floor: same events, new trials. Do not read the pooled pass as live while the latest third is negative (K-0060).
- open questions: Is the decay an episode (crisis rebounds in the first third) or publication? An episode split of the same events would tell. A control with the same sort at dates away from the predicted release would show whether the window enlarges reversal. The hit rate of the predicted date is unreported.
- related: H-0030, H-0007, H-0023, H-0026, H-0028, H-0029

## H-0065 – Quarter-end window-dressing cycle - LIQ-500 dollar-neutral, follow residual QTD winners minus losers in the last 10 sessions of a quarter, fade them in the first 5 of the next

- family: `quarter-end-window-dressing` · mechanism: calendar · instruments: US liquid stocks (LIQ-500), dollar-neutral: follow residual quarter-to-date winners before quarter end, fade them after
- outcome: rejected at G1 on the mechanism test: average about zero, placebo percentile far under the bar, gross a small fraction of cost; strategy not run
- lesson: No quarter-end window-dressing cycle visible in LIQ-500. Not a power problem: many events, placebo bar below round-trip cost, gross a small part of cost. Signs flipped between thirds (wrong, right, wrong) and longer horizons were no better. Caveat: the follow and fade entries sort on nearly the same residual with opposite sides, so generic momentum or reversal cancels, but so would two real effects of opposite sign; the by-phase report asked for never reached the gate. Only about two event dates per quarter: few independent episodes.
- avoid: Do not retune pre_days, post_days or leg_quantile, or keep only the fourth quarter after seeing the thirds: new trials on the same few dates. Do not refile as quarter-end momentum or turn-of-quarter reversal on the same sort.
- open questions: A phase-by-phase event study (pressure and release separately, placebo mean checked) would show whether one phase hides in the pool. Fourth-quarter tax-loss selling alone is narrower and has very few dates. Holdings evidence (13F) is not loadable for enough quarters.
- related: H-0016, H-0020, H-0054, H-0030, H-0029

## H-0066 – Earnings-news transfer to not-yet-reporting peers - LIQ-500 long/short, follow a large 8-K release reaction in the announcer's correlated peers, hold 5 days

- family: `peer-lead-lag-diffusion` · mechanism: cross_asset_information · instruments: US liquid stocks (LIQ-500), long/short: follow a large 8-K release reaction in correlated peers that have not reported, five-day hold
- outcome: rejected at G1 on the mechanism test: small positive average, placebo percentile well under the bar, gross a fraction of cost; strategy not run
- lesson: A dated, verified news event did not rescue peer diffusion. Peers moved slightly with the announcer at short horizons, but the average sat inside the placebo cloud, the bar was below round-trip cost (a tradable effect would have shown) and longer horizons turned negative: noise or overreaction, not slow transfer. Thirds ran from wrong to right, the reverse of decay; early 8-K coverage gaps may let already-reported peers in (K-0035), untested. The peer map is only a return correlation. With H-0013, undated and dated versions are both flat.
- avoid: Do not retune z_threshold, peers_k or hold_days, nor trade the mirror (overreaction) because longer horizons are negative: dev-selected sign (K-0072). No further correlation-peer cards on LIQ-500.
- open questions: Explicit economic links (suppliers, customers, industry codes) are the untested channel but not loadable. Less-covered names are untested. 8-K coverage by year would show whether early dilution hid anything.
- related: H-0013, H-0028, H-0047, H-0056, H-0067

## H-0067 – Earnings-release volume visibility premium - LIQ-500 dollar-neutral, long announcers with abnormally high release-session volume, short abnormally low, matched on reaction sign and size, hold 5 days

- family: `high-volume-visibility-premium` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), dollar-neutral: among announcers, long high and short low release-session volume, matched on reaction
- outcome: rejected at G1 on the mechanism test: slightly negative average, placebo percentile far under the bar, no third positive; strategy not run
- lesson: Answers the question H-0014 left open: abnormal volume tied to a real release session, inside matched reaction bins, gives no visibility premium in LIQ-500. The average was wrong-signed in every third, worst in the latest, and below the same-stock placebo mean. The placebo bar was below round-trip cost, so not a power problem. Very short horizons were about zero. Large caps are always visible; release volume probably measures news size and disagreement that matching only partly removes. The negative sign is dev-selected.
- avoid: Do not trade the mirror (low release volume over high) or retune leg_quantile, hold_days or the bins. No more volume-based attention stories on LIQ-500: with H-0009 and H-0014 this is the third dead one.
- open questions: A volume effect, if any, lives in less-covered names or at slower horizons, neither tested. Volume as a conditioner of reaction drift is the same data as the PEAD family and would count there.
- related: H-0014, H-0009, H-0028, H-0031, H-0024

## H-0068 – Post-release attention unwind in past winners - LIQ-500 market-neutral, short 12-month winners for 5 days after a real 8-K release with a non-extreme reaction

- family: `earnings-announcement-premium` · mechanism: behavioral · instruments: LIQ-500 stocks, market-neutral: short year-long winners after a real 8-K release, 2004 to 2020
- outcome: rejected at G1 on the strategy: the mechanism test cleared the placebo bar only at the margin, but the book earned less than T-bills and the bootstrap bound of the Sharpe difference was below zero
- lesson: Mechanism test passed only at the margin: the event average just cleared the placebo bar, gross was a modest multiple of cost and below the card's own central expectation. The give-back built with the horizon instead of appearing in the first sessions, and almost all of the pooled mean sat in the earliest third (middle about zero, latest barely positive). The book, invested about a third of the time, earned less than T-bills: a thin per-event gap on few small slots a year cannot reach the Sharpe bar. Same profile as H-0064.
- avoid: Do not retune formation window, winner quantile, reaction cut or hold: a longer hold is a new trial on the same events. Do not refile as salience give-back or attention unwind; trials count here.
- open questions: Release-specific give-back versus generic fading of winners is not separated: try a control sort at dates without a release. If slow drift, argue it as a low-turnover tilt, not a five-session market-neutral book.
- related: H-0064, H-0032, H-0023, H-0028, H-0067

## H-0069 – Retail opening-auction attention premium - LIQ-500 market-neutral, short both extreme up- and down-movers at the next open, hedged with the most liquid members, hold 1 session

- family: `retail-attention-opening-pressure` · mechanism: liquidity_provision · instruments: US liquid stocks (LIQ-500), market-neutral: short extreme up- and down-movers at the next open, one-session hold, 2001 to 2020
- outcome: rejected at G1 on costs: the mechanism beat the placebos in every third, but gross per event covered only a fraction of round-trip cost; strategy not run
- lesson: A small sign-independent effect exists in LIQ-500: after extreme stock-specific moves the next open-to-close return was below the other members, well outside the placebo cloud (whose mean leaned the other way), positive in all thirds with no decay, and it lasted a few sessions instead of giving back overnight. But it is far smaller than the literature figures the card quoted from all-stock samples, and the placebo bar lies well below round-trip cost, so this is not a power problem: the effect is real but untradable at taker cost. The card forecast this death. The hedge basket would have added cost on top.
- avoid: Do not retune k_sigma, lookback_days or the hold, and do not refile the same extreme-move events as an overnight-versus-intraday, opening-auction or retail-attention variant: same events, new trials. Do not narrow to the most liquid ranks just to cut cost unless the card argues the effect survives there; it probably shrinks with liquidity. No daily taker book on a gross this far under cost.
- open questions: The claim of the same sign after up- and down-moves was never separated: G1 pools both, so the gain may come from one side. A one-sided card is a new trial and needs its own argument. Maker-style fills or less liquid names would change the cost side but cannot be simulated or loaded.
- related: H-0030, H-0007, H-0036, H-0064, H-0014

## H-0070 – Equity-stress carry-unwind reversal in currencies - after an SPY down-shock day, long the CurrencyShares trust that fell most and short the one that rose most (relative to the six), hold 5 sessions

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: six G10 currency trust ETFs after SPY down-shock days: long the biggest relative loser, short the biggest relative winner, 5 sessions
- outcome: rejected at G1 (mechanism): average positive but inside the placebo cloud, upper placebo bar below cost, gross far below cost; no strategy run
- lesson: Not a power problem: the event set was large and the upper placebo bar sat below round-trip cost, so a tradable effect would have cleared it. The average was positive but barely above the placebo mean. It came from the crisis-heavy first third, faded in the middle and was wrong-signed in the latest third, a declared kill condition. The horizon profile was nearly flat from the first to the fifth session and much larger only at ten: slow drift, not a concession that reverses within the week. The long side is the higher-beta currency, so what remained may be the equity rebound after the shock rather than a currency liquidity concession (K-0074).
- avoid: Do not retune k or hold_days, move to the ten-session horizon that looks larger, or flip to following the shock. Do not refile as carry-unwind, safe-haven or funding-currency reversal on the same six trusts with another trigger (VIX, FX volatility, dollar move): same events, new trials. Do not read this as evidence on H-0062's currency value: different horizon and mechanism.
- open questions: Forced FX unwinds need data where they trade (intraday FX, currency futures); daily trust opens miss a reversal in the Asian session. Matching the legs on equity beta would separate concession from rebound, but the prior is low. The slow ten-session build is a carry or value question for H-0062's family.
- related: H-0062, H-0041, H-0049, H-0006, H-0035

## H-0071 – Leverage-led vs spot-led big moves in Binance alts - after a 2-sigma day, fade coins whose perp-vs-spot volume ratio spiked, follow coins whose spot volume led, BTC-hedged, hold 3 days

- family: `perp-leverage-crowding` · mechanism: flow_structural · instruments: Binance USD-M perps outside BTC and ETH (point-in-time top thirty), big-move days classified by the perp-versus-spot volume ratio, signal read in spot volume, BTC-hedged, 2020 to 2022
- outcome: rejected at G1: wrong-signed average inside the placebo cloud, gross below cost, only the earliest third positive
- lesson: Splitting big-move days by where the volume traded (perp versus spot) did not separate forced from informational moves. The leverage-led minus spot-led gap was slightly wrong-signed and inside the placebo cloud, more negative at five and ten days, and positive only in the earliest third (the 2020 boom). Thousands of events and a placebo bar well under cost: no separation in this form, not a power problem. A perp volume surge may mark where informed traders act, so the ratio is a weak proxy for liquidation. Second failed forced-vs-informational separator in perps after funding (H-0049).
- avoid: Do not refile the split with another venue or volume ratio, k_sigma, hold or baseline window: same question on the same events (H-0049, K-0066). Do not trade the mirror (follow leverage-led, fade spot-led): the sign is dev-selected and sits inside the placebo cloud. Do not read the boom-era third as a regime worth a card.
- open questions: Forced flow is observed directly only in open interest and liquidation data, which are not loadable; a volume ratio never saw it. An intraday version at the cascade moment is untested, and the dev window holds a single boom-and-bust cycle, so the thirds are regimes, not independent samples.
- related: H-0039, H-0049, H-0035, H-0006

## H-0072 – Mortgage-convexity hedging continuation - follow a large IEF move for 5 sessions while the 10y yield is near its 1-year low, long/short

- family: `mortgage-convexity-hedging` · mechanism: flow_structural · instruments: IEF (seven-to-ten-year Treasury ETF) marked on large days while the ten-year yield was near its one-year low, SHY, SHV and BIL as unmarked near-cash peers, long/short, 2002 to 2020
- outcome: rejected at G1: average inside the placebo cloud, gross a small fraction of cost, latest third negative
- lesson: Large IEF days while the ten-year yield sat near its one-year low did not continue beyond what time-shifted placebos show. The average was barely positive, mid-cloud, a small fraction of round-trip cost; the first sessions were flat to slightly negative and the gain appeared only at longer horizons, the shape of generic bond drift, not hedging flow (two declared kill conditions fired: horizon shape, latest third negative). The placebo bar was under cost, so a tradable effect would have shown: not a power problem. The event study covered only dates with enough unmarked peers (about 2007 onward).
- avoid: Do not refile with another k, band, hold or a different convexity-state proxy (mortgage rate, other yield-distance rule) or another duration ETF on the same days: same events, new trials. Do not file large-day continuation or reversal in Treasury ETFs under a new flow story (auction, hedging, index extension) without observing the flow itself.
- open questions: The control the card asked for (same events with the state filter off, and by side) was not reported, so whether the convexity state changed anything is unknown. Direct MBS duration or swap-market hedging flow is not loadable; a daily Treasury ETF may be too coarse to show a few basis points of yield amplification.
- related: H-0038, H-0047, H-0041, H-0048, H-0070

## H-0073 – VIX term-structure carry - short the VIX-futures ETP (VIXY) sized by S&P 500 implied-vol contango (VIX below VIX3M), flat in backwardation, daily

- family: `variance-risk-premium-timing` · mechanism: volatility · instruments: VIXY (short-term VIX-futures ETP) short when the S&P 500 implied-volatility curve is in contango (VIX below three-month VIX); SHY, IEF, TLT, AGG and GLD as unmarked peers; daily ETFs 2011 to 2020
- outcome: rejected at G1: positive gross far above cost, but placebo shorts of VIXY on other dates earned most of it, so the percentile missed the bar; strategy not run
- lesson: The contango slope did not separate paid from unpaid short-VIXY days beyond the unconditional roll-down. Gross was a large multiple of cost, yet placebo windows of the same instrument earned most of it, so the slope added little. The horizon profile fits carry, not timing: the gain accrued about evenly per session and kept growing with the horizon. It faded across the thirds of dev, close to zero in the latest. The placebo bar lay far above cost because VIXY is noisy, so a small conditioning gain could not have cleared it, but nothing suggests a large one. Tail days, the premium's real risk, were never simulated.
- avoid: Do not re-time a short VIXY with another conditioner (VIX level, other curve ratios, calendar, k or d changes, another VIX ETP): the null is always the unconditional short, which already earns most of the gain. Do not read the positive gross without the placebo mean (K-0025).
- open questions: The slope may matter for risk, not average return: does leaving the short in backwardation cut the tail days and drawdown of an untimed short? That is a drawdown claim and needs its own test, with borrow cost and spike days. The futures curve itself is not loadable. Whether the unconditional roll-down is still paid in the latest years is untested here.
- related: H-0052, H-0055, H-0003

## H-0074 – BTC-led catch-up in non-following altcoins - after a 1-hour BTC jump of 3+ sigma, long each top-volume altcoin that did not rise (flat or down over the same hour), hold 4 hours

- family: `btc-lead-altcoin-lag` · mechanism: cross_asset_information · instruments: Binance USD-M perps, 15-minute candles: long each top-volume altcoin that did not rise (flat or down) in the hour of a large BTC upward jump, four-hour hold
- outcome: parked by the owner before any gate as a duplicate of H-0040 (same BTC-led catch-up rule, only the non-following condition differs); no gate ran, nothing was learned about the mechanism
- lesson: Not evidence. The card is a narrower version of the rule H-0040 already tried, chosen after a large post hoc backtest of variants on the same 2020 to 2026 history, so it is a dev-selected rescue and its pattern is the best of many looks. The lab's holdout is contaminated for it and the earlier trials are not seen by the trial counter. H-0040 died on neighbour fragility and one-block concentration, and a narrower condition shrinks the event set further, which usually worsens both. The clean test is the owner's forward registration, not this card.
- avoid: Do not file further narrowed or widened versions of the same BTC-jump rule (lag condition, threshold, hold, leader) in the lab: each is a new trial on contaminated data. Do not argue from the dev-selected pattern that weaker reaction means a bigger catch-up.
- open questions: Whether the lag depends on follower liquidity tier or on a news-driven rather than cascade-driven BTC jump is untested and would be a different card. The family's prior-trial count has to be settled by the Chair and owner before any new card here.
- related: H-0040, H-0035, H-0013

## H-0075 – Treasury-yield shock overshoot in equity sectors - after a large 10y yield move, long the 2 sector ETFs it pushed down, short the 2 it pushed up, hold 5 days

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: ten US equity sector ETFs: long the two pushed down and short the two pushed up by a large ten-year Treasury yield move (FRED yield as signal only), five-session hold, 1999 to 2020
- outcome: rejected at G1 on the mechanism test: average inside the placebo cloud near its middle, only one of three blocks positive, gross a small fraction of round-trip cost; strategy not run
- lesson: No rate-shock overshoot in sector ETFs. The five-session spread move was about zero, at the middle of the placebo cloud, with the placebo bar well below cost and gross a small fraction of cost: not a power problem, not tradable. Only the first third of dev was positive; the other two were negative (K-0060). Horizons of one and three sessions leaned wrong-signed, as the reaching-for-income rival predicts, but the longest turned slightly positive: no shape fits either story. Strategy not run. The first G0 attempt failed on credit-spread series the card never requested (see the data finding on FRED credit spreads).
- avoid: Do not flip the sign and refile as rate-driven continuation, income-fund flow or bond-proxy sector drift: the sign is dev-selected and inside the cloud. Do not vary k_sigma, beta_days, ETFs per side or hold, nor swap in the two-year yield, the curve or a Treasury ETF as trigger: same events, new trials.
- open questions: The control the card did not run: the same sector spreads after large days without a rate shock, to see whether the sort adds anything over generic sector reversal. Rate sensitivity is slow and sector spreads are noisy, so a monthly or slower tilt on rate-sensitive sectors is a different claim with its own trial. Concession after the shock would show only in intraday data, which is not loadable.
- related: H-0041, H-0047, H-0070, H-0072, H-0043

## H-0076 – Korean-exchange premium transmission - Binance perps dollar-neutral, long coins whose Upbit KRW price runs abnormally rich versus Binance, short the abnormally cheap, hold 3 days

- family: `segmented-venue-premium-transmission` · mechanism: cross_asset_information · instruments: Binance perps also listed on Upbit KRW: dollar-neutral, long coins with an abnormally rich Korean price, short the cheap, daily, 2020 to 2022
- outcome: rejected at G1 on the mechanism test: slightly wrong-signed, mid placebo cloud, cost not covered; strategy not run
- lesson: No catch-up on Binance after a coin-specific Korean premium at daily resolution. Not a power problem: many events, a placebo bar about at round-trip cost, and a wrong-signed average at the one, three and five session horizons. Only the ten-session average leaned positive, the slow-drift shape the card itself named as a refutation. The first block is thin (few Upbit-matched coins early in 2020) and the early and latest blocks were negative. The premium is built from daily last trades on both venues, so arbitrage inside the day may already have absorbed it.
- avoid: Do not refile the mirror (fade the Korean premium): its sign is dev-selected and far below cost. Do not retune hold_days, n_leg or baseline_days, or refile the same Upbit-Binance gap as a kimchi premium, cross-venue lead or capital-control card; it is the same trial.
- open questions: Untested: intraday premium dynamics, where arbitrage is fast and a maker may matter; the market-wide premium as a sentiment gauge for crypto direction; delisted Upbit markets and withdrawal-suspension days, never reported. A new card should say why a daily lag would exist.
- related: H-0037, H-0040, H-0074, H-0080, H-0013, H-0066

## H-0077 – Muni closed-end fund discount-shock reversal - buy national muni CEFs whose 5-session return fell far below what the open-end muni bond ETF (MUB) implies, MUB-hedged, hold 5 sessions

- family: `etf-premium-arbitrage` · mechanism: liquidity_provision · instruments: national municipal closed-end funds, long after a relative discount shock, hedged with a short in the muni ETF MUB, daily decisions, week-long slots, 2007 to 2020
- outcome: rejected at G1 on exposure below the floor; the mechanism test passed, but net Sharpe also missed the absolute bar.
- lesson: The mechanism passed clearly: funds far below their MUB-implied move beat peers and a same-fund placebo, gross well above cost, positive in every third but fading over time. The book failed on shape: events came well under the forecast rate, slots sat empty, exposure stayed about half the floor, and net Sharpe missed the absolute bar (gross only modestly above it), so upsizing would not fix it. The MUB hedge lost money alone, and the effect kept building past the one-week hold: the hold catches only the front of a slow reversion.
- avoid: Do not raise slot weights, the slot cap or lower z_entry to lift exposure after seeing this: same events, new trials, and Sharpe does not scale with size. Do not refile the same discount-shock rule on other closed-end funds under a new family name. Do not read the mechanism pass as a tradable edge (K-0027, K-0064).
- open questions: A slower hold argued from the build-up across horizons, with events, slots, weight and mean exposure written down in advance. Untested: a beta-matched control (K-0074), the split by many versus few funds on a date, the hedge's worth, stress before late 2008. Fund list leans to survivors.
- related: H-0037, H-0043, H-0070

## H-0078 – Country closed-end fund catch-up to the foreign market - long a US-listed single-country equity CEF after its 5-session return falls far below its country ETF's, short the ETF, hold 5 days

- family: `etf-premium-arbitrage` · mechanism: liquidity_provision · instruments: US-listed single-country equity closed-end funds, long after a relative shortfall against a fixed same-country ETF, short that ETF, event-driven, week-long slots, 2000 to 2020
- outcome: rejected at G1: mechanism test passed, but exposure missed the floor by a hair and the absolute Sharpe floor was missed even gross; bootstrap bound passed.
- lesson: Mechanism passed again, in a second asset class: funds far behind their country ETF recovered relative to it, well above the placebo cloud and gross several times cost, positive in all thirds though weaker in the latest (K-0060). The book still failed: exposure sat a hair under the floor and the absolute Sharpe floor was missed before costs, so neither costs nor slot size was the cause. The ETF hedge lost money alone; the fund leg carried the gain. The effect kept building for about two weeks, so a one-week hold takes only part of it.
- avoid: Do not raise slot weights or the cap, or lower z_entry, to lift exposure: same events, new trials, and Sharpe does not scale with size. Do not file a third fund-discount card on another fund class as a new family.
- open questions: Change the book, not the event: a hold argued from the build-up, one pooled book sharing slots across fund classes, or a tilt on an always-invested core (K-0027). Untested: split by many versus few funds firing, ticker reuse, survivor lean.
- related: H-0077, H-0037

## H-0079 – Pooled CEF catch-up to its asset-class ETF - seven fund classes share 2 slots: long a CEF after a 2-sigma shortfall vs its ETF anchor, short the anchor, hold 5 days

- family: `etf-premium-arbitrage` · mechanism: liquidity_provision · instruments: 38 closed-end funds in seven classes, long after a shortfall vs an ETF anchor, short the anchor, 2002 to 2020
- outcome: rejected at G1: the mechanism test passed and all checks passed except the absolute Sharpe floor, missed net but cleared gross
- lesson: Pooling seven fund classes fixed the thin exposure and sparse entries of H-0077 and H-0078. The event study sat at the top of the placebo cloud, gross covered cost several times, and the sign held in all three thirds, the latest included. Net Sharpe still missed the floor while gross cleared it: costs on thinly traded funds and the hedge took the margin. The anchor short lost money alone and added little over the long leg, whose result may carry asset-class beta from a falling-rate era. The effect was tiny at one session and built over about two weeks, then flattened: not a one-day bounce, and a five-session hold leaves part of it unharvested.
- avoid: Do not lower z_entry, enlarge slot weights or the cap, or add fund classes to push net Sharpe over the floor: same events, new trials. Do not drop the hedge or swap anchors because the short lost money. Do not refile this event under another family name.
- open questions: Untested: a longer hold argued from the two-week build-up (leaves the brief's short-hold range; write expected cost and net Sharpe first), a beta-matched control for the long leg (K-0074), and whether the hedge pays its cost. List leans to survivors (K-0102).
- related: H-0077, H-0078, H-0037, H-0043

## H-0080 – Credit-ETF liquidity overshoot vs SPY/IEF anchors - tilt a 60/40 book's IEF sleeve into a credit, EM, muni or loan ETF for 5 days after a 2-sigma residual drop

- family: `etf-premium-arbitrage` · mechanism: liquidity_provision · instruments: credit, EM, muni and loan ETFs tilted out of the IEF sleeve of a SPY/IEF mix for a week after a large drop against SPY and IEF; 2003 to 2020
- outcome: rejected at G1 on the mechanism test: abnormal return wrong-signed, placebo percentile far under the bar, cost not covered; strategy not run
- lesson: After a large residual drop against SPY and IEF the credit-type ETF did not rebound: the average was slightly negative at every horizon from one to ten sessions and far inside the placebo cloud, with losses in the earliest and latest thirds. The test leaned in the card's favour (higher equity beta than the peers, K-0074) and still failed. The negative longer horizons fit the card's own rivals: credit-specific news, persistent flow, falling knife. Not a power problem: events above the minimum, G0 and G1 counts agreed, placebo mean about zero.
- avoid: Do not refile with other thresholds, holds, anchors or ETF lists: same events, wrong sign at all horizons. Do not trade the mirror: its sign is dev-selected. This is the stress-rebound evidence of K-0084 again.
- open questions: Wrapper pressure shows only against the basket's own value (premium to NAV), not in daily closes versus factor proxies; that data is not loadable. The first third held few events because most ETFs list late (K-0075).
- related: H-0043, H-0037, H-0041, H-0070, H-0075, H-0077, H-0078, H-0079

## H-0081 – TradFi-stress-gated liquidity provision in crypto perps - when VIX is high, buy the day's BTC-residual losers and short the winners among the top-30 Binance perps, dollar-neutral, hold 3 days

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: Top thirty Binance perps, dollar-neutral: after high-VIX days long BTC-residual losers, short winners, three-day hold
- outcome: rejected at G1: average abnormal return inside the placebo cloud, gross a small fraction of cost, predicted sign in one of three blocks
- lesson: No reversal in this form: the three-day relative move of stress-day losers and winners was about zero, inside the placebo cloud, and the placebo bar lay far below the round-trip cost, so this is not a power problem. A faint bounce at one to two days was gone by three and negative at five and ten, the shape of the large-coin momentum the card named as its likeliest death. Only the latest third had the predicted sign (a bear stretch with few independent dates); the first was flat and the middle wrong-signed. The gate fired on fewer dates than forecast. The VIX channel was never compared with calm days, so 'stress matters' is untested, not refuted.
- avoid: Do not retune vix_min, hold_days or the quintile cut, or refile the BTC-residual sort as VIX-gated, macro-stress, credit-gated or TradFi-contagion liquidity provision: same sort, same dates, new trials. Do not trade the mirror (continuation at five to ten days) or single out the latest third: the sign is dev-selected and the window holds one boom-and-bust cycle.
- open questions: Does any idiosyncratic reversal exist among liquid perps on calm days? The card's own calm-day split was never reported; if the ungated sort is flat, the gate question is moot. Maker-side reversal at the stress moment (K-0049) and smaller pairs are untested.
- related: H-0006, H-0049, H-0071, H-0035, H-0039, H-0070, H-0041

## H-0082 – Perp-listing short-constraint relief - short Binance perps of seasoned-spot coins in their first 8 weeks after the perp launch, hedged with the other top-50 perps, weekly

- family: `short-sale-constraint-relief` · mechanism: flow_structural · instruments: Binance perps (top fifty): short coins in the first weeks after the perp launch, seasoned spot pair, hedged with other perps, weekly
- outcome: rejected at G1: the four-week abnormal return was wrong-signed (marked coins beat peers), far below the placebo bar
- lesson: Seasoned coins in the first weeks after their perp launch did not lag the other liquid perps; on average they led, more at two months than at one or two weeks. That is the slow shape of trend or beta, not a launch-pump reversal or the relief of a short-sale constraint. The sign flipped across thirds and the wrong-signed middle third (probably the 2021 boom, most events) decided the pooled result. Events were ample and the placebo mean near zero, so this is a dev-period refutation, not a power failure, although the gap the card forecast was below the placebo bar.
- avoid: Do not resubmit with another hold, seasoning age or top-n: same events, wrong sign at slow horizons. Do not trade the mirror: its sign is dev-selected and tied to one boom. Do not refile new coins under another channel name (overhang, vesting): H-0004, H-0058 and H-0082 cover it.
- open questions: Only a beta- and attention-neutral design is new: launch events against coins matched on size, beta and prior run-up without a launch. The first days after a launch were never measured. Early launches lack provable seasoning (K-0075).
- related: H-0058, H-0004, H-0039, H-0071

## H-0083 – 52-week-high anchoring net of momentum and volatility - LIQ-500 long-only, monthly: hold the stocks nearest their 52-week high within matched 12-month-return x volatility cells

- family: `52-week-high-anchoring` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), monthly: nearest vs farthest from the 52-week high inside momentum x volatility cells, quarter horizon, 1999 to 2020
- outcome: rejected at G1 on the mechanism test: positive and above cost, placebo mean near zero, but clearly under the placebo bar, which lay above cost; strategy not run
- lesson: Matching on momentum and volatility removed the stock-identity drift that sank H-0011: the placebo mean was near zero and the average was positive and above cost. But it stayed clearly under the placebo bar, which lies several times above cost, so a real effect of half the literature's size could not pass (cannot tell, not refuted). It was not a smooth drift: nothing at short horizons, about zero at one month, almost all of it only at the last horizon. Positive in the first and latest thirds, slightly negative in the middle (likely crisis-era junk rebounds). No strategy was run; the card itself called it borderline.
- avoid: Do not retune leg_fraction, high_window_days, the matching cells or the horizon on these events, and do not run the long-only book as a rescue: same events, new trials. Do not refile nearness to the high as resistance, anchoring or George-Hwang momentum on LIQ-500. The declared horizon-shape condition failed; do not read two positive thirds as support.
- open questions: Both trials of this family are dead at the mechanism test, so only a different claim merits a card: nearness to the high as a conditioner on a dated own-price event (K-0083), less covered stocks, or another asset class. Compare the expected effect with this design's placebo bar (K-0034), not only with cost.
- related: H-0011, H-0054, H-0029, H-0059

## H-0084 – Cross-asset fear premium - 12 ETFs, monthly long the 3 with the richest implied-over-realized vol vs own year, short the 3 cheapest, hold 3 months

- family: `variance-risk-premium-timing` · mechanism: volatility · instruments: twelve ETFs across equity, emerging markets, energy, metals, oil and euro: monthly long the three richest implied-over-realized, short the three cheapest, 2012 to 2020
- outcome: rejected at G1 on the mechanism test: wrong-signed at every horizon, placebo percentile far below the bar; strategy not run
- lesson: The relative fear premium is absent and the sign is wrong, not just short of the bar. Underperformance grew with the horizon, so it is no bounce. Only the earliest third was positive; the latest was worst (K-0060). Inferred, not tested: the rich-ratio leg holds assets in a stress episode that kept going, a beta and trend confound (K-0074) since G1 compares raw returns. Asset-specific rankings did not carry what H-0055's right-signed near miss showed in a time-series equity tilt.
- avoid: Do not retune rv_days or n_per_leg, add indices, or refile as implied-volatility spread, fear gauge or volatility risk premium by asset; it is the same trial in this family. Do not trade the mirror (long cheap fear): its sign is dev-selected.
- open questions: A time-series design over many markets with an always-invested control (the global premium may carry the information, as the card feared); a beta-matched control for the legs. Several of the new indices were discontinued, so a holdout would be thin anyway.
- related: H-0055, H-0073, H-0052, H-0060

## H-0085 – Token supply dilution, beta-matched - top-40 Binance perps, short the fastest-growing token supply and long the slowest within beta halves, 26-week overlapping cohorts

- family: `new-listing-overhang` · mechanism: flow_structural · instruments: Binance perps with Coin Metrics supply: short fastest supply growth, long slowest within beta halves, dollar-neutral, half-year cohorts, 2020 to 2022
- outcome: rejected at G1 on the mechanism test: negative average equal to the same-coin placebo, percentile far under the bar; strategy not run
- lesson: Supply dilution did not separate coins in the expected direction. The placebo carried nearly all of the negative average: the sort picks persistent coin identity (old slow-issuance coins against emission-heavy ones), and in this window the slow side lagged, as the card's own risk warned. Timing within coin added nothing. The sign flipped by third (positive early, strongly negative in the middle), one boom-and-bust cycle (K-0006); beta halves did not rescue it. Only protocol issuance is visible, not vesting unlocks. G1 sees only the first quarter of a half-year hold.
- avoid: Do not refile supply growth with another lookback or hold, or as emission, inflation or staking-yield, since it is the same sort and data. Do not read the negative sign as support for the mirror (long high-issuance coins): it is cycle-dependent and mostly coin identity.
- open questions: A control matched on prior return or size inside the legs; changes in issuance (halvings, emission cuts) as within-coin timing events; unlock schedules from a source that shows vesting, not loadable today; a multi-cycle history.
- related: H-0058, H-0004, H-0082, H-0021

## H-0086 – Net share repurchasers held for a year - LIQ-500 long-only, monthly overlapping 12-month cohorts of the top quintile of trailing net repurchase yield

- family: `trading-window-flows` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), long-only, year-long monthly cohorts of top net-repurchase quintile; event study on entries to both extreme quintiles
- outcome: rejected at G1 on the mechanism test: quarter-horizon average below the placebo mean and far under the bar; book never simulated
- lesson: No support for a slow net-repurchase style drift in LIQ-500. The quarter-horizon average was barely positive, below the average of same-stock placebos and below round-trip cost; the first weeks were slightly negative. The thirds show the K-0060 decay carried to its end: clearly positive early, about zero in the middle, clearly negative lately, where bull-market low-beta drag (K-0074) and publication decay cannot be separated. The placebo bar was far above cost, so a small true effect would have been missed, but the point estimate sat under the placebo mean: nearer 'nothing visible' than a near miss.
- avoid: Do not refile the same sort as share-count change, net issuance, buyback yield or equity financing, or with another quantile, hold or horizon: the stocks and the score are those of H-0019 and H-0027, and across three anchors the evidence is now filing-linked or decayed. Do not argue that the quarter cap hides a year-long effect unless the design can show it.
- open questions: The report gave no split by side, so an issuer-only effect (needs shorting and borrow) is untested. A persistent style premium in the level of repurchase, not in the entry, needs a control that the same-stock placebo does not absorb, ideally matched on size and beta, plus an era split; the judge has no beta-adjusted abnormal return (K-0074). Less covered stocks are not loadable.
- related: H-0019, H-0027, H-0059, H-0083, H-0054

## H-0087 – Bond-to-equity cross-asset momentum - 15 country ETFs, long where the local 10y bond rallied most over 12 months, short where it sold off most, 6-month cohorts

- family: `cross-asset-momentum` · mechanism: cross_asset_information · instruments: fifteen country equity ETFs: monthly long where the local ten-year bond rallied most over a year, short where it sold off most, 2000 to 2020
- outcome: rejected at G1 on the mechanism test: right sign, but percentile well under the bar and the bar above cost; strategy not run
- lesson: A small right-signed average, far below the Scout's forecast and close to the same ETFs' placebo windows: more 'cannot tell' than refuted, since the bar lies above cost. But a declared kill condition fired: the latest third was negative, the earlier two positive (K-0060). The horizon profile was flat, not the slow build the card called for. Unhedged dollar ETFs mix in currency moves that likely work against the long leg (falling local yields often come with a weaker currency); not separated. Yields stamped with a two-month lag blunt an already slow signal.
- avoid: Do not retune lookback_months, hold_months or the country list to lift the percentile, nor refile as bond-equity, yield-change or rates-to-equity momentum on the same ETFs: one trial. Do not trade the mirror.
- open questions: Local-currency or currency-hedged equity returns would test the paper as written; fresher yields are not loadable for most countries. G1 sees only the first quarter of a half-year hold, so a simulated book was never run.
- related: H-0060, H-0088, H-0062, H-0061, H-0047

## H-0088 – Currency value into country equity ETFs - long the 2 cheapest, short the 2 richest of 10 developed currencies vs 5-year average spot, 12-month cohorts

- family: `long-term-reversal` · mechanism: risk_premium · instruments: ten unhedged developed-market country equity ETFs, long the two with the cheapest currency versus its five-year average, short the two richest, twelve-month cohorts
- outcome: mechanism test passed; rejected at G1 on the strategy: net Sharpe near T-bills, far under the absolute floor, bootstrap bound below zero (registry shows only the excess check)
- lesson: The FX-measured currency anchor predicted the USD return of country ETFs over a quarter: above the placebo cloud, gross several times cost, positive in every third, not fading late, so the equity leg did not offset the currency recovery. The twelve-month dollar-neutral book still earned about T-bill returns: costs were minor, gross was near zero, and the long leg's good stand-alone result was mirrored by an equally bad short leg (shared equity drift). Study and book disagree, as in H-0044: the test sees only the first quarter of a year hold, leg betas were not reported, and cash years before the first signal dilute the book. Cause not separated.
- avoid: Do not retune lookback, leg size or hold, add countries, or lever the book to reach the floor. Do not file this score on another vehicle as a new family: it shares the signal with H-0062.
- open questions: Reconcile study and book first: gross on the same dates, by year and leg, and leg betas to the country basket (asked for, not computed). Value versus carry stays unseparated.
- related: H-0062, H-0060, H-0044

## H-0089 – Absorbed taker flow on Binance perps - after an hour of extreme one-sided taker volume that failed to move the price, trade with the passive absorber, both sides, hold 6 hours

- family: `taker-flow-absorption` · mechanism: liquidity_provision · instruments: Binance USD-M perps, point-in-time top twenty, 15-minute candles, both sides, hold of a few hours, dev 2020-2022
- outcome: rejected at G1 on trade count: far too few trades, so Sharpe and bootstrap bound were noise; mechanism never measured
- lesson: Could not tell, not refuted: absorption was never measured. The event is a joint tail (extreme one-sided taker flow, heavy volume, flat or opposite price), and the card itself says taker flow explains same-hour returns, so the set is rare by construction; the forecast of hundreds of trades was far off. Exact-zero tolerance and the five-slot cap add to it. The mirror-set and side controls could not run (no diagnostic channel). Exposure and turnover match the trade count: no sign of a bug.
- avoid: Do not loosen the imbalance threshold, add a return tolerance band or lower the volume bar to raise the count: dev-selected, a new trial, and the looser set drifts toward generic reversal against taker flow (H-0035). State events per year for the joint conditions.
- open questions: Absorption is untested. Needs many more events (more instruments, or a continuous rather than extreme cut) and a reportable control: absorbed hours against flow-driven hours, traded the same way, with a one-candle-later fill.
- related: H-0035, H-0063, H-0040

## H-0090 – Dual-class twin-share gap reversion - LIQ-500, fade a 2-sigma 5-session gap between two share classes of the same company (return correlation >= 0.95), long laggard / short leader, hold 5 days

- family: `etf-premium-arbitrage` · mechanism: liquidity_provision · instruments: pairs of share classes of one US company in LIQ-500, found by return correlation; long laggard, short leader, 5 days
- outcome: rejected at G1 (event count): far too few events; average about equal to cost but inside the placebo cloud, cost check also failed
- lesson: Cannot tell, and barely testable here. Few share-class pairs have both classes in the liquid universe, so the judge counted about an order of magnitude fewer events than forecast, on a few dozen dates. The average was positive but inside the placebo cloud, whose bar lay well above cost, so a tradable effect could be missed; gross only matched cost, not the multiple forecast. Thirds were mixed (middle negative, latest positive and holding most events, likely a few pairs). The horizon shape peaked mid-range, at noise level.
- avoid: Do not loosen the correlation threshold, z_entry or gap window to raise the count: dev-selected, and a looser threshold admits ordinary correlated peers, the dead peer-lead-lag test (H-0013, H-0066). Do not refile the same pair rule as dual-class or voting premium. Do not read this as evidence that share-class gaps do not revert.
- open questions: Only a change in power deserves a card: a universe or explicit pair list holding both classes of every dual-class firm (RAM limits LIQ-1000, K-0003), with a pairs-by-year count written first. Untested: per-pair split, and the cost tier of the less liquid class. Gross near cost leaves a thin net even with more events.
- related: H-0037, H-0077, H-0078, H-0079, H-0080, H-0013, H-0066

## H-0091 – Disposition-gated earnings-news drift on real 8-K dates - LIQ-500 dollar-neutral, among large release reactions long stocks whose holders sit on gains, short those sitting on losses, hold 5 days

- family: `disposition-news-drift` · mechanism: behavioral · instruments: US liquid stocks, dollar-neutral: after large earnings-release reactions, long gain-overhang, short loss-overhang
- outcome: rejected at G1 mechanism test: wrong-signed, below every placebo, negative in every third of dev; strategy not run
- lesson: The contrast went the wrong way: among large release reactions, stocks whose holders sat on gains lagged those sitting on losses, below every time-shifted placebo, so this is not a power problem. The gap was near zero in the first session, grew with the horizon (slow drift, not an announcement effect), and was negative in every third, shrinking toward zero lately. Overhang mostly marks past winners, so the likeliest reading is the H-0068 winner give-back extended to large reactions, with a beta gap between the legs (K-0074) as a rival. No split by news sign was reported, so the disposition channel itself was not isolated.
- avoid: Do not refile the overhang sort with another reference window, reaction threshold, tercile cut or hold: neighbours are the same trial. Do not trade the mirror (long past losers): the sign is dev-selected and it would be a winner-give-back or beta bet, not a disposition claim. Do not rename it capital-gains overhang or reference-price drift.
- open questions: Does any disposition channel exist beyond past-winner give-back? That needs the gain-minus-loss spread inside good-news and inside bad-news cells, a control sort at dates without a release, and legs matched on beta and past return. Less-covered names are untested and not loadable. With H-0009 this is the second wrong-signed disposition card in LIQ-500.
- related: H-0009, H-0068, H-0028, H-0033, H-0034

## H-0092 – Accrual information at the 10-Q/10-K filing - LIQ-500 long/short, long low-accrual and short high-accrual filers from the second session after the SEC filing, hold 5 days

- family: `anomalies-at-earnings-news` · mechanism: behavioral · instruments: LIQ-500 US stocks, unbalanced long low-accrual / short high-accrual filers after the filing, 1998 to 2020
- outcome: mechanism test passed; rejected at G1 on the strategy: net Sharpe near T-bills, bootstrap bound below zero, gross also under the floor
- lesson: The filing-news claim survived its mechanism test: events beat same-stock placebos, were positive in every third and already in the first session, and kept building over later sessions (not flat, not front-loaded). The book still ended near cash: gross was only just above round-trip cost, only the middle third cleared cost, costs took most of the rest, and the unbalanced short leg lost while the long leg earned a little. Costs and event counts matched the forecast, so no sign of a bug. A mechanism pass with gross near cost is not a strategy (K-0064).
- avoid: Do not retune leg_quantile or hold_days, or refile the accrual sort as earnings quality or cash-flow quality at the filing: same events, new trials. Do not repeat an unhedged high-accrual short leg. The registry code hides that the bootstrap bound and the absolute floor failed too.
- open questions: Long versus short side in the event study was not reported; the unbalanced book carries market exposure (K-0074). The ARQ cash-flow field was assumed to be the quarter's own value, never verified. A long-only tilt on an always-invested core (as H-0033) is the natural form.
- related: H-0019, H-0032, H-0027, H-0086, H-0033

## H-0093 – Earnings-seasonality surprise - LIQ-500 market-neutral, long seasonally strong / short seasonally weak upcoming quarters, 5 sessions around the predicted 8-K release

- family: `anomalies-at-earnings-news` · mechanism: behavioral · instruments: LIQ-500 US stocks, market-neutral, one week around the predicted 8-K release
- outcome: rejected at G1: beat the placebos just over the percentile bar, but gross per event stayed below round-trip cost; strategy not run
- lesson: Near cost, not a power failure: many events and dates, placebo bar below cost, so a tradable effect would have shown. The shape fits the claim (small early, larger by the end of the week, not larger beyond) and the latest block was strongest, unlike K-0060. But the first block held almost no events, so 'every third positive' is not shown. Gross sat at the low end of the card's own forecast, about equal to cost; its arithmetic said the book needs far more, so a pass would likely have died at the Sharpe floor (K-0064). Date hit rate and side split were not reported.
- avoid: Do not retune threshold, years_back or the window, or refile the score as earnings seasonality or seasonal surprise: same events, new trials. Do not trust the latest block's size: dev-selected.
- open questions: Untested: which side carries it, whether it lives in the cheapest-to-trade names, and whether late strength is real or a history-rule artefact. A new card needs gross clearly above cost argued in advance.
- related: H-0032, H-0092, H-0023, H-0026, H-0053, H-0028

## H-0094 – News-conditioned drift vs reversal, learned - LIQ-500 dollar-neutral, LightGBM on own-move, earnings-release, volume and volatility features, daily 5-day cohorts

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: LIQ-500 stocks, dollar-neutral daily cohorts on a walk-forward gradient-boosted score, five-session hold
- outcome: rejected at G1 on costs: beat the placebos, but gross per entry stayed under round-trip cost; no strategy, G2 or ridge control
- lesson: First learned-score card. Not a power problem: a huge entry set, placebo bar below cost, right sign in every third. The combined score came closer to cost than the one-variable sorts it merges (H-0030, H-0069) but did not clear it, so combining sub-cost effects lifted the average without making it tradable. It faded from the earliest to the latest third (still right-signed), so the latest third sits furthest under cost (K-0060). The ridge baseline, the only test of whether nonlinearity pays, never ran: 'learned beats linear' is untested, not refuted.
- avoid: Do not refile the same six features with another learner, depth, leg fraction, estimator count or extra feature to push gross over cost: same events, new trials. Do not credit nonlinearity without the ridge control. Do not refile the entries as an attention or earnings-drift variant.
- open questions: The cost check prices each daily entry as a full round trip, but the book trades only net changes and names may persist in a leg; persistence was not reported, so the verdict may be harsher than a book would face. A slower, lower-turnover score argued above cost in advance is a different claim.
- related: H-0030, H-0069, H-0028, H-0031, H-0033, H-0064, H-0093

## H-0095 – Learned selection of drifting earnings reactions - LIQ-500 long-only cap-weighted core plus 5-day tilt into top-scored 8-K release reactions (LightGBM on release events)

- family: `post-earnings-announcement-drift` · mechanism: behavioral · instruments: LIQ-500 stocks: cap-weighted core plus 5-session tilt into reactions ranked by LightGBM
- outcome: rejected at G1: right sign, gross above cost, every third positive, but placebo percentile just under the bar (bar above cost)
- lesson: Near miss, 'cannot tell' rather than refuted: the placebo bar lay above round-trip cost (K-0034) and the placebo mean was small, so stock identity is not the explanation. The learned selection showed no visible gain over the plain positive-reaction cut: H-0033 cleared its bar with room, this set only reached its edge (different event sets). Gross per entry was a fraction of what the card itself said a margin over SPY needs, so a pass would likely still have died at the strategy gate (K-0064). The effect kept building toward ten sessions and was weakest in the latest third (K-0060). The ridge control never ran, so 'nonlinearity pays' is untested.
- avoid: Do not refile the same reaction features with another learner, tree depth, estimator count or entry quantile to lift the percentile: same events, new trials in a family that already carries H-0024, H-0028, H-0031, H-0033 and H-0034. Do not lengthen the hold because ten sessions looks larger: dev-selected.
- open questions: Untested: the ridge baseline on the same rows (does selection add anything beyond reaction size), a core-only control that splits the tilt from the cap-weighted proxy of SPY, and which feature carries the score. A different card would argue per-entry gross well above cost in advance, for example in less liquid names where drift may be larger.
- related: H-0033, H-0028, H-0031, H-0094, H-0024

## H-0096 – Release-window concentration of earnings information, learned - LIQ-500 dollar-neutral, LightGBM score with a predicted-8-K-window flag, trade only window entrants, hold 5 days

- family: `anomalies-at-earnings-news` · mechanism: behavioral · instruments: LIQ-500 stocks, dollar-neutral 5-session cohorts before the predicted release, LightGBM legs
- outcome: rejected at G1: wrong-signed average, below the placebo mean, negative in every third, gross below zero against cost
- lesson: A clear negative, not a power problem: thousands of events and a placebo bar below cost, so a tradable effect would have shown. The claim was a stronger slope of earnings-information and pre-release features inside the release window; the legs earned less than same-stock placebos in every third, and the longest horizon was worse. Inferred, not tested: window rows are a tiny share of the training rows, so the score probably ranks ordinary days (volatility, recent return) and the window flag may never be split on; legs were cut by percentile among all members, not among entrants. The literature-based gross forecast was far too high (K-0130). Date hit rate unmeasured; ridge never ran.
- avoid: Do not refile with another learner, depth, leg fraction or window offset, nor split the same features into separate sorts inside the predicted window: the date rule is shared with H-0023, H-0026, H-0032 and H-0093 and those trials count together. Do not add an ordinary-day control as a rescue.
- open questions: Whether the window flag matters is answerable by the descriptive control the card named (same score on non-window rows). A card that trains on window rows only, as H-0095 did for reactions, would be a different design but still counts in this family. The pre-release reversal alone (H-0064) passed once and then faded, so a plain sort on it is an already-tried claim.
- related: H-0093, H-0064, H-0094, H-0095, H-0032, H-0092, H-0097

## H-0097 – Filing-day earnings quality vs headline reaction, learned - LIQ-500 long-only weekly top fifth of a LightGBM score (accruals, cash, 8-K reaction, time since 10-Q), 5-day label

- family: `anomalies-at-earnings-news` · mechanism: behavioral · instruments: LIQ-500 US stocks: fresh 10-Q/10-K filers in the top or bottom fifth of a LightGBM score (accruals, cash, release reaction), weekly long-only book
- outcome: rejected at G1: inside the placebo cloud (percentile under the bar), gross under round-trip cost, latest third wrong-signed; strategy not run
- lesson: The learned interaction of filed cash quality with the release reaction added nothing visible over the plain accrual sort of H-0092. Entries beat same-stock placebos on average but stayed inside the cloud, gross covered only part of cost, and the effect was strong in the earliest third, small in the middle and wrong-signed in the latest: the decay kill condition the card itself pre-registered (K-0060). It was present from the first session and still building at ten sessions, then negative at a month: slow drift, not a filing-day jump. Ridge control and a long-leg-only reading never ran; the long-only book was not simulated.
- avoid: Do not refile accruals, cash profitability and release reaction with another learner, leaf count, top fraction or horizon: same filing events, new trials in a family that already holds H-0032, H-0092, H-0093 and H-0096. Do not read the early-era strength as support.
- open questions: Untested: the long leg alone (the event study marks both tails, the book was long-only), the ridge comparison, and filing events in less covered names. A new card should argue gross above cost for the latest years, not for the pooled sample.
- related: H-0092, H-0095, H-0096, H-0033, H-0093

## H-0098 – Learned calendar timing of beta - LIQ-500 long-only 5-day cohorts, LightGBM on beta, ivol, liquidity and month-turn / macro-release clocks

- family: `turn-of-month-flows` · mechanism: calendar · instruments: LIQ-500 US stocks, long-only daily five-session cohorts from a walk-forward LightGBM on beta, idiosyncratic volatility, liquidity and month-turn / macro-release clocks
- outcome: rejected at G1 on the mechanism test: entries into the top fifth earned about zero, far below same-stock placebos on shifted dates, only one third positive, gross nowhere near cost; strategy not run
- lesson: Learned calendar timing of beta is absent. Entries earned about nothing, below what the same entry sets earned on shifted dates, so any static beta, volatility and liquidity tilt paid more at other times than at the calendar positions the model chose. Only the earliest third was positive; the middle and latest were slightly negative, the month-turn fade of K-0038 again. Not a power problem: a very large event set, a narrow cloud and a bar far under cost. The card's declared check (cohort beta inside versus outside the windows) did not reach the gate, so whether the model used the calendar at all is unknown.
- avoid: No further month-turn or release-clock beta card on LIQ-500, learned or rule-based: this is another design on the same flow after H-0016 and H-0025, and the first with a same-universe placebo, which says the timing adds nothing. Do not add calendar features to a different stock-level score as a rescue.
- open questions: The month-turn market effect itself is not refuted (K-0024); only that a stock-level beta overlay collects it after publication in an equal-weight liquid book. A date-level effect belongs on index-level instruments or a small tilt on a cap-weighted core; futures are not loadable. The release-clock feature belongs to the macro-calendar claims already merged into variance-risk-premium-timing.
- related: H-0016, H-0025, H-0001, H-0042, H-0045, H-0099

## H-0099 – State-dependent liquidity provision, learned - LIQ-200 long-only, weekly top fifth of a LightGBM 5-day score on residual reversal, idiosyncratic vol and beta, switched by VIX and market-drawdown state

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: LIQ-200 US stocks, weekly long-only top fifth of a walk-forward LightGBM score on residual reversal, idiosyncratic volatility and beta, with VIX and market-drawdown state as date-level inputs
- outcome: rejected at G1: entries earned the same as placebos (percentile near the middle), gross a small fraction of cost, bar below cost; strategy not run
- lesson: State-dependent reversal in the most liquid stocks is not visible. Entries earned the same as placebos on shifted dates and gross was a small fraction of cost; the bar lay below cost, so a tradable effect would have shown: a real negative for a taker, not a power problem. The earliest third was wrong-signed, later thirds only slightly positive, and the ten-session average was larger than the five-session one, the slow shape. Neither the state channel nor the ridge control was reported, so whether the model used VIX or drawdown is unknown. G1 priced the round trip well above the card's tier estimate (cause not read).
- avoid: No further learned reversal score on liquid US stocks with a new state variable (VIX, drawdown, dispersion) or a cheaper tier: gross is far under cost even where cost is lowest. Do not refile it as stress liquidity provision or Nagel-type reversal.
- open questions: The by-state split of entries (stressed versus calm weeks) was promised and not reported; it alone would say whether the state channel exists. Maker-style execution is the only untested route to the cost, and the lab does not model it for stocks.
- related: H-0094, H-0030, H-0081, H-0064, H-0098

## H-0100 – Overnight gap vs intraday follow-through in earnings releases, learned - LIQ-500 long-only core plus 5-day tilt into top LightGBM-scored 8-K releases; mechanism test = gbm-only vs ridge-only picks

- family: `post-earnings-announcement-drift` · mechanism: behavioral · instruments: LIQ-500 stocks on 8-K release sessions: gbm-only top picks long, ridge-only top picks short; book would be a cap-weighted core plus a tilt
- outcome: rejected at G1: gbm-only picks beat ridge-only on average, percentile just under the bar, gross under cost, bar below cost; strategy not run
- lesson: The first ridge control that actually ran, as the event itself. Nonlinear picks beat linear picks on average, but not reliably and not by enough for cost; the bar lay below cost, so not a pure power problem. The sign mixes both sides, raw against unmarked peers (K-0074), with no by-side report. The earliest third had the fewest events and was wrong-signed; the later thirds were positive, unlike the usual fade (K-0060). The effect grew toward ten sessions: slow drift. The Scout forecast a far wider placebo cloud than G1 measured.
- avoid: Do not refile with another learner, leaf count, entry quantile or extra gap or volume feature to lift the percentile: same release events, new trials in a family already carrying H-0024, H-0028, H-0031, H-0033, H-0034 and H-0095. Do not claim that nonlinearity pays from this near miss.
- open questions: The card's own arithmetic says a small sleeve on a cap-weighted core cannot move the Sharpe margin, so that vehicle is wrong for a small conditional refinement. The overnight/intraday split was never compared with the plain total reaction, which already passes (H-0033). Less covered names would need gross argued above cost beforehand.
- related: H-0095, H-0096, H-0033, H-0028, H-0094

## H-0101 – Distraction-conditioned earnings-reaction drift, learned - LIQ-500 long-only 5-day slots in 8-K reactions ranked by LightGBM on reaction x market-wide release load

- family: `post-earnings-announcement-drift` · mechanism: behavioral · instruments: LIQ-500 US stocks on 8-K earnings-release sessions, long-only five-session slots ranked by LightGBM
- outcome: rejected at G1 on the mechanism test: entries earned about what the same stocks earn on shifted dates (placebo percentile far below the bar), gross under round-trip cost; strategy not run
- lesson: The attention channel (release load, end-of-week) added nothing visible to reaction drift. Entries earned about the same as same-stock placebos on shifted dates, so the score picked stocks, not moments, and gross stayed under round-trip cost. The first third of dev had no scored entries (load rank and walk-forward need history), the middle was near zero and the latest carried the gain: no early-era decay, but no every-third pass either. The ridge control and a load/Friday split of entries never reached the gate, so whether the model used the attention inputs is unknown.
- avoid: Do not refile with another learner, depth, top fraction or attention proxy (earnings-day crowding, weekday, holiday) on the same release events: this card brought the new information source K-0136 asked for and still sat at the placebo level. Do not add a core to rescue it.
- open questions: Untested: the interaction itself, via a gbm-versus-ridge disagreement event (H-0100 design) or a split of entries by high-load and Friday sessions; and release-reaction drift in less covered names, with gross argued above cost in advance. The plain positive-reaction cut (H-0033) remains the only form of this drift that cleared the bar with room.
- related: H-0033, H-0095, H-0100, H-0098, H-0099, H-0094

## H-0102 – Sophistication-conditioned earnings-reaction drift, learned - LIQ-500 long-only 5-day slots in 8-K reactions ranked by LightGBM on reaction x 13F ownership x idio vol

- family: `post-earnings-announcement-drift` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), long-only five-session slots in release reactions ranked by a gbm on reaction, 13F ownership and volatility, 2012 to 2020
- outcome: rejected at G1 on the mechanism test: entries earned less than same-stock placebos and gross was a fraction of round-trip cost; strategy not run
- lesson: Adding who holds the stock (13F ownership) and arbitrage risk did not make release-reaction drift selectable. Top-fifth entries earned less than the same stocks on shifted dates, so the model picked stocks, not timing, and gross was a fraction of round-trip cost. The effect grew with horizon, the slow style-drift shape the card named as a kill. The 13F start left the first third nearly empty, the middle negative and the last positive: two blocks that disagree. The ridge and ownership-tilt checks had no channel, so we cannot tell whether the model used the sophistication channel.
- avoid: Do not add one more conditioner (ownership, coverage, size, insider holdings) to the same release-reaction rows with the same gbm: five learned cards in this family (H-0095, H-0100, H-0101, H-0102, H-0104) have now died on the mechanism test. Do not retune top or n_estimators.
- open questions: Plain positive-reaction drift (H-0033) is still the only form near a pass. A ridge or two-cell ownership contrast was never reported, so a linear version of the sophistication claim is untested, but it would count as another trial in this family. Less-covered stocks are not loadable.
- related: H-0033, H-0095, H-0100, H-0101, H-0104, H-0094

## H-0103 – Metaorder footprint, learned path shape - LIQ-300 dollar-neutral weekly, TCN on 10-day intraday/overnight/volume paths; mechanism = TCN-only vs ridge picks

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: US liquid stocks (LIQ-300), high-volatility half, weekly dollar-neutral, TCN on ten-day price and volume paths, 2002 to 2020
- outcome: rejected at G1 on the mechanism test: picks only the network made were wrong-signed and below the placebo cloud; strategy not run
- lesson: The network's own picks, those a ridge on the same features did not make, did worse than the same stocks on shifted dates: wrong-signed in every third and about zero at one session. Not a power problem: very many events, a narrow cloud, a bar under cost. So the order of intraday moves and volume over ten days added no usable information about running versus finished orders, and the extra picks look like noise or overfit. The sequence model ran without trouble, so this is about the idea. Ridge performance alone was never reported, so whether plain reversal exists in this half is unknown.
- avoid: Do not file another sequence or path-shape model on daily price and volume bars of liquid stocks to infer institutional orders; daily bars cannot show metaorders. Do not trade the mirror: its sign is dev-selected. Do not vary seq_len or top.
- open questions: Metaorder footprints need intraday or order-flow data, which is not loadable. Before any further learned reversal card, the plain linear reversal in the high-volatility half should be reported as its own baseline.
- related: H-0007, H-0030, H-0094, H-0099, H-0100

## H-0104 – Event-time decay of earnings-reaction drift, learned - LIQ-500 long-only weekly top fifth of a LightGBM 5-day score; mechanism = gbm-only vs ridge entries

- family: `post-earnings-announcement-drift` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), long-only weekly top fifth of a gbm score on event-time features of the latest earnings reaction, 2004 to 2020
- outcome: rejected at G1 on the mechanism test: gbm-only entries were below same-stock placebos, gross a small fraction of cost; strategy not run
- lesson: Event-time nonlinearity added nothing visible. Entries made only by the gbm (not by a ridge on the same features) earned less than the same stocks on shifted dates, were negative in the middle third, and the effect grew with horizon instead of fading after the first sessions, the opposite of the predicted decay. Gross was a small fraction of cost and the placebo bar sat about at cost, so not a power problem. With H-0100 the gbm-versus-ridge test says twice that learned reaction drift is no better than the plain rule of H-0033. Weekly scoring also kept many non-fresh names in the top fifth.
- avoid: Do not file another learned score on earnings-reaction features (event time, run-up, previous reaction, ownership, load, gap split) in LIQ-500. Do not retune top, num_leaves or the refit schedule on these rows.
- open questions: Untested: the plain reaction rule held longer than a week (the effect built to ten sessions), argued from the slow build and not tuned; and less-covered stocks, which are not loadable. The equal-weight warm-up years never mattered because no strategy was run.
- related: H-0033, H-0034, H-0095, H-0100, H-0101, H-0102

## H-0105 – Overnight news without a filing, drift or fade, learned - LIQ-500 market-neutral 5-day slots on peer-residual overnight gaps with no 8-K, LightGBM side; mechanism = gbm-vs-ridge disagreement

- family: `post-earnings-announcement-drift` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), market-neutral five-day slots on overnight gaps with no 8-K, side from a gbm, 8-K data from 2004
- outcome: rejected at G1 on the mechanism test: where gbm and ridge disagreed, the gbm's side was wrong-signed and below the placebo mean; strategy not run
- lesson: Where the gbm and the ridge control disagreed, following the gbm's side lost: wrong-signed from the first session and not growing with horizon, so the call was wrong at the next open, not a slow drift. Many events, a narrow cloud, a bar about at cost: not a power problem. Intraday confirmation, volume, coverage and time since the release did not separate continuing from fading gaps better than linear main effects. The first third of the default period has no 8-K data, so only two blocks could count and both were negative. The ridge side is the mirror, chosen on dev and small next to cost: not a lead.
- avoid: Do not refile overnight-gap drift or fade with another gap threshold, learner, hold or conditioner, and do not trade the ridge side. A card that excludes earnings windows and filings still sits in this family on purpose, so its trials count with H-0034.
- open questions: Untested: gaps classified by actual news source (press-release timestamps, analyst actions), which are not loadable. A card on 8-K flags should set its data period at the dataset start so that no block is empty.
- related: H-0030, H-0034, H-0069, H-0094, H-0100

## H-0106 – ETF-arbitrage flow pressure in S&P 500 stocks, learned - dollar-neutral 5-day cohorts, LightGBM on sector-ETF push x ETF volume x own news

- family: `short-term-reversal` · mechanism: flow_structural · instruments: S&P 500 members, dollar-neutral daily cohorts held a week, LightGBM score on sector-ETF push and ETF volume state; sector SPDRs and SPY as signal only, 2004 to 2020
- outcome: mechanism test passed; rejected at G1 on the strategy: net Sharpe far below T-bills, bound below zero, gross about cash
- lesson: The mechanism passed, the book lost. New leg entries on sector-ETF flow days beat time-shifted placebos (placebo mean near zero), covered round-trip cost, peaked near the week and faded by the longest horizon, and the latest third stayed positive: a reversal, not slow drift. But flow-day entries are a small slice of a book that trades every day. Before costs the whole book earned about cash: the long leg gained a little, the short leg lost, costs finished it. A rare-state mechanism cannot carry a daily all-names book. Not shown: that the learner or the flow state matters, because the ridge, ordinary-sector-day control, side split and feature importance never reached the gate.
- avoid: Do not retune top fraction, tree count or hold: the grid reuses the same flow days, and the card itself predicted the book death. Do not run a daily all-names book for an effect on rare stress days. Do not read the pass as proof of ETF arbitrage.
- open questions: Trade only flow-day entries as a tilt on an always-invested core, with the expected annual gain stated (K-0027). Or an event study with the missing controls: large sector moves at normal volume, side split, gbm versus ridge (K-0142).
- related: H-0094, H-0099, H-0030, H-0075, H-0013, H-0066

## H-0107 – Wrapper-specific ETF flow-day reversal, learned - S&P 500 core plus 5-day tilt into no-news stocks pushed down by a SPY-residual sector/industry ETF flow day (LightGBM)

- family: `short-term-reversal` · mechanism: flow_structural · instruments: S&P 500 stocks pushed down on a sector or industry ETF flow day; long-only, never simulated
- outcome: rejected at G1 on the mechanism test: average inside the placebo cloud, gross about half of round-trip cost
- lesson: With the push made residual to SPY and own-filing days removed, the flow-day reversal was not visible: slightly positive at five sessions, negative at one and three, about zero at ten, so no concession that reverts within the week. Next to H-0106, whose pass sat on mostly market-wide sector moves, the lean (not a proof) is that it was generic stress rebound (K-0084), not wrapper flow. Thirds disagreed in sign, the middle one negative. The placebo bar lay above cost, so a small real effect could not be resolved, but the point estimate was far from tradable. The ridge control never ran.
- avoid: Do not retune flow_sigma, tree count, the assignment correlation floor or the hold on the same wrapper flow days: same events, new trials. Do not file sector or industry ETF flow days under a new story (basket arbitrage, ETF ownership volatility) without a control that separates wrapper-specific flow from market stress.
- open questions: H-0106 and H-0107 together leave the stress-rebound reading standing. Untested: large wrapper moves at normal volume as a control, a side split (up-pushes against down-pushes), and whether the model beat a linear rule. A different card would need ETF ownership share or creation-redemption data, which are not loadable.
- related: H-0106, H-0094, H-0099, H-0075, H-0030

## H-0108 – Value-anchored rebound vs value-trap continuation after extreme non-earnings drops, learned - LIQ-500 neutral within the tail, LightGBM, 5-day cohorts

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: LIQ-500 stocks in the extreme tail of non-earnings five-day drops, long/short within the tail
- outcome: rejected at G1: positive but no better than same-stock placebos, gross a fraction of cost
- lesson: A fundamental anchor (earnings yield, book value, profitability) did not make the extreme non-earnings dropper tail tradable. The model-marked spread was positive but no better than the same stocks on shifted dates, and gross covered only a fraction of the round trip. Events were plentiful; the placebo bar sat only slightly above cost, so a tiny effect stays unresolved. The profile was flat from the first session to ten (not slow value drift); the latest third was negative, the card's own decay kill condition. Ridge control and by-side split never reached the gate, so use of the ROE interaction is untested.
- avoid: Another valuation, quality or profitability conditioner on the tail of recent droppers in LIQ-500, or a different tail size, hold or leg size on the same events: same candidates, counted in short-term-reversal. Do not read the positive point estimate as support (K-0025).
- open questions: Whether the gbm used the value-times-profitability interaction at all is unknown: a card that claims an interaction needs the ridge comparison and the by-side split (long rebounders against short continuers) reported at the gate, as in the K-0142 design. Names outside LIQ-500 are not loadable.
- related: H-0094, H-0099, H-0103, H-0030, H-0107

## H-0109 – Disagreement resolution at earnings releases (Miller overpricing), learned - LIQ-500 long/short 5-day slots: short predicted-release entrants a LightGBM ranks overpriced, long those it ranks clean

- family: `earnings-announcement-premium` · mechanism: behavioral · instruments: LIQ-500 stocks entering the week before a predicted earnings release, long/short on a model score
- outcome: rejected at G1: wrong-signed, below the placebo mean, one of three thirds positive
- lesson: No Miller overpricing visible at predicted earnings releases in LIQ-500: entrants the model ranked overpriced did not underperform those ranked clean. The average was wrong-signed and below same-stock placebos, only one third of dev had the predicted sign, and the placebo bar lay below cost, so this is not a power problem. Shorting large liquid names is cheap (the card's own likeliest death) and volatility, turnover and dollar-volume rank may be poor stand-ins for a binding constraint. The overpriced set also carried higher beta (K-0074). Ridge baseline and date hit rate were not reported.
- avoid: Another disagreement or short-constraint sort on predicted-release entrants in LIQ-500 (volatility, turnover, run-up, liquidity), or another tail size, leaf count or hold on the same entrants: the predicted-date rule is shared with H-0023, H-0026, H-0032 and H-0096, and those trials count together. Do not trade the mirror: its sign is dev-selected.
- open questions: A real constraint measure (borrow cost, short interest, ownership) is not loadable; 13F ownership starts too late for a full dev period (K-0145). Less covered stocks, where shorting is dearer, are untested. The ridge comparison would say whether the corner conjunction adds anything over a linear sort.
- related: H-0023, H-0096, H-0064, H-0082, H-0068

## H-0110 – Capital-gains holding-period clock, learned - LIQ-500 market-neutral weekly: LightGBM scores stocks near the one-year tax anniversary of a stock-specific volume spike on gain x clock, hold 5 days

- family: `capital-gains-tax-timing` · mechanism: flow_structural · instruments: LIQ-500 stocks at the one-year anniversary of a volume spike: gainers short, losers long
- outcome: rejected at G1: wrong-signed, equal to the placebo mean, thirds alternating in sign
- lesson: The tax-clock event itself showed nothing: stocks crossing the one-year anniversary of a stock-specific volume spike (appreciated marked short, depreciated long) did no better than the same stocks on shifted dates. The average was wrong-signed, thirds alternated in sign and the first sessions were flat. Longer horizons turned negative and grew, the shape of twelve-month momentum, which works against the claim. The rule, not the gbm, was tested, so the learner is not to blame. Large-cap spike-day volume is mostly institutional, and a spike day is a weak proxy for a shared cost basis, so absent mechanism and poor proxy are not separated.
- avoid: Another holding-period or anniversary clock anchored on volume spikes in LIQ-500 (different spike multiple, window width, leg size), or a retry of the learned layer on the same crossing events. Do not read the negative long-horizon drift as a lead: it looks like momentum and its sign is dev-selected.
- open questions: A tax clock needs a purchase date that is really shared by many taxable holders, such as an IPO or a spin-off date (Reese's setting); neither is loadable with dates in LIQ-500. The placebo bar lay above cost on a thin event set, so a small effect is unresolved, not excluded.
- related: H-0091, H-0009, H-0068

## H-0111 – Realized-skewness lottery premium, learned - LIQ-500 dollar-neutral weekly, LightGBM on half-day realized skewness, volatility, overnight variance share, reversal state and release flag, hold 5 days

- family: `skewness-lottery-preference` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), weekly dollar-neutral, LightGBM on half-day realized skewness and volatility
- outcome: rejected at G1: tail entries were no better than same-stock placebos and gross was a fraction of cost; strategy not run
- lesson: Entries into the learned score's tails averaged slightly positive but no better than the same stocks on shifted dates, and gross was a small fraction of round-trip cost. The placebo bar lay below cost, so a tradable effect would have shown: not a power problem. The first third of dev was wrong-signed, the middle carried the average, the latest was barely positive. Nothing in the first sessions, more only at ten: slow-drift shape, not a weekly give-back of lottery demand. Half-day returns from the overnight/intraday split are a coarse stand-in for intraday-measured skewness. Ridge control and feature importance never ran, so whether the model used skew at all is unknown.
- avoid: Another return-distribution shape sort (skewness, kurtosis, max-return, coskewness) on LIQ-500 with a one-week hold, or another tail size, tree count or conditioner on the same entries: same stocks, same cost wall, counted in this family. Do not read the positive point estimate as support (K-0025) or trade the longer-horizon profile, which is dev-selected.
- open questions: Untested: skewness from true intraday bars (not loadable), less covered stocks, and a plain linear skew sort or ridge control to show whether the learner matters. A slow low-turnover version has a low prior (K-0111) unless gross is argued clearly above cost and the first-third sign is a stated kill condition.
- related: H-0094, H-0108, H-0036, H-0069, H-0007, H-0103

## H-0112 – Index-basket pressure in low-turnover S&P 500 members, learned - dollar-neutral 5-day cohorts after market-wide flow days, LightGBM on own move x inverse turnover

- family: `short-term-reversal` · mechanism: flow_structural · instruments: S&P 500 members, dollar-neutral five-session cohorts after market-wide flow days, entries only where a gbm score and a ridge score disagree, 2001-2020 data
- outcome: rejected at G1 on the mechanism test: gbm-only picks were no better than same-stock placebos and gross was a sliver of cost
- lesson: Inverse turnover on market-wide flow days adds no timing information: with the ridge as control inside the event definition, the gbm-only picks did not beat placebos. The first sessions were slightly negative, the earliest third positive and the latest negative, gross was a tiny fraction of cost, and the placebo bar lay well under cost, so this is a real negative, not a power problem. It answers K-0148: the H-0106 pass was most likely generic stress rebound (K-0084), not index-basket pressure concentrated in low-turnover members. Event count and flow-day count matched the card's forecast; only the gross was far below even its pessimistic case.
- avoid: Do not refile flow-day reversal with another basket-intensity proxy (ETF ownership, weight over volume, creation activity) or with other flow_sigma, top or tree count: same flow days, new trials. Do not cite H-0106 as evidence of basket flow.
- open questions: Untested: a side split (up-flow days against down-flow days), a beta-matched control for the legs (K-0074), and ordinary days with the same rule. ETF creation and redemption or ownership data would be needed for a genuinely new card and are not loadable.
- related: H-0106, H-0107, H-0094, H-0103

## H-0113 – Quarterly index share-update pressure, learned - S&P 500 core switched for 5 sessions before each quarterly rebalance into top LightGBM-scored pending share changes

- family: `index-inclusion-price-pressure` · mechanism: flow_structural · instruments: S&P 500 members, long-only, a cap-weighted core with a short learned window before each quarterly share update
- outcome: rejected at G3 on the deflated Sharpe, but the margin over the benchmark that carried it through G1 to G3 was a data artefact in the core, not a signal
- lesson: The core was built as shares times the unadjusted close, but the stored share counts are split-adjusted to the end of the data and the close is not. Names that split later, the later winners, were overweighted, so the weights carried future information. With a split-consistent core the book is indistinguishable from the benchmark, and the model window adds nothing measurable over the core alone. The earlier reading of a margin too large for a small window was right, and the cause was the core. The look-ahead test cannot see this: the share counts sit in the dataset as stored.
- avoid: Do not build market cap as shares times the unadjusted close, and do not read a margin over the benchmark from a rebuilt index core as signal. A long-only card that rebuilds an index needs a core-only control, and a core that tracks the benchmark within noise.
- open questions: The event claim itself (share-update pressure before the rebalance) was never tested on its own with a correct core: the event study was early-loaded and a kill condition was already met.
- related: H-0033

## H-0114 – Delayed stock response to oil-specific news, learned - LIQ-500 dollar-neutral weekly in oil-shock weeks, LightGBM on oil exposure x two-week oil shock, hold 5 days

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: LIQ-500 stocks, weekly dollar-neutral five-day book in oil-shock weeks, LightGBM on each stock's estimated oil exposure and the two-week oil-specific WTI move, 1998-2020
- outcome: mechanism test passed; rejected at G1 on the strategy: net Sharpe above T-bills with a reliable bound, but under the absolute floor (gross Sharpe also under it); the registry code names only the floor
- lesson: The stock-level form passed where H-0056's aggregate form was wrong-signed: after large oil-specific moves the oil-exposed tails beat same-stock placebos, gross covered cost, and the response peaked within days and faded by a month. But it was positive in the first two thirds and wrong-signed in the latest third (a declared kill), and the book was invested about a quarter of the time with a long leg that earned and a short leg that lost (beta or sector tilt, K-0074). Few independent oil episodes sit behind thousands of events. The ridge baseline the card named never ran, so the gbm's contribution is unknown. Forecasts of events and gross were in range.
- avoid: Do not retune top, n_estimators or the shock threshold, and do not flip the sign for the latest third: a dev-selected mirror. Do not file oil exposure on SPY and IEF again (H-0056). Do not read the pooled pass as tradable while the latest third is wrong-signed.
- open questions: Is the latest third a few oil-collapse episodes (2014-2016, 2020) or the effect gone? An episode split, a side split (oil up against oil down), beta-matched legs and the ridge control would tell. A long-only tilt on an always-invested core avoids the losing short leg but not the decay.
- related: H-0056, H-0066, H-0013, H-0047

## H-0115 – Linear liquidity-provision baseline in volatile large caps, learned - LIQ-300 high-volatility half, weekly dollar-neutral, ridge on 10-day intraday/overnight/volume summaries, hold 5 days

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: high-volatility half of LIQ-300, weekly dollar-neutral five-day book, ridge on recent intraday, overnight, prior-week and volume summaries, 2002-2020
- outcome: mechanism test passed clearly; rejected at G1 on the strategy: bootstrap bound and excess over T-bills passed, only the absolute Sharpe floor failed after costs (gross Sharpe cleared it)
- lesson: The cleanest short-horizon reversal found in liquid stocks, with the plainest model. Entries beat same-stock placebos with a wide margin and a bar under cost, gross covered round-trip cost with room, the sign held in every third with no fade, and the effect built over the first days and eased by ten sessions, the shape of a concession. Learned nonlinear versions on similar information (H-0094, H-0103, H-0112) found nothing or went wrong-signed, so nonlinearity hurt here. The book missed only the floor: weekly rebuilding of both legs cost a lot and the short leg lost money, so part of the pooled effect may be the volatile half's market exposure (K-0074). Forecast was too pessimistic.
- avoid: Do not retune alpha or top, or swap the ridge for a gbm or TCN on the same features: three learned versions gave no gain over linear. Do not read the mechanism pass as a strategy: net of taker cost the book is below the floor.
- open questions: A different card could cut turnover (leg persistence or rank buffers argued from the build over the week), use beta-neutral legs, or take the long side only as a tilt on an always-invested core (K-0064 limits apply). Whether the concession grows with volatility (volatile half against the calm half as control) and a by-side split are unreported. Maker execution is not modelled for stocks.
- related: H-0103, H-0094, H-0099, H-0007, H-0030, H-0112

## H-0116 – Delayed stock response to rate, dollar and credit news, learned - LIQ-500 beta-neutral weekly in macro-shock weeks, LightGBM on estimated factor exposure x factor-specific shock, hold 5 days

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: LIQ-500 stocks, weekly beta-neutral book in rate, dollar and credit shock weeks, LightGBM
- outcome: rejected at G1 on the mechanism test: slightly negative abnormal return, mid placebo cloud, below cost
- lesson: The oil diffusion of H-0114 did not generalise to rate, dollar and credit news. Model-leg entries whose implied macro move agreed in sign earned a slightly negative abnormal return over the week, mid-cloud against same-stock placebos and below zero after cost; only the earliest third was positive, the latest was worst. Many events, so the sign is informative. Other horizons were barely positive, with no diffusion shape. Inferred, untested: macro investors price these moves fast in futures, and exposures from a year of daily regressions are noisy, unlike oil's direct link. The ridge control never ran.
- avoid: Another macro price on the same exposure-times-shock build without a direct link like oil's; retuning shock_z or top; flipping the sign. Family trials count together.
- open questions: Per-factor split and the ridge control were not reported. An explicit economic mapping (banks and rates, exporters and dollar) instead of a statistical beta is untested.
- related: H-0114, H-0056, H-0075, H-0013, H-0066, H-0047

## H-0117 – Buffered beta-neutral book on the linear liquidity-provision score - LIQ-300 high-volatility half, weekly, ridge 5-day score, enter top/bottom 15 %, exit past 40 %

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: volatile half of LIQ-300 stocks, weekly buffered beta-neutral book on a ridge reversal score
- outcome: rejected at G1 on the mechanism test: new entries stayed under the placebo bar and under round-trip cost; book not run
- lesson: The card meant to keep the H-0115 score and change only the book, but the features were rebuilt from the lesson text and the event set was limited to new leg entries. Those entries did not clear the placebo bar, gross per entry stayed under round-trip cost, and a large share of the average was earned by the same stocks on shifted dates. The latest third was much weaker, and the effect kept growing toward ten sessions instead of building and easing. The H-0115 concession did not reproduce in this form. The buffer and beta-neutral sizing, the card's real change, were never tested: only the book sees them and the gate stopped at the event study.
- avoid: Do not refile the same ridge score with other entry or exit fractions, alpha or a sizing rule to move the percentile: the grid points on the same entries count as trials in a family that is already large. Do not call a re-specified score a reproduction of H-0115. A buffer cuts turnover, not the cost per entry that the event check prices.
- open questions: Is the H-0115 pass itself noise or tied to its exact inputs? Only a run of its exact spec on entry events would tell. Untested: volatile half against the calm half as control, a long and short side split, a beta-matched abnormal return, a long-only tilt on an always-invested core, and a hold longer than a week argued from the slow build, not tuned.
- related: H-0115, H-0103, H-0094, H-0099, H-0112, H-0007, H-0030

## H-0118 – Tax-deadline loss-selling pressure and release, learned - LIQ-500 market-neutral weekly 5-day cohorts inside the October and December tax windows, LightGBM on loss state x deadline clock

- family: `capital-gains-tax-timing` · mechanism: flow_structural · instruments: LIQ-500 stocks, weekly market-neutral cohorts in the October and December tax windows, LightGBM on loss state and deadline clocks, 1998-2020
- outcome: rejected at G1 on the mechanism test: gross just covered cost, but the placebo percentile was just under the bar; strategy not run
- lesson: A near miss that cannot settle the question. Entries beat same-stock placebos on the point estimate, placebo mean near zero, gross just above round-trip cost, but under the percentile bar, and the bar lay above cost, so a small real effect could miss it (K-0034). The thirds ran against the usual decay (K-0060): earliest wrong-signed, later two positive. The horizon shape (negative at one session, largest at the longest) fits slow drift more than a release near the deadline. No pressure-versus-release split, deadline split or clock importance reached the gate, so 'no tax effect' and 'the model never used the clock' stay unseparated. Book never run.
- avoid: Do not retune leg, n_estimators or the window length, or add the deadline clocks to another stock score as a rescue: same events, new trials in capital-gains-tax-timing. Do not flip the sign of the early third or read the near miss as a pass.
- open questions: A pressure-versus-release and October-versus-December split plus the importance of the two clocks would show whether the model used the deadline; the ridge control was never run (K-0135). Only in-window weeks are traded, so any book is part-time and would need to be a tilt on an always-invested core (K-0027). The clock_to count was a weekday approximation, minor.
- related: H-0110, H-0091, H-0098, H-0099, H-0065

## H-0119 – Delayed stock response to non-oil commodity news (gold, gas, grains, metals), learned - LIQ-500 neutral 5-day legs in shock weeks, LightGBM on implied move x exposure

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: LIQ-500 stocks, neutral weekly legs in non-oil commodity shock weeks (gold, gas, grains, metals), LightGBM, 2007-2020
- outcome: rejected at G1 on the mechanism test: about zero, below the same-stock placebo mean, gross a small fraction of cost; strategy not run
- lesson: Entries in non-oil commodity shock weeks earned about zero, below the mean of same-stock placebos, gross a small fraction of round-trip cost, one-session horizon negative, thirds mixed in sign. Event and date counts were ample, so the sign is informative, not a power problem. With H-0116 (rates, dollar, credit) this build has now failed on every input except oil, including gold, gas, grains and base metals with direct producer and user links; the H-0114 pass is not a general property of direct links, and may be oil-specific or episodic. Not separated: per-commodity results, the ridge control, and how noisy fund-based shock proxies are.
- avoid: Another commodity, currency or macro price on the exposure-times-shock build, other shock_z or top values, or a commodity subset filed after seeing which one carried it. Family trials count together, and the family name now hides non-oil cards.
- open questions: A single stock group with an unmistakable link and a clean shock series (fertilizer producers on grain prices, utilities on a spot gas price) would be a different test from a model over five hundred stocks, but the prior is low after three nulls in four family trials. The ridge and per-commodity splits would show whether anything was there.
- related: H-0114, H-0116, H-0056, H-0075, H-0013, H-0066

## H-0120 – Session origin of coin-specific moves, learned - Binance top-20 perps dollar-neutral, LightGBM on Asia/Europe/US-session BTC-residual returns and US volume share, 5-day cohorts

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: Binance top-20 perps, dollar-neutral five-day cohorts, LightGBM on Asia/Europe/US-session residual returns, 2020-2022
- outcome: rejected at G1 on the mechanism test: right-signed but under the placebo bar, gross about half of cost, first third had no events
- lesson: Cannot tell. The average was right-signed at every horizon but a fraction of round-trip cost, and the placebo cloud was very wide (a few hundred events on about a hundred dates, volatile coins), so its bar lay several times above cost: little power for a small effect. The first third had no events (model warm-up), the middle third was wrong-signed, the latest positive: one boom-and-bust cycle (K-0006). The effect kept growing to ten sessions, a continuation shape, not a session-specific reversal. No ridge control or session split reached the gate, so whether the session origin of a move matters is untested.
- avoid: Do not retune top, n_estimators or the session cut-offs, or add session features to another crypto sort as a rescue: short-term-reversal trials count together. Do not read the positive latest third as support; it is one regime and dev-selected.
- open questions: The hourly session decomposition is an information source no other card used. A version with far more events (more coins, daily cohorts) or a plain ridge on the three session returns as baseline would give power. Hourly features cover only coins liquid at download time (survivorship), and perps without a spot key are unscored.
- related: H-0081, H-0039, H-0049, H-0071, H-0035, H-0006

## H-0121 – Hedging vs informed volume moves, learned - LIQ-500 dollar-neutral weekly, LightGBM on non-earnings 5-day volume moves x information-asymmetry markers, hold 5 days

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: US liquid stocks (LIQ-500), weekly dollar-neutral gbm score on non-earnings volume moves; only continuation calls marked
- outcome: rejected at G1: continuation calls earned about the placebo level, gross a small fraction of cost, thirds disagreed in sign; no strategy or ridge control
- lesson: No sign that the model found a regime where informed volume moves continue in liquid US stocks. The event set was far smaller than the card forecast, which fits (inferred) a model that almost always called reversal and rarely continuation. Those few calls averaged about zero, below the placebo mean, with no consistent sign across horizons. The first third was clearly wrong-signed and the latest clearly right-signed, the reverse of the usual decay, so the pooled zero hides unstable thirds. The placebo bar lay above cost, so only a large effect could have shown, but the observed gross was too small to matter. The registry shows only the percentile code; the cost check failed too.
- avoid: No refile with another asymmetry marker (coverage, short interest, insiders, ownership) or other tree size or top fraction. Do not forecast a model-selected event count from condition arithmetic.
- open questions: Untested: the ridge control and the low-versus-high asymmetry split of the calls (named in the card, not reported); a plain event study without a learner, splitting non-earnings volume moves by R&D intensity, both directions marked.
- related: H-0094, H-0108, H-0030, H-0115, H-0099, H-0111

## H-0122 – Round-number support and resistance, learned - LIQ-500 dollar-neutral daily, LightGBM on the unadjusted close's place on the dollar grid, 1-day hold; mechanism = gbm-only vs ridge picks

- family: `round-number-order-clustering` · mechanism: behavioral · instruments: LIQ-500 US stocks, daily dollar-neutral, gbm on the close's place on the dollar grid
- outcome: rejected at G1: gbm-only picks beat peers slightly, but the placebo percentile was under the bar and gross was far below cost
- lesson: Real but sub-cost and fading. The gbm-only picks beat peers on average on a very large event set, but a sizeable share of that was earned by the same stocks on shifted dates, the percentile stayed under the bar and gross per entry was a small fraction of the round trip. The placebo bar lay well below cost, so this is not a power problem: no tradable next-session grid effect for a taker. It was strongest in the earliest third and weakest in the latest (K-0060) and larger at five sessions than at one, the shape of slow drift. Whether the model used the grid, and whether it beat the ridge, were not reported.
- avoid: Do not retune top or n_estimators, or add price-level variants on the same events: new trials. Do not move to a longer hold because it looks larger: a grid position read at the close goes stale.
- open questions: Low-priced, less liquid names (not loadable) and resting-order entries are untested. Grid concentration and the gbm-versus-ridge average never reached the output (K-0135).
- related: H-0011, H-0030, H-0094, H-0121

## H-0123 – Macro-cleaned liquidity concession, learned - LIQ-500 beta-neutral weekly, ridge on 5-day returns split into a cross-asset ETF part and a residual, hold 5 days

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: LIQ-500 US stocks, weekly beta-neutral, ridge on macro-cleaned five-day returns
- outcome: rejected at G1: entries earned about the same as same-stock placebos and gross was a tiny fraction of cost
- lesson: The macro-cleaning claim is not supported. New leg entries of the ridge score earned no more than same-stock placebos on a large event set; gross per entry was a tiny fraction of the round trip, below even the card's pessimistic case, and the placebo bar lay below cost, so a tradable effect would have shown. The shape was a small gain in the first sessions, gone by five and negative by ten, with the thirds disagreeing in sign: neither the quick concession nor the slow build the card described. Ridge weights and the plain SPY-only control were not reported, so the split itself is untested.
- avoid: No further weekly LIQ-500 reversal score that only changes the cleaning (macro, sector, SPY, industry residuals, beta windows): same sort, many trials already. Do not follow the early positive sessions.
- open questions: H-0115 (volatile half) did not repeat in H-0117 or here; a new card needs its exact spec and a volatile-versus-calm control.
- related: H-0115, H-0117, H-0114, H-0116, H-0119, H-0099, H-0094

## H-0124 – US-stress switch for crypto short-term momentum, learned - top-20 Binance perps dollar-neutral 5-day cohorts, LightGBM on coin momentum x VIX and BTC-trend state

- family: `short-term-momentum` · mechanism: cross_asset_information · instruments: top twenty Binance perps, dollar-neutral, gbm on momentum plus VIX and BTC state
- outcome: rejected at G1 on the event count: no events at G0 or G1, so nothing about the idea was measured
- lesson: Untested, not refuted: the mechanism test saw no events at all, so there is no sign, percentile or cost result. G0 passed with zero events and ran in a fraction of a second, unlike the other learned cards, so the model probably never produced a score. The cause is likely an input rule that leaves no scored rows (all-valid sixty-day returns including BTC, the delivered VIX series, the warm-up on a three-year window, the universe), not the market. The card forecast many events and an almost empty first third, so zero was not expected. The state-switch claim and the gbm-versus-ridge comparison remain untested.
- avoid: Do not read this as evidence against crypto momentum or the VIX switch, or retune parameters to make events appear. Count scored rows by year before resubmitting.
- open questions: The unconditional momentum slope among liquid perps is the missing control (K-0119) and a cheaper first card; report how the state was used (K-0162).
- related: H-0081, H-0120, H-0029, H-0099

## H-0125 – Korean retail pump fade - after a Korea-specific Upbit KRW volume surge with a Binance up-move, short the coin's Binance perp vs a BTC/ETH hedge, hold 5 days

- family: `segmented-venue-premium-transmission` · mechanism: flow_structural · instruments: Binance perps of top-50 coins, short after a Korea-specific Upbit volume surge, BTC/ETH hedge, 2019 to 2022
- outcome: parked at DATA_READY: G0 found many Upbit volume series empty in dev; owner replaced the card; no verdict
- lesson: No verdict on the mechanism. The card listed Upbit columns for coins as they are listed today, and a large part of that list had no history in the 2019 to 2022 window, so G0 refused the whole request. The DATA_READY check resolves datasets, not columns, so the Scout could not see it. The card also notes that only coins still listed in 2026 exist in the Upbit data, which leans the marked set away from crashed coins; that was a known bias, not the cause of the failure.
- avoid: Do not request columns from today's listing list: check each column's first valid date against the dev start and drop or date-gate those that start later, and say so in the card. Do not read the parking as evidence against the pump-fade idea.
- open questions: Untested: whether Korea-specific volume surges (Upbit surge far above the coin's own Binance spot surge) are followed by a fade in the perp. The earlier price-premium sort H-0076 was a different event and failed. Event counts must be recomputed on the coins that actually have dev history.
- related: H-0076

## H-0126 – Credit-market news into levered equities, learned - LIQ-500 beta-neutral legs in weeks of a credit-specific Baa spread move, LightGBM on leverage x shock, hold 5 days

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: LIQ-500 stocks, weekly beta-balanced long/short legs in credit-spread-shock weeks, LightGBM on leverage, coverage, volatility, five-day hold
- outcome: mechanism test passed; rejected at G1 on the strategy: reliable versus T-bills, but under the absolute Sharpe floor (gross only just above it)
- lesson: Credit-specific Baa spread news reached levered large caps within a week: entries beat same-stock placebos (placebo mean near zero), gross covered round-trip cost, and the sign held in every third, the latest included. A balance-sheet mapping with a market-based shock worked where H-0116's statistical betas failed. The book was invested about a fifth of the time, gross Sharpe barely cleared the floor, costs took the rest, and the long leg earned while the short leg lost despite beta-balanced legs. The effect kept growing to the longest horizon, so slow leverage drift is not excluded. No ridge control was reported, so gbm convexity is untested.
- avoid: Do not retune z_news or n_estimators, or drop the short leg after seeing it lose (dev-selected). Do not read the pass as a tradable book (K-0027). Do not file another macro price on this build without a balance-sheet link and a clean shock series.
- open questions: Ridge control (K-0135), a side split (widening against tightening) and an episode split (2001-2002, 2008, 2020) are unreported. A long-only tilt on an always-invested core is the cheapest tradable form (K-0064 limits).
- related: H-0114, H-0116, H-0119, H-0056, H-0080, H-0075

## H-0127 – Treasury auction supply cycle, peer-testable - short TLT/IEF 3 sessions before each 5y-30y auction cluster, long 3 after, short-Treasury ETFs as peers

- family: `treasury-auction-supply-concession` · mechanism: flow_structural · instruments: TLT and IEF around 5y-30y Treasury auction clusters, five short-Treasury ETFs as peers, 2007-2020
- outcome: rejected at G1: mechanism measured, average slightly wrong-signed, no better than placebos, gross negative against cost
- lesson: The cycle was measured this time: with unmarked short-Treasury peers the study ran and found no auction concession in TLT/IEF over 2007-2020. Average slightly wrong-signed, no better than shifted placebos, gross negative against cost, placebo bar under cost, so not a power problem. The longest horizon was the most negative, the shape of duration drift, not a one-week cycle. The middle third carried the loss, the first and last were slightly positive, so no decay story. Fed purchases absorbing supply is a possible reading, untested.
- avoid: Do not refile the auction cycle in TLT/IEF with another hold, lead, cluster split (mid-month versus month-end), extra peers, or the mirror (long before, short after): a measured negative, and a mirror chosen from a wrong-signed dev result is a new trial. The H-0038 zero-event question is answered; the card's own park rule applies.
- open questions: If the concession exists it likely lives where dealers hold the inventory: when-issued prices, on-the-run yields or Treasury futures, none loadable, or before the Fed's purchase programmes. Daily ETF bars with open-to-open timing see little of it.
- related: H-0038, H-0048, H-0072

## H-0128 – Credit-market news into levered equities, plain rule - LIQ-500 beta-tercile-matched long/short on net market leverage in weeks of a credit-specific Baa spread move, hold 5 days

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: LIQ-500 US stocks, weekly beta-tercile-matched long/short on net market leverage in weeks of a credit-specific Baa spread move, five-day hold, 1999-2020
- outcome: rejected at G1 on the mechanism test: right-signed average but inside the placebo cloud, bar under cost, gross a small fraction of cost; strategy not run
- lesson: The plain leverage sort on a credit-specific spread shock did not reproduce H-0126's pass. Average right-signed but inside the placebo cloud, bar under cost and gross a small fraction of cost, so not a power problem. The earliest third (with the 2001-2002 credit episode) was wrong-signed, and the effect was near zero after one session and larger at ten and twenty: slow leverage-style drift, not delayed absorption of news. H-0126's pass probably needed its coverage and volatility inputs, or was luck; the ridge control never ran, so the two are not separated.
- avoid: Do not retune z_news, leg_quantile or the beta-tercile matching, drop the short leg, or swap the Baa spread for another credit series. No further leverage sort on a credit shock: a third credit trial needs a different mapping, not a new threshold.
- open questions: Does distress (interest coverage, volatility) rather than leverage carry H-0126's pass? Untested: a distress-only sort in widening weeks, a side split (widening against tightening) and an episode split. The prior is low after this null; state the expected result by leg.
- related: H-0126, H-0114, H-0116, H-0119, H-0129

## H-0129 – Inflation news into nominal balance sheets - LIQ-500 neutral, after a residual TIPS-breakeven shock, real-asset-heavy vs cash-heavy firms within leverage terciles, hold 5 days

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: LIQ-500 US stocks ex banks, weekly dollar-neutral: real-asset-heavy against monetary-asset-heavy firms within leverage terciles, in weeks of a residual TIPS-breakeven shock, five-day hold, 2004-2020
- outcome: rejected at G1 on the mechanism test: right-signed average inside the placebo cloud, bar under cost, gross a small fraction of cost; strategy not run
- lesson: A clean inflation shock (TIPS breakeven net of stocks, real yield, oil, credit) mapped through an explicit balance-sheet link gave a small right-signed average inside the placebo cloud, with a bar under cost: not tradable and not a power problem. The shape refutes the claim: the effect peaked within three sessions, faded by the primary horizon and was negative at two and four weeks, so a taker at the next open is late and there is no build over the week (the card's own kill condition). Thirds disagreed, latest strongest. Sector rotation after reflation news is the inferred reading.
- avoid: Do not retune z_shock or leg_quantile, or refile the same sort with a one-to-three-session hold because the early sessions look larger: a dev-selected horizon the next open cannot capture. Do not file other macro news through a balance-sheet sort without saying why the shape would differ.
- open questions: The by-sign (inflation up against down) and by-leg splits and the non-shock-week control sort the card asked for did not reach the gate output, so a sector tilt is not separated from a news effect. Nothing seen suggests a tradable form; the prior for another macro-news-to-balance-sheet map is low.
- related: H-0126, H-0128, H-0114, H-0116, H-0119, H-0056

## H-0130 – TradFi risk shifts re-order the crypto risk ladder, learned - Binance spot top-20 long-only 5-day cohorts, LightGBM on beta/ivol/liquidity x VIX and real-yield shifts

- family: `crypto-flight-to-quality` · mechanism: cross_asset_information · instruments: Binance spot top twenty coins, long-only five-day cohorts, LightGBM on beta, idiosyncratic risk, liquidity and VIX and real-yield shifts
- outcome: rejected at G1: gbm-only picks versus a ridge stayed inside the placebo cloud and gross was a fraction of round-trip cost
- lesson: The claim that US risk shifts re-order the crypto ladder was not visible. The point estimate was positive but inside the placebo cloud and below cost. The first third was empty from model warm-up, nearly all the gain sat in the middle third and the latest third was about zero, the declared kill in spirit. The horizon profile was flat to negative at one and ten days, with no build around five. Events fell on far fewer dates than forecast, so the disagreement with the ridge sits in a few TradFi episodes. The placebo bar lay above cost, so a small effect is unresolved, but observed gross was below cost: not tradable in this form.
- avoid: Do not retune the shock thresholds, top or n_estimators, or add funding, stablecoin or session features to the same TradFi-state sort: a second trial of one idea. Do not read the middle-third gain as support; it is one regime. Do not file another VIX- or real-yield-switched crypto sort without saying how the state enters the score.
- open questions: The risk-off versus risk-on and calm-date splits the card asked for never reached the gate output, so the sign flip is untested. The plain ladder premium without a learner is the missing control.
- related: H-0124, H-0081, H-0120, H-0099, H-0098

## H-0131 – Equity-rally rebalancing pressure - 60/40 SPY/IEF book tilted toward IEF for 5 sessions after a large stock-over-Treasury rally, rally side only

- family: `rebalancing-flow-pressure` · mechanism: flow_structural · instruments: SPY/IEF 60/40 book tilted to IEF after stock rallies; event study on four equity ETFs vs four bond ETFs, 2003-2020
- outcome: rejected at G1 mechanism test: right-signed but inside the placebo cloud, gross about equal to cost, latest third reversed
- lesson: The rally side did not show a rebalancing concession. Equities lagged bonds after large rallies, above a placebo mean that is itself negative (equity premium), but inside the placebo cloud; gross only about matched round-trip cost, and the latest third, the one with the most events, reversed sign (a declared kill condition). The effect was small at one session and grew out to three weeks: slow drift, not a week-long build. Four equity ETFs share each date, so the independent evidence is the event dates. With H-0050, this control leans toward the H-0046 pass being stress reversal, not rebalancer pressure.
- avoid: Do not refile the same rally state with another k, tilt, hold or ETF set, or the mirror side (that is the H-0041 / H-0046 stress event): same stock-bond spread events, new trials. Do not file another daily SPY/IEF tilt for rebalancing pressure; the family now has several trials on daily ETFs and none supports the claim.
- open questions: Rebalancing pressure observed where it trades (index futures, closing auction, quarter-end calendars with known flow size) or with pension and target-date flow data. A both-sides-marked, volatility-standardized spread test could separate stress rebound from drift. A slow equity-over-bond continuation after rallies is a different claim (trend) and would need its own argued card.
- related: H-0046, H-0050, H-0002, H-0044, H-0041

## H-0132 – Oil-specific shocks into country equity ETFs - after a large 5-day WTI move net of world equities, long the most oil-exposed country ETFs and short the least in the shock's direction, hold 5 days

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: about thirty single-country equity ETFs, long most oil-exposed and short least after an oil-specific WTI shock, 2000 to 2020
- outcome: parked at DATA_READY: G0 found a ticker (GXG) missing in Sharadar SFP; owner replaced the card; no verdict
- lesson: No verdict on the mechanism. The instrument list was written from memory of ETFs that exist, and the DATA_READY check resolves datasets, not tickers, so one absent fund stopped a long list (the pattern of K-0102 for closed-end funds). The question this card was built to ask is still open: does the lagged response to oil-specific news appear in a second, independent cross-section outside US stocks.
- avoid: Do not file long named-ticker lists without a rule that drops a missing ticker and reports it; do not swap in another fund after seeing results. Do not add more non-oil price cards to this family; earlier lessons already close that.
- open questions: Untested: the plain, learner-free country-ETF rule with both sides marked and exposure estimated, not hand-labelled. The card named its likely deaths itself: gross below the round trip of thin exporter ETFs, and a wrong-signed latest third. A re-filed version should keep that kill list.
- related: H-0114, H-0056, H-0116, H-0119

## H-0133 – Home-holiday delayed anchoring - fade an Asian country ETF's US-hours move while its home exchange stays closed, peer-hedged, hold to reopening

- family: `etf-premium-arbitrage` · mechanism: flow_structural · instruments: US-listed Asia-Pacific country ETFs faded while their home exchange was on a scheduled holiday, peer-ETF hedge, daily 2001-2020
- outcome: passed the G1 mechanism test; rejected at G1 on the strategy: net Sharpe below T-bills, bootstrap bound below zero, exposure also just under the floor
- lesson: First ETF-wrapper card to clear the placebo bar: fading a country ETF's US-hours move while its home exchange was shut for a scheduled holiday paid in the two-session window, above same-instrument placebos, gross above event-leg cost, positive in every third though much weaker in the latest. The shape fit the claim: small on the first session, larger after the home reopening, smaller by the fifth. The book still lost: gross Sharpe would have cleared the floor, but the peer hedge roughly doubled traded gross, costs took all of it, the short side lost and exposure sat just under the floor.
- avoid: Do not read this as general ETF mispricing: the effect is tied to a closed underlying, and ordinary-day ETF gaps still fail (H-0037, H-0080). Do not retune min_z, vol_days, the hedge basket or the hold to lift net Sharpe: same events, new trials of etf-premium-arbitrage. Do not rebuild it as a plain overnight country-ETF overreaction on normal days.
- open questions: Untested: split by exchange and by holiday length (Lunar New Year, Golden Week); a long-only tilt on an always-invested Asia core that buys down-moves and skips the hedge round trip, since the long side carried the gain. Each is a new trial.
- related: H-0037, H-0077, H-0078, H-0079, H-0080

## H-0134 – Leverage-crowded vs spot-led trends, learned - top-30 Binance perps dollar-neutral 21-day weekly cohorts, LightGBM on momentum x basis; mechanism = gbm vs ridge picks

- family: `short-term-momentum` · mechanism: flow_structural · instruments: top-30 Binance perps, dollar-neutral weekly cohorts held about a month, LightGBM on momentum and perp basis, 2019-2022
- outcome: rejected at G1 on the mechanism test: gbm-only picks did worse than ridge-only picks; cost and block checks failed too; strategy not run
- lesson: The learned momentum-by-crowding switch did not beat its own linear control: picks only the gbm made did worse than picks only the ridge made at every horizon from a week to two months, so more events would not cure it. The sign followed the cycle: clearly negative in the 2021 boom block, slightly positive in 2022, and the first block was empty from warm-up. Events sat on few weekly dates. The book and funding carry never ran, and whether plain crypto momentum or the ridge side pays was not tested.
- avoid: Do not refile a gbm on momentum and basis with other n_estimators, n_leg or features: same dates, new trials. The wrong sign is dev-selected, so do not trade the ridge side as a mirror card either. Do not argue a rich-basis give-back without showing the average split by regime and by side.
- open questions: A plain double sort or ridge on past-month return and basis, with the linear form as the primary claim, would say whether crypto momentum or the crowding switch exists; none is scored yet (H-0124 never scored). Only one cycle is available (K-0006).
- related: H-0039, H-0071, H-0124, H-0029, H-0130

## H-0135 – 52-week-high anchoring in liquid crypto - Binance spot top-20 long-only, weekly 28-day cohorts of the coins whose close is nearest their trailing one-year closing high

- family: `52-week-high-anchoring` · mechanism: behavioral · instruments: Binance spot top twenty pairs, long-only weekly four-week cohorts of coins nearest their one-year closing high, 2018 to 2022
- outcome: rejected at G1: positive abnormal return above cost, but same-coin placebos on shifted dates earned the same average, so the percentile sat mid-cloud
- lesson: Positive and well above cost, yet no better than the same coins on shifted dates (K-0025): near-high status is persistent, so the sort picks coin identity, the boom-cycle leaders, not a timing effect. The placebo mean matched the event mean, so this is not a power problem. The gain was largest in the earliest block and nearly gone in the latest, and it grew with the horizon, as the placebo does. Strategy gates never ran.
- avoid: Do not retune high_window_days or n_hold, or run the long-only book as a rescue: same events, new trials. Do not read the slow build as anchoring, nor refile nearness to the high as crypto momentum or resistance on the same coins.
- open questions: Nearness and past return were not separated; a design matched on prior return could test it, but dev holds one crypto cycle (K-0006).
- related: H-0011, H-0083, H-0134, H-0130

## H-0136 – Quarter-long earnings-reaction drift, held release to release - LIQ-500 long-only, equal weight in every stock whose latest 8-K earnings-release reaction was strongly positive, until its next release

- family: `post-earnings-announcement-drift` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), long-only after a strongly positive 8-K earnings-release reaction, held to the next release (about a quarter), 2004 to 2020
- outcome: rejected at G1 on the mechanism test: positive and above cost, but same-stock placebos on shifted dates earned more, so the percentile was far under the bar; strategy not run
- lesson: Held a quarter, the positive-reaction set did no better than the same stocks on shifted dates: the placebo average was above the event average, so the gain belongs to stock identity (repeat positive reactors, persistent winners), not to release timing (K-0025). Not decay and not power: the latest third was among the strongest, gross covered cost several times, the effect grew with horizon, yet the placebo grew with it. The drift in this set is a front-end effect. The release-to-release book was never simulated.
- avoid: Do not re-file the release-to-release or quarter hold with another z_threshold, exit rule or hold length: same events, same placebo average, and the family trial count is already heavy for G3. Do not read a positive abnormal return over peers as support without the placebo average.
- open questions: Is there any quarter-long drift beyond persistent reactors? Only a control matched on each stock's reaction history and prior return could say, and G1 does not offer it. The five-session front end (H-0028, H-0031, H-0033) is the only place the reaction effect cleared the placebo. Less covered stocks are untested and not loadable.
- related: H-0028, H-0031, H-0033, H-0104, H-0105, H-0102

## H-0137 – US-cash-open range breakout on BTC/ETH perps - 15m, follow the first close beyond the 09:30-10:00 New York range, exit at the 16:00 close

- family: `us-open-range-breakout-crypto` · mechanism: flow_structural · instruments: BTC and ETH perps, 15-minute, US-open range breakout, both sides
- outcome: rejected at G1: enough trades, but net Sharpe under the bar, bootstrap bound of the mean trade below zero, drawdown over the limit
- lesson: Not a power problem: the trade count matched the forecast. Gross per trade was positive but a little below the taker round trip and well under the card's forecast, so costs took more than all of it. Holding for hours, the design meant to escape the one-candle delay that killed H-0035 and H-0063, did not lift gross above cost. The US-open claim itself is untested: the UTC-midnight control, the long/short split, thirds, delay and doubled costs never ran because G1 ended the card. We know only that the rule at taker cost does not pay.
- avoid: Do not refile the breakout with another range length, stop setting, anchor time or exit hour: that is study 16's ORB again and each variant is a new trial. Do not read a long-side-only version as new unless it argues why it escapes study 16's bull-market artefact verdict.
- open questions: Does a clock-anchored event carry any move beyond generic intraday momentum? Needs a measurement the judge reports (move after the anchor against random anchors, split by side), not a taker strategy. Slower holds are untested.
- related: H-0063, H-0035, H-0040, H-0089

## H-0138 – US-cash-open range breakout on BTC/ETH perps, high-volatility days only - 15m, H-0137's rule traded only when trailing 7-day realized vol is in the top tercile of its last 60 sessions

- family: `us-open-range-breakout-crypto` · mechanism: flow_structural · instruments: BTC and ETH perps, 15-minute, US-open range breakout on high-volatility sessions only, both sides, 2020-2022
- outcome: rejected at G1: enough trades, but net Sharpe negative and the bootstrap bound of the mean net trade below zero; costs were a multiple of gross per trade
- lesson: Conditioning H-0137's rule on high trailing volatility made it worse, not better: gross per trade fell far below the all-sessions rule's, which was already under the taker round trip, so costs were a multiple of gross and the average trade lost clearly. Trade count matched the forecast, so this is not power. It meets the card's own owner criterion (top tercile not beating the all-sessions mean per trade), so the claim that trend days cluster in high-volatility states and that fixed-bps costs shrink against larger moves is refuted for this rule in 2020-2022. Exposure was small, which diluted Sharpe further. Gross is derived from the cost share and mean net trade, not reported.
- avoid: Do not refile this rule with another volatility measure (range width, ATR, other rank window, tercile or quartile cut) or another conditioner (weekday, news day, holiday): each is a new trial of a family whose two cards lost at taker cost. Do not flip it to low-volatility days only: that sign would be picked from this dev result.
- open questions: The bottom-tercile run, side split, dose response and thirds were never reported because G1 ended the card. Whether anything clock-anchored exists at the US open is unmeasured: it needs a judge-reported move after the anchor against random anchors, by side, not a taker strategy. Maker entry and slower holds are untested.
- related: H-0137, H-0063, H-0035, H-0040

## H-0139 – US-cash-open range breakout on BTC/ETH perps after a narrow-range weekday (NR4) - 15m, H-0137's rule only when the prior weekday UTC range is the smallest of 4

- family: `us-open-range-breakout-crypto` · mechanism: flow_structural · instruments: BTC and ETH perpetuals, 15-minute, US-open range breakout only after a narrow-range weekday, both sides, 2020 to 2022
- outcome: passed G1 (Sharpe, bootstrap bound, drawdown, trades); rejected at G2 on median neighbor Sharpe ratio and block concentration; delay, doubled costs and random timing passed
- lesson: First card of the family to clear G1 at taker cost: after a narrow-range weekday, gross per trade was above the round trip, unlike the all-sessions rule (H-0137) and the high-volatility subset (H-0138). G2 then failed on two narrow misses: the longer-window neighbor was much weaker (its trade count is thin by the card's own forecast) and the latest block carried most of the return, the reverse of the usual decay (K-0060), so one regime may be the result. The side split, the post-contraction diagnostic and the bull-artefact check never ran: the premise is neither shown nor refuted.
- avoid: Do not refile with another narrow-range window, other contraction measure, new neighbor grid or long-only cut to rescue the G2 misses: each is a further trial of this family. Do not combine with H-0138 into a low-volatility-only rule: that sign is read off dev.
- open questions: Run the owner's diagnostic on dev first: move size and gross per trade by side, post-contraction versus other sessions. Is the strong latest block a bear-market short episode? Maker entry, slower holds and a pre-registered forward run (K-0014) are untested.
- related: H-0137, H-0138, H-0063, H-0035

## H-0140 – US-open range breakout on BTC/ETH perps aligned with the pre-session move - 15m, H-0137's breakout only when it agrees with the 00:00 UTC to 09:30 ET move, exit 16:00 ET

- family: `us-open-range-breakout-crypto` · mechanism: flow_structural · instruments: BTC and ETH perpetuals, fifteen-minute candles, US-open range breakout taken only when it agrees with the move from UTC midnight to the US open, both sides, 2020 to 2022
- outcome: rejected at G1: trade count as forecast, but net Sharpe about zero and under the bar, and the bootstrap bound of the mean net trade below zero; costs took slightly more than all of gross
- lesson: Keeping only breakouts that agree with the pre-session move did not lift gross per trade above the taker round trip. By derivation from cost share and mean net trade (not reported), gross stayed about where the unconditional rule of H-0137 was, a little under cost and far under the forecast, so the filter thinned trades without selecting better ones. Not a power problem. The against and all controls, side split and thirds never ran, so the continuation story is unsupported, but its sign is unmeasured, not refuted.
- avoid: Do not refile with another alignment threshold or pre-session window, or trade the against-move side: that sign would be picked from this dev result and is a new counted trial, like every variant of H-0137 to H-0139 and study 16. Do not stack it on the narrow-range filter of H-0139.
- open questions: Of four conditioners of this breakout (none, volatility, narrow range, alignment) only narrow range cleared G1. Whether any clock-anchored move exists at the US open needs a judge-reported move after the anchor against random anchors, split by side, or a maker entry, not a fifth taker variant.
- related: H-0137, H-0138, H-0139, H-0063, H-0035

## H-0141 – US-open range breakout on top-10 crypto perps on US macro release days only - 15m, CPI/jobs anchored 09:30 ET, FOMC 14:00 ET, both sides

- family: `us-open-range-breakout-crypto` · mechanism: calendar · instruments: top-10 Binance perps, 15m range breakout after the US open on CPI, jobs and FOMC days only, both sides, 2020 to 2022
- outcome: parked at DATA_READY: IntradayView has no accessor for the daily macro release calendar; no gate ran, no verdict
- lesson: No verdict on the idea; a loader gap, not a result. This is the fifth card of the family. Its conditioner is fixed by an outside schedule and not read off any dev result, which the volatility, alignment and narrow-range conditioners of H-0138 to H-0140 were not. Its own text says the independent evidence is the count of release days, not the trade count, because the trades of one day move together, so a trade-level bootstrap will look better than the evidence.
- avoid: Do not count it as a failure of the family, and do not rescue it with a BTC and ETH only universe: that dies on trade count by construction. Do not add more conditioners (news day, other clocks) before this one has a verdict.
- open questions: Untested: whether release-day gross per trade exceeds that of ordinary days at the same anchor, which the judge does not report (K-0193); the FOMC anchor choice; a maker entry. A pass would still rest on a few dozen release days a year.
- related: H-0137, H-0138, H-0139, H-0140, H-0142

## H-0142 – Altcoins in play at the US open - 15m perps, top-20 PIT universe ex BTC/ETH, US-open 30-minute range breakout only on the top-k alts by coin-specific opening relative volume, exit 16:00 ET, both sides

- family: `us-open-range-breakout-crypto` · mechanism: flow_structural · instruments: liquid altcoin perps ex BTC/ETH, 15m, US-open range breakout on the few alts with the biggest own-volume shock, both sides, 2020-2022
- outcome: rejected at G1: trades as forecast, but net Sharpe negative, bootstrap bound of the mean net trade below zero, drawdown far over the limit
- lesson: The core claim, that selecting coins by their own opening-volume shock lifts the breakout above cost, was not supported. Derived gross per trade (from cost share and mean net trade; the judge does not report it) was near zero, worse than the unselected BTC/ETH rule of H-0137, while alts pay higher slippage. Not a power problem and no implementation deviation is visible. The stock-in-play analogue did not transfer: a volume spike in a crypto alt is mostly market or high-beta flow. The owner controls (no filter, lowest volume, sides, thirds) never ran, so selection versus clock is unmeasured.
- avoid: Do not refile with another volume multiple, top_k, baseline or ranking measure on the alt cross-section: a sixth trial of a family that keeps losing at taker cost.
- open questions: Any clock-anchored move at the US open needs a judge-reported measure against random anchors, by side, or a maker entry; not another taker variant. H-0141 is the last sibling pending.
- related: H-0137, H-0138, H-0139, H-0140, H-0141

## H-0143 – Frog-in-the-pan momentum in asset-class ETFs, learned - fixed 60/40 sleeves, LightGBM on momentum x path smoothness x jumps x attention picks each sleeve's top fifth, 2-month cohorts

- family: `cross-sectional-momentum` · mechanism: behavioral · instruments: 43 ETFs in fixed risk and defensive sleeves, monthly, long-only book, 2002-2020
- outcome: rejected at G1: mechanism average mid-cloud against same-ETF placebos, gross a fraction of cost
- lesson: The frog-in-the-pan claim did not show. Top- and bottom-fifth entries within each sleeve earned an average barely above zero, mid-cloud against same-ETF placebos on shifted dates, which earned over half of it; gross was a fraction of cost, below even the pessimistic forecast. Thirds were unstable (right, about zero, right) and there was no slow build: largest near one month, negative at three. The placebo bar lay above cost, so a tiny effect is unresolved, but the central forecast would have cleared it. Ridge baseline, side split and jump-share interaction were not reported, so the conditional claim itself was never examined.
- avoid: Do not refile as smooth-momentum, information-discreteness or path-shape variants on the same ETF sleeves, nor retune horizon, n_estimators or the sleeve lists: same ETFs, same monthly dates, a new trial each. Do not adopt the one-month horizon that looks largest descriptively as a new claim.
- open questions: Plain in-sleeve momentum (rank or linear, class mix fixed) was never reported as a control, so it is unknown whether any momentum exists among these ETFs before a learned conditioner is added. Smaller or less-covered funds are untested. A tens-of-ETFs cross-section gives few independent names per date, so a small effect will stay unresolved.
- related: H-0054, H-0060, H-0087

## H-0144 – Momentum life cycle in liquid crypto, learned - Binance spot top-50 long-only, weekly 8-week sleeves of the top fifth of a LightGBM score on 6-month trend x run stage x volume trend, BTC as filler

- family: `cross-sectional-momentum` · mechanism: behavioral · instruments: Binance spot top-50 liquid coins, long-only, two-month sleeves of the top fifth of a LightGBM trend, run-stage and volume score, BTC filler
- outcome: rejected at G1 mechanism test: entries earned less than the same coins on shifted dates, wrong-signed, cost not covered, both later thirds negative; strategy not run
- lesson: The momentum life-cycle interaction is not visible in liquid crypto at two months. Entries did worse than the placebo, whose mean was positive: these coins do well on any date, so the score picked coin identity and, if anything, the wrong timing. Shorter horizons were flat, so there is no early signal either. Both later thirds were negative, the boom-era middle one as much as the bear year, so the card's beta-gap excuse did not explain it. The first third was nearly empty from warm-up (K-0163), so only two blocks counted.
- avoid: Do not refile six-month trend, run stage, volume trend or volatility sorts in the crypto spot cross-section with other leaves, top fraction or sleeve length: same evidence as H-0135 and study 9. Do not trade the mirror.
- open questions: The ridge control and the split by BTC direction were never reported. The multi-month horizon of the literature is outside the sixty-day schema cap. Untested: BTC alone, a dated own-price event, a perp short leg.
- related: H-0135, H-0134, H-0143, H-0124

## H-0145 – Slow leverage-crowding unwind - top-30 Binance perps dollar-neutral, short own-history basis risers, long fallers (net of run-up, within beta halves), 26-week cohorts

- family: `perp-leverage-crowding` · mechanism: flow_structural · instruments: top-30 Binance perps, dollar-neutral in beta halves, short basis risers, long fallers, half-year cohorts
- outcome: rejected at G1: positive and above cost, but the placebo percentile was under the bar and the bar lay far above cost; cannot tell
- lesson: A cannot-tell, not a refutation and not a lean toward an effect. The placebo mean was negative, so coin identity (K-0128) does not explain the average; the event sat in a very wide cloud because sixty-day windows from weekly formation overlap and share one boom-and-bust cycle (K-0006). Thirds disagreed: the thin early third was clearly wrong-signed, the middle carried the average, the latest was small. Horizons below the cap were about zero, so the slow build cannot be told from noise.
- avoid: Do not retune lookback, own-history window or hold, or re-slice by beta half or side, on these events. Do not read the positive average as support for shorting basis risers.
- open questions: The gate sees only two months of a half-year hold. The plain basis sort in the same halves is unreported. Open interest and liquidation data are not loadable. Only a multi-cycle history gives enough independent episodes.
- related: H-0039, H-0071, H-0049, H-0134, H-0085

## H-0146 – Empire-building overinvestment, learned - LIQ-500 long-only 6-month cohorts of the top fifth of a LightGBM score on asset growth x cash-flow discretion x ROA change

- family: `asset-growth-overinvestment` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), long-only six-month cohorts of the top fifth of a gradient-boosted score on asset growth, capex, cash flow, leverage, ROA change
- outcome: rejected at G1 on the mechanism test: average above cost, but placebo percentile well under the bar; same stocks on shifted dates earned most of it
- lesson: A cannot-tell, leaning negative. Fresh top-fifth entries averaged above cost, but same-stock placebos on shifted dates earned most of it, so the score partly marks stocks that do well in any quarter; the placebo bar lay far above cost, so a modest real effect could still miss it. The era split was the one the card predicted: the early-2000s third carried most, the middle was about zero, the latest small and positive. The profile was slow (flat at a week, negative at a month, largest at a quarter), which fits slow mispricing but also placebo drift. The ridge control was again not reported, so the interaction claim over plain linear asset growth is unanswered.
- avoid: Do not refile with other leaf counts, top fractions or capex and ROA definitions on the same six inputs: same events, new trial. Do not read the positive raw average as support (K-0025).
- open questions: The plain linear asset-growth sort against its same-stock placebo; the event average by side (the card expected the overinvestor side to carry it, but the book is long-only); the long-only book against an equal-weight liquid-universe control, since early-era concentration and equal weighting would both flatter it.
- related: H-0059, H-0086, H-0032, H-0151

## H-0147 – VWAP Wave setup 1 - price-discovery continuation after acceptance outside the UTC-session VWAP value area, BTC/ETH perps 5m: buy (sell) the first pullback to the old band edge, hold to session end

- family: `session-vwap-bands-crypto` · mechanism: flow_structural · instruments: BTC and ETH perpetuals, five-minute candles, UTC-session VWAP and dispersion bands, long and short, 2020 to 2022
- outcome: rejected at G1: many trades, net Sharpe negative, bootstrap bound of the mean net trade below zero, drawdown over the limit; gross a little under cost
- lesson: Buying (selling) the first pullback after acceptance outside the session value area did not pay at taker cost. It was the closest of the four VWAP setups: derived gross per trade (from mean net trade and cost share; the judge does not report it) was positive and only a little under the round trip, so costs took more than all of it, on thousands of trades and a book invested a good part of the time. Not a power problem. The random-timing, aggressive-entry, delay and thirds checks never ran because G1 ended the card, so the acceptance claim itself is unmeasured, and the card's own prior (study 16, H-0137) was confirmed.
- avoid: Do not refile with another band multiplier, acceptance count, pullback tolerance, exit hour or target: each is a new trial of a family whose siblings also lost. Do not trade the mirror; that sign would be read off this dev result.
- open questions: Whether anything exists beyond generic intraday drift needs a judge-reported measure (move after acceptance events against random times of the same session, split by side), not another taker strategy. Maker entry and holds longer than a session are untested.
- related: H-0137, H-0138, H-0140, H-0148, H-0149, H-0150, H-0063

## H-0148 – VWAP Wave setup 2 - fade a rejected test of the UTC-session VWAP value-area edge after time inside value, BTC/ETH perps 5m, confirmation close, target the session VWAP, both sides

- family: `session-vwap-bands-crypto` · mechanism: liquidity_provision · instruments: BTC and ETH perpetuals, five-minute candles, fade of a rejected band-edge test toward the session VWAP, both sides, 2020 to 2022
- outcome: rejected at G1: many trades, net Sharpe deeply negative, bootstrap bound below zero, drawdown over the limit; gross a small fraction of cost
- lesson: Fading a rejected probe of the band edge while price is inside value, with the session VWAP as target, lost clearly. Derived gross per trade (not reported by the judge) was a small fraction of the round trip, so costs were a multiple of gross; the book was invested a small part of the time, so Sharpe was deeply negative and drawdown severe. Not a power problem: trades were plentiful. With H-0147 (continuation) also under cost, the band edge shows no gross above cost in either direction at this clock, so there is no side to flip. The owner's diagnostics (range terciles, same-session random times, sides) were not produced after the G1 failure (K-0193).
- avoid: Do not refile with another confirmation count, target fraction, band multiplier or cost filter; the filter that required a target far enough to pay two round trips did not rescue it. Do not flip to the trend-day side: that sign would be picked from dev.
- open questions: The range-tercile and side split, which are the card's own mechanism claim, remain unmeasured and need a judge-run diagnostic. A maker entry at the band, where reversal is paid to passive liquidity (K-0049), is untested.
- related: H-0147, H-0149, H-0150, H-0035, H-0063

## H-0149 – VWAP Wave setup 3 - return to value after a failed excursion outside the UTC-session VWAP bands, BTC/ETH perps 5m, trade the re-entry toward VWAP, both sides

- family: `session-vwap-bands-crypto` · mechanism: liquidity_provision · instruments: BTC and ETH perpetuals, five-minute candles, trade the re-entry toward the session VWAP after a failed excursion outside the bands, 2020 to 2022
- outcome: rejected at G1: trades several times the forecast, net Sharpe deeply negative, bootstrap bound below zero, drawdown near total; gross tiny against cost
- lesson: Trading the re-entry after a failed excursion outside the bands, toward the session VWAP, lost: derived gross per trade (not reported) was tiny against the round trip, costs were several times gross, exposure was small and drawdown close to total. Not a power problem; the conservative entry fired several times more often than the card forecast, so the pullback-and-trigger rule is loose on a five-minute clock. H-0150 takes the other side of these re-entries (a held VWAP test continuing to the far band) and also lost, so neither direction after a failed excursion shows gross above cost: the trapped-excursion counterparty is not visible at taker cost. Random-timing and delay checks never ran.
- avoid: Do not refile with another excursion depth, entry mode, target or band multiplier: the family now has four dead setups and each variant is a counted trial. Do not trade the mirror from this dev sign.
- open questions: Whether failed excursions exist as an event at all (move after the re-entry against random times of the same session, by side) needs a judge-reported diagnostic. Maker execution at the re-entry and holds longer than a session are untested.
- related: H-0147, H-0148, H-0150

## H-0150 – VWAP Wave setup 4 - VWAP hold after a return into the UTC-session value area, BTC/ETH perps 5m: enter on a close beyond the test candle, target the far band, both sides

- family: `session-vwap-bands-crypto` · mechanism: flow_structural · instruments: BTC and ETH perpetuals, five-minute candles, buy or sell a held VWAP test after a return into value, target the far band, 2020 to 2022
- outcome: rejected at G1: most trades of the family, net Sharpe deeply negative, bootstrap bound below zero, nearly all capital lost; gross a small fraction of cost
- lesson: Buying a held VWAP test after a return into value, aiming at the far band, lost nearly all capital in dev: the most trades of the family, derived gross per trade (not reported) a small fraction of the round trip, so cost drag dominated. With H-0149 on the opposite side of the same re-entries also losing, a rotation and a continuation after a return into value are equally absent at taker cost. Trades ran well above the forecast: a close beyond a single five-minute candle's extreme is a very common event, so the confirmation rule filters little. The volatility-tercile claim was not produced; the card itself expected it to fail after costs. Not a power problem.
- avoid: Do not refile with another confirmation count, tolerance, target or session anchor, and do not stack a volatility filter on it (H-0138 refuted that claim for a sibling breakout). The family now has four dead setups.
- open questions: The leaflet setups on BTC and ETH carry no gross above cost at taker execution. Only maker execution, holds longer than a session, or a judge-run random-time comparison would be a different card.
- related: H-0147, H-0148, H-0149, H-0138

## H-0151 – Healthy cheap stocks vs value traps, learned - LIQ-500 long-only monthly buffered top fifth of a LightGBM 60-day score on B/M x profitability x accruals x ROA change x vol

- family: `long-term-reversal` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), long-only monthly buffered top fifth of a gradient-boosted score on book-to-market, gross profitability, accruals, ROA change and volatility, through 2020
- outcome: rejected at G1 on the mechanism test: fresh entries lagged other members over a quarter, wrong-signed in every third and worst in the latest, gross negative against cost; strategy not run
- lesson: The healthy-cheap claim was wrong-signed here, not merely weak. Fresh top-fifth entries lagged the other liquid stocks over a quarter in every third of dev, most in the latest, while same-stock placebos were positive: the score picks stocks that do fine on other dates, at the wrong moment. Counts were in range and the first third was not empty, so not a power problem. Inferred contributors: cheap, profitable, low-volatility names have lower beta than peers in long bull markets (K-0074), and value's long dry spell, which the card named as a kill condition. The ridge baseline was not reported, so the conditional claim was not examined.
- avoid: Do not refile value-plus-quality in LIQ-500 with another health measure, leaf count or buffer: same inputs, same events. Do not trade the mirror (short the healthy cheap); its sign would be read off dev.
- open questions: Value and quality as a linear score against its own same-stock placebo; a beta-matched or size-matched peer set, since the raw-peer comparison disadvantages low-beta picks in bull markets; the one-month horizon, which was not negative.
- related: H-0146, H-0083, H-0092, H-0097, H-0059

## H-0152 – Lumpy equity issuers shorted for a year - LIQ-500 beta-neutral, short stocks whose filed share count jumped 10 %+ in a quarter, hedged with other members

- family: `trading-window-flows` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), beta-neutral short of stocks whose filed share count jumped by a tenth or more in a quarter, hedged with other members, year-long cohorts, 1998 to 2020
- outcome: rejected at G1 on the mechanism test: right-signed with gross just above cost, but the placebo percentile was far under the bar inside a wide cloud; strategy not run
- lesson: A cannot-tell with a tiny central estimate. After a large one-quarter jump in filed share count, stocks lagged peers by a small average that cleared cost, but the cloud was wide (a bar far above cost) and the placebo mean was near zero, so it is not coin identity. The shape contradicted the card: no larger at a quarter than at a week (a declared kill condition), and the thirds went wrong-signed, large positive, small. Events ran above forecast while gross ran far below it. Routine issuers (REITs, utilities) could not be excluded, and only the first quarter of a year-long claim is visible.
- avoid: Do not retune the jump threshold, hold, distress cut or ratio guards on the same events, and do not isolate the middle third as a regime. Do not read the small positive average as support.
- open questions: The issuer-only effect needs power: less covered stocks or offering-type, unlock and sector data, none loadable. The book was never run, so the issuer leg against the hedge leg (K-0172) is unseen.
- related: H-0086, H-0019, H-0027, H-0097

## H-0153 – Country dividend-yield value vs own history - 22 country equity ETFs, dollar-neutral 12-month cohorts, cheapest vs richest yield z within 12-month-return halves

- family: `long-term-reversal` · mechanism: risk_premium · instruments: 22 country equity ETFs, dollar-neutral 12-month cohorts, cheap vs rich dividend yield against own history, monthly, 1998 to 2020
- outcome: parked at DATA_READY: the fail-loud check on distributions cannot pass lab try or G0 (synthetic market has none); no verdict
- lesson: No verdict on the idea. The card made the right design choice, failing loudly if total returns hold no distributions, and the framework could not test it. Value in country ETFs through a currency-free yield is a different input from the price-based reversal that was wrong-signed in H-0060 and from the currency value cards, so it is not a retry. The mechanism study sees only the first sixty sessions of a year-long hold, so study and book can disagree, as in K-0112.
- avoid: Do not remove the fail-loud check or proxy the yield with price to get the card through. Do not read the parking as a failure of country value.
- open questions: Untested: whether yield against own history separates cheap from rich countries beyond persistent identity (K-0025), with legs matched on past return. The card expects a cannot-tell with a placebo bar above cost, so a re-filed version should state what it expects at the book level.
- related: H-0060, H-0062, H-0088, H-0151

## H-0154 – Reaching for income across the rate cycle, learned - LIQ-500 long-only monthly 3-month sleeves, LightGBM on dividend yield, rate beta and 6-month return x Treasury-yield change, level and market state

- family: `reaching-for-income` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), long-only three-month sleeves of the top fifth of a gradient-boosted score on dividend yield, rate beta, past return and Treasury state
- outcome: rejected at G1 on the mechanism test: right-signed, gross several times cost, but below the same-stock placebo mean; latest third wrong-signed
- lesson: The positive average belongs to stock identity, not to the rate-state claim. Fresh top-fifth entries (dividend yield, bond-like rate beta, past return, crossed with Treasury state) earned several times cost, but the same stocks on shifted dates earned more, so the score marks high-dividend bond-proxy names that do well in any quarter. The first two thirds were positive and the latest negative, the usual fade (K-0060). Date-level inputs cannot reorder a ridge, but no split by rate state was reported, so the model's use of the state is unseen and it may have learned only a static tilt. Counts exceeded the forecast, so not a power problem.
- avoid: Do not refile with other rate-state variables (yield level, curve, change windows), other dividend measures or sleeve lengths: each is a trial on identical stocks. Do not read a gain over peers as evidence without the placebo mean.
- open questions: The event average split by rate state (falling, flat, rising yields), which the card asked for and G1 did not give; a plain static dividend-and-beta sort against its placebo, to see whether it is only the low-volatility tilt of study 1; sector-matched peers, since utilities and REITs probably drive bond-proxy names (inferred).
- related: H-0010, H-0098, H-0099, H-0130, H-0155

## H-0155 – Aggregate-volatility risk premium from the options market into stocks - LIQ-500 long-only, 6-month monthly cohorts of the stocks most hurt by VIX innovations (market beta and idio vol matched)

- family: `variance-risk-premium-timing` · mechanism: risk_premium · instruments: US liquid stocks (LIQ-500), long-only six-month monthly cohorts of the stocks most hurt by VIX innovations, matched on market beta and idiosyncratic volatility, 1998 to 2020
- outcome: rejected at G1 on the mechanism test: right-signed in every third, but the same stocks on shifted dates earned several times more; percentile far under the bar; strategy not run
- lesson: No sign of a priced aggregate-volatility loading in liquid stocks. Long-leg entries (stocks most hurt by VIX innovations, matched on beta and idiosyncratic volatility) were right-signed in every third, but placebos of the same stocks earned far more, so the sort picks names that do well anyway and the timing adds nothing. Short horizons were negative and there was no build to a quarter. Cells held beta fixed, so the beta confound (K-0074) is an unlikely excuse; the bar was above cost, but the event mean sat below the placebo mean, so more power would not help. K-0129 guessed the premium is global and cancels in a ranking; this is the cross-sectional test and it is empty.
- avoid: Do not refile with another innovation measure (VIX3M, realized volatility, skew), estimation window, cell matching or hold, and do not trade the mirror, which would be picked from dev. Do not propose another volatility-premium card on stocks without a new information source.
- open questions: Time-series versions across many markets with an always-invested control remain the only variant not covered (K-0129). Loadings measured from option prices directly are not loadable and would replace a noisy collinear regression.
- related: H-0084, H-0073, H-0052, H-0055, H-0154

## H-0156 – Global dollar funding cycle into EM equities - 12-month dollar trend vs the DM majors (FRED FX) sets a beta-hedged EM country ETFs vs SPY position, 12-month monthly cohorts

- family: `dollar-funding-cycle` · mechanism: cross_asset_information · instruments: emerging-market country ETFs against US index ETFs, signed by the 12-month trend of the dollar against developed-market majors, monthly 12-month cohorts, 2000 to 2020
- outcome: rejected at G1 on the mechanism test: right-signed on average but tiny, far under cost, inside a wide placebo cloud and below the same ETFs' placebo mean; middle third wrong-signed; strategy not run
- lesson: Nothing visible over a quarter. Marked EM ETFs against US index ETFs averaged about zero, a fraction of cost and below the placebo mean; thirds were positive, negative, positive; the profile rose toward two months and fell back, no clean build. The dollar signal is persistent and sixty-session windows overlap, so the independent sample is a handful of dollar cycles (the card forecast this) and the cloud was wide: a small real effect stays unresolved. The raw comparison also mixes EM-versus-US beta (K-0074), which the book would hedge and the study cannot. H-0088's currency value passed its mechanism test on country ETFs; the common dollar factor did not.
- avoid: Do not refile with another dollar window, currency basket, dollar-index series or EM list: same dates, new trial. Do not blend it with currency value to rescue it.
- open questions: More independent cycles are impossible in this history; the always-on EM-minus-US beta-hedged return would be the control that shows how much of the sign is beta. Dollar credit or funding-spread data, not loadable, might be a closer transmission variable.
- related: H-0062, H-0088, H-0087, H-0060

## H-0157 – Home-closure anchoring in Asian ADRs - LIQ-500, fade an ADR's excess move while its home exchange is shut for a multi-day holiday, net-hedged, hold 3 days

- family: `etf-premium-arbitrage` · mechanism: liquidity_provision · instruments: US-listed receipts of Asian companies in LIQ-500 (assigned by correlation to a country ETF), fade of the excess move during a multi-day home closure
- outcome: rejected at G1: far too few closure episodes (under the event minimum) and the average wrong-signed in every third, the move continued instead of reverting
- lesson: Too few episodes, and the sign was against the claim. Multi-day home closures gave about one event date a year, far under the forecast and under the minimum event count, so the test could not tell. Still, the faded move continued rather than reverted, in every block and more at ten sessions than at three. H-0133's home-holiday country ETFs reverted at the reopening; a single-company receipt on a closed home market probably carries real company news that a basket wrapper does not, so a cut arbitrage link is not sufficient (K-0183). Which stocks the correlation rule assigned to home exchanges was never reported.
- avoid: Do not refile with another hold, z threshold or correlation cut on the same closures: few episodes, each variant a new trial. Do not read the continuation as a short-the-reversal recipe; its sign comes from a few dozen episodes.
- open questions: More closure dates would add power (single-session closures) but change the claim and count as a new trial. Effects by exchange and holiday type are unreported. The ordinary-share price of the company, the real anchor, is not loadable.
- related: H-0133, H-0079, H-0037, H-0080

## H-0158 – Credit-market news through debt rollover need, learned - LIQ-500 ex banks dollar-neutral weekly, LightGBM on short-term debt, cash, leverage and volatility x credit-specific Baa-Aaa shock, hold 5 days

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: LIQ-500 stocks ex banks, weekly dollar-neutral, LightGBM on debt maturity, leverage, volatility x credit shock
- outcome: rejected at G1: narrowly cleared the placebo bar, but gross per entry fell just under round-trip cost; no book run
- lesson: Third credit-news card, first with a refinancing mapping (short-term debt net of cash) in a gbm with leverage and volatility. Unlike the plain sort H-0128, entries narrowly beat same-stock placebos (placebo mean near zero) and were positive in every third, but gross per entry fell just under round-trip cost, so it died before any book ran. The effect kept building to ten and twenty sessions, the middle third was strongest and the latest weakest: slow drift with episode weight, not one-week absorption. The ridge and no-debt controls never ran, so what maturity adds over H-0126's inputs is unknown; a market rebound after credit stress (K-0084) is not excluded.
- avoid: Do not retune top, n_estimators or the shock threshold, or refile with another hold or larger gross scale to climb over cost: that is a dev-selected new trial. No fourth credit-shock gbm on balance-sheet features without a new information source or a reported control.
- open questions: Controls the judge did not run: gbm without debt features, ridge with products, widening versus tightening split, episode split. Volatility, shared with H-0126 but absent from the failed H-0128, may be the carrier, not debt maturity.
- related: H-0126, H-0128, H-0129, H-0114, H-0116

## H-0159 – Credit-specific spread news into high-volatility stocks, plain rule - LIQ-500 beta-tercile-matched long/short on 63-day volatility in weeks of a credit-specific Baa-Aaa move, hold 5 days

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: LIQ-500 US stocks, beta-matched long/short on volatility in credit-shock weeks
- outcome: rejected at G1: average inside the placebo cloud, gross far under cost, only the latest third right-signed
- lesson: The volatility-only control did not reproduce the H-0126 and H-0158 passes. The first two thirds of dev, the 2001-2002 credit episode among them, were wrong-signed and only the latest was positive. The effect was near zero at one session and grew steadily with horizon: slow drift, not delayed absorption of a dated credit shock. Events matched the forecast and the bar lay below cost, so it is not a power problem. Volatility did not carry the learned passes; they needed other inputs or were luck.
- avoid: No third plain sort on a credit-specific shock (distress, leverage, volatility, size), no retuning of z_news, vol_days or beta matching, no other credit series. Do not read the positive latest third as a revival.
- open questions: Unreported by the judge: widening against tightening weeks, long against short leg, episode split. A new card needs a new information source or a different transmission, and should say why the learned pass was not a stress rebound (K-0084).
- related: H-0126, H-0128, H-0158, H-0129, H-0116, H-0114

## H-0160 – Aggregate earnings news into Treasuries - in earnings-season weeks, short TLT/IEF after strongly positive LIQ-500 8-K reactions net of market, long after negative, hold 5 days

- family: `aggregate-earnings-macro-news` · mechanism: cross_asset_information · instruments: TLT and IEF vs cash-like ETFs, traded on aggregate US earnings reactions in earnings-season weeks, 5-day hold, 2007 to 2020
- outcome: parked at DATA_READY: the loader cannot deliver a stock panel next to an ETF universe; no gate ran, no verdict
- lesson: No verdict on the idea; a loader limit. The information source is new to the lab: the aggregate of announcer reactions net of other stocks as a macro signal, not stocks traded on their own reaction. The card names its likely death itself: even if the effect exists, the book is invested only in earnings-season weeks and probably falls below the absolute Sharpe floor, so a pass would need the optimistic case.
- avoid: Do not proxy the signal with a market return or SPY: the card's own control says that would be the stock-bond lead-lag the lab already rejected. Do not file cards whose signal and traded universe come from different datasets until the loader supports the pair.
- open questions: Untested: whether the aggregate announcer reaction, net of non-announcing stocks, leads Treasury ETFs over a week, split by sign (flight to quality can explain only the weak-news side). A precomputed daily signal series from the Archivist would make it loadable.
- related: H-0046, H-0041, H-0131, H-0114

## H-0161 – Home-closure down-move tilt on a 60/40 core - move part of SPY into an Asia-Pacific country ETF that fell in US hours while its home exchange is shut, hold until the home market reopens

- family: `etf-premium-arbitrage` · mechanism: flow_structural · instruments: Asia-Pacific country ETFs bought after a US-hours drop while the home exchange was closed, long-only tilt on a core
- outcome: rejected at G1 on the mechanism test: right-signed at two sessions with gross just above round-trip cost, but the placebo percentile was under the bar; strategy never run
- lesson: The down-move side of H-0133 (said to carry its gain) came close but did not clear alone. Right-signed, placebo mean near zero (so not ETF identity), gross barely above cost, placebo bar above cost, so a small real effect is not excluded and a pass would have been thin. The first session was slightly negative as claimed, but the gain kept growing to five sessions, past a typical reopening, and the first two thirds carried it while the latest third was about zero (K-0060). That the long side carried H-0133 is not confirmed.
- avoid: Do not retune z_threshold, slot_weight, hold or exchange list, or cut to the early years, to lift the percentile: same closure events, new trials of etf-premium-arbitrage. Do not add the up-move side as another long-only card on the same closures.
- open questions: Unreported: the ordinary-day control (same rule with home market open), split by exchange and holiday length, and the tilt book. The pooled pass of H-0133 may depend on both sides or on trial luck. A follow-up needs many more closure dates or a different wrapper.
- related: H-0133, H-0157, H-0037, H-0080, H-0079

## H-0162 – Treasury-curve news into funding structure, learned - LIQ-500 beta-balanced legs in curve-shock weeks, LightGBM on deposits, short-term debt, interest burden x shocks, 5 days

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: LIQ-500 stocks, weekly beta-balanced long/short legs in Treasury curve-shock weeks, LightGBM on funding-structure ratios
- outcome: mechanism test passed; rejected at G1 on the strategy: reliable against T-bills and above the excess margin, but net Sharpe under the absolute floor (gross cleared it, costs took the margin)
- lesson: Treasury curve and front-end shocks read through funding structure passed the event test: entries beat same-stock placebos (placebo mean near zero), gross covered round-trip cost, every third was positive and the latest the strongest. The gain was absent at one session, present by the third and gone by ten: not instant pricing, not slow drift. The book still missed the absolute floor: long leg earned, short leg lost despite beta balancing, costs ate the rest. No ridge control or deposit-share split was reported, so the need for a nonlinear shock interaction is untested; stress rebound in curve-shock weeks (K-0084) is not excluded.
- avoid: Do not retune shock_z, n_estimators or the leg size, drop the short leg after seeing it lose, or refile with a larger gross scale to climb over the Sharpe floor: dev-selected new trials of one family. Do not read the pass as a tradable stand-alone book (K-0027). No further rate or credit shock gbm on balance-sheet ratios without a new information source or a reported linear control.
- open questions: Untested: ridge on the same inputs (K-0135), bull against bear steepening, lenders against leveraged non-financials, whether the model used the shocks, the long leg alone as a tilt on an always-invested core, and why the gain is gone by ten sessions. The framework also drops members missing any debt field, so the scored set is narrower than the card said.
- related: H-0116, H-0126, H-0158, H-0159, H-0128, H-0129, H-0114, H-0119, H-0075

## H-0163 – Options news not yet in the ETF price - after an excess ETF-specific implied-vol move, trade 11 asset-class ETFs toward the feared side, SPY-hedged, 5 days

- family: `options-lead-underlying` · mechanism: cross_asset_information · instruments: eleven asset-class ETFs, SPY-hedged, traded after excess moves in their own implied-vol index
- outcome: rejected at G1: right-signed, but under the placebo percentile bar and under cost; one of three thirds positive
- lesson: An implied-vol move that neither the VIX nor the ETF's own price move explains did not lead the ETF beyond what same-ETF placebo dates earn. Right-signed, but inside the cloud, gross under cost, flat at the shortest horizons and larger only at ten sessions (slow drift, not options-led news). The two earlier thirds were wrong-signed; only the latest was positive, so one era carries it. Events were plentiful and the placebo bar sat near cost, so this is mostly a real null, not a power problem. Inferred, not tested: stress rebound (K-0084) in the latest third.
- avoid: Do not refile with another z threshold, hold, ETF list or vol index, or by trading the mirror sign; same trial. Do not argue the next-morning clock cost the signal: the card priced that in and the effect is not larger at short horizons.
- open questions: Not reported: split between excess rises and falls, split by ETF, ordinary-day control. Option-level data (skew, volume, open interest) is not loadable. Only a different information source than index-level implied vol deserves a new card.
- related: H-0084, H-0073, H-0055, H-0155, H-0070

## H-0164 – Fed purchase-day local supply flow - 60/40 SPY/IEF book whose bond sleeve moves, duration-matched, into the Treasury ETF of the maturity bucket the New York Fed has scheduled to buy next session

- family: `fed-purchase-local-supply` · mechanism: flow_structural · instruments: Treasury ETFs by maturity sector in a stock-bond core book; the sector the Fed was scheduled to buy next session was marked against the others
- outcome: rejected at G1 on the mechanism test: marked sector lagged the others, below every placebo, gross negative against cost; book not run
- lesson: No sector-specific purchase flow showed up in daily Treasury ETF baskets. The test had power: hundreds of events, a placebo bar well under cost. The gap was wrong-signed and grew more negative with horizon, so it is not an operation-day effect. Events sat mostly in the middle third (purchase programmes cluster in a few years) and the latest third was slightly positive, so this is not the usual decay. Reading: a few basis points in the purchased CUSIPs are either diluted in the ETF basket or already priced once the schedule is public.
- avoid: Do not refile with other buckets, a close-to-close window, a day-before or day-after entry, or the mirror sign; same trial. Do not blame the announcement-date stamping: the schedule was known at the close and the sign was wrong, not just small.
- open questions: Not measured: size-weighted events, split by programme, and whether the dealer-side effect lives in on-the-run yields or futures, which are not loadable. With H-0038, H-0127 and H-0048 this is the fourth Treasury-ETF supply-flow card with nothing visible.
- related: H-0038, H-0127, H-0048, H-0041

## H-0165 – Excess single-stock put demand as contrarian timing - 60/40 SPY/IEF tilted toward SPY for 5 sessions after a price- and VIX-residual high equity put/call ratio, away after a low one

- family: `option-demand-pressure` · mechanism: flow_structural · instruments: US equity ETFs (SPY, QQQ, IWM, DIA) against Treasury and aggregate-bond ETFs, both sides marked on excess equity put/call ratio; the book was a stock-bond core tilted for a week
- outcome: rejected at G1 on the placebo percentile: contrarian sign, gross several times cost, placebo mean near zero, but just under the 95th-percentile bar, which lay far above cost; the book was never run
- lesson: Excess put demand (net of price and VIX) was followed by an equity-over-bond premium on the point estimate, contrarian as claimed, so the informed-flow reading of H-0163 is not supported. Still a near miss: the cloud was wide (few dates, four ETFs per date), the earlier two thirds were positive and the latest slightly negative (K-0060), and the gain kept growing toward ten sessions, slow drift rather than a hedge unwind.
- avoid: Do not lower the threshold, change the smoothing or hold, or add the index-option ratio to move the percentile; same trial. Do not read the early thirds as support.
- open questions: Untested: the raw ratio without the price and VIX residual, a split by fear and complacency side, and a stock-level cross-section. The latest third also has less data, since the Cboe file ends in 2019. Stock-level option volume is not loadable.
- related: H-0163, H-0041, H-0081, H-0055

## H-0166 – VIX shocks unwind crowded crypto leverage, learned - top-20 Binance perps dollar-neutral 5-day books on VIX-shock dates, LightGBM on funding, basis, flush x shock

- family: `crypto-flight-to-quality` · mechanism: cross_asset_information · instruments: top liquid Binance USD-M perps, dollar-neutral books on days of large VIX moves, ranked by a gradient-boosted model on funding, basis, flush and VIX shock and state
- outcome: rejected at G1 on the event count: zero marked events in the whole dev window, so every other check was undefined; G0 had passed with zero events; the idea was not tested
- lesson: A cannot-tell, not a refutation. The card needed a year of VIX history for its state feature and a first model fit on a window of about three years, and the Builder had already warned that scoring would start late; in the end no shock date was scored at all. The family's earlier cards (H-0081, H-0124, H-0130) found no usable ordering either (K-0179), so the lab still has no clean read on funding and basis as the transmission channel.
- avoid: Do not refile the same learned design on the same 2019-2022 perp window: the warm-up eats the shock dates. Do not lower shock_abs or the VIX baseline after the fact to create events. State which dates can be scored before the card is filed.
- open questions: A plain rule (no model, VIX change only, a short VIX baseline) on funding and basis sorts would test the channel with events; K-0197 says the unconditional sorts are empty, so the shock interaction is the only open part. The long-only BTC-alone route is also untested.
- related: H-0130, H-0124, H-0081, H-0120

## H-0167 – Asia-Pacific pre-holiday run-up via US country ETFs - 60/40 core, part of SPY moved into the ETF over its home market's last two sessions before a scheduled closure

- family: `pre-holiday-effect` · mechanism: calendar · instruments: seven US-listed Asia-Pacific country ETFs against a stock-bond core book, entered before the home exchange's scheduled closure
- outcome: rejected at G1 on the placebo percentile: average about zero, mid-cloud, gross a small fraction of cost; only the earliest third positive
- lesson: No pre-holiday premium in these country ETFs after 2002. Run-up entries were indistinguishable from ordinary dates; the one-session control and the first home session were both slightly negative, so there is no run-up signature. The placebo bar lay under cost, so this is not a power problem. Only the first third leaned positive, the usual decay of a published calendar effect (K-0060). Home-closure dates now tested on both sides: weak anchoring after a closure starts (H-0133, H-0161), nothing before it.
- avoid: Do not refile with other pre-sessions, tilt sizes, ADRs or a post-holiday window; same closure calendar, same trial.
- open questions: Not reported: split by market and by holiday length. Local-market instruments would test the premium directly, but they are not loadable.
- related: H-0133, H-0157, H-0161, H-0042

## H-0168 – Hedge-failure rebound - after a session where US stocks fall sharply and Treasuries fall too, move a 60/40 SPY/IEF book's bond sleeve into five US equity ETFs for 5 sessions

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: five US equity ETFs against Treasury ETFs after days when stocks and Treasuries both fell; a stock-bond core book moved its bond sleeve into equities
- outcome: rejected at G1 on the placebo percentile: near zero, below the placebo mean, gross a fraction of cost, only the middle third positive; book not run
- lesson: No hedge-failure rebound: equity-over-Treasury after these days earned no more than on shifted dates, and horizons were flat to negative for about two weeks, positive only at a month. Only a few dozen dates, so the cloud was much wider than cost and a modest effect could not show; but the point estimate hints at none. One mid-sample episode carried it. With H-0041, neither Treasury-fall nor Treasury-rally equity drops rebound reliably, so the bond condition adds nothing (K-0084).
- avoid: Do not retune k_sigma, the hold or the Treasury condition for more events; do not read the middle third as support. A further daily-ETF stress-rebound card has a low prior.
- open questions: Untested: a joint drop defined on the bond side (a yield jump) or a measure of volatility-target leverage; neither is loadable.
- related: H-0041, H-0046, H-0050, H-0131

## H-0169 – Trend-follower deleveraging spillover - after a big loss day of a replicated CTA book, trade against the trend in 18 ETFs that did not lose, hold 5 days

- family: `trend-follower-deleveraging` · mechanism: flow_structural · instruments: eighteen ETFs in equity, bond, commodity and currency sectors; after a big loss day of a replicated trend-following book, non-losing ETFs traded against trend
- outcome: rejected at G1 on the placebo percentile: right-signed but well under the bar, gross under cost, latest third negative; book not run
- lesson: A small spillover in the predicted direction, not distinguishable from placebos and below cost. The shape does not fit the claim: the gain was present in the first sessions, gone or negative by two weeks, and weakened steadily to the latest third, when trend-following assets were largest. That reads as a one-day reversal after stress, not a multi-day de-risking flow, so the card's own kill conditions apply. Events are many but sit on a few hundred shock dates.
- avoid: Do not refile with other lookbacks, thresholds or replicated books; same trial. Do not call this a reverse stress rebound until a split by side exists.
- open questions: Not reported: split by long-trend and short-trend bystander and by sector. Real CTA positions are not loadable, so the replication is the weak link.
- related: H-0050, H-0046, H-0041, H-0070

## H-0170 – Real-yield news into equity cash-flow duration, learned - LIQ-500 long-only EW core, 5 sessions in the top fifth of a LightGBM duration x TIPS-shock score

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: liquid US stocks (LIQ-500), top and bottom fifth of a gradient-boosted score on dividend yield, book-to-market, profitability and growth crossed with the real-yield (TIPS) shock, held a week
- outcome: rejected at G1 on the mean abnormal return: marginally wrong-signed, below the same stocks on shifted dates (placebo mean positive), gross about zero, the three thirds disagreed in sign
- lesson: Real-yield news mapped through valuation duration produced nothing: picks did no better than the same stocks on ordinary dates and horizons disagreed in sign. Many events but only a few hundred shock dates, so the cloud was about as wide as cost; yet the point estimate sat at zero, not near a bar. The ridge control never ran (K-0135). The macro-shock passes (K-0206) used credit or funding mappings; a discount-rate mapping failed, so those passes look more like trial count.
- avoid: Do not refile with another real-yield threshold, breakeven or nominal yield, or other duration proxies; same shock, same mapping. Do not add stock past-return or volatility features: that rebuilds reversal.
- open questions: Not reported: split by shock direction and by tail. The family has many trials; a new card needs a new information source, not a new mapping.
- related: H-0116, H-0129, H-0154, H-0162, H-0126

## H-0171 – VIX jumps unwind crowded crypto leverage, plain rule - top-30 Binance perps dollar-neutral, short high / long low 7-day funding within BTC-beta halves, hold 5 days

- family: `crypto-flight-to-quality` · mechanism: cross_asset_information · instruments: top liquid Binance USD-M perps, dollar-neutral books on VIX-jump days: short high, long low recent funding within beta halves, held five days
- outcome: rejected at G1 on the mechanism test: too few shock dates scored, none in the first third of dev, no gain over placebos; strategy not run
- lesson: Mostly a cannot-tell. The plain rule was scored on fewer than a dozen shock dates against a forecast of dozens, none in the first third of dev, which holds the early-2020 crash, the most informative dates. Cause unverified (inferred: thin perp panel or funding and beta eligibility in 2020, or the book-opening rule), not a model warm-up. On the scored dates the funding sort did no better than on random dates, gross was below zero, a small one-day gain reversed by ten days. The placebo bar lay above cost, so a real effect could hide.
- avoid: Do not refile with a lower vix_shock, shorter funding_days or another threshold to manufacture dates: a second trial of the same idea. Do not read the right-signed latest block as support; it is a handful of dates in one episode. Do not file before listing, from the view start, the dates on which enough perps have funding and beta to open a book.
- open questions: Whether funding crowding is unwound after a US volatility shock is still untested at useful power: the 2020 stress dates never entered. A new card needs a window or universe that provably produces books on dozens of shock dates, the unconditional funding sort on the same dates as control, and a leg split. Slower horizons and a crypto-native stress trigger are untested.
- related: H-0166, H-0039, H-0081, H-0130, H-0124

## H-0172 – Sun-Thu home-week closure fade in Israel and Saudi country ETFs - fade the Thursday US-hours move while the home exchange stays shut through Friday, hold Friday open to Monday close

- family: `etf-premium-arbitrage` · mechanism: liquidity_provision · instruments: Israel and Saudi country ETFs, fade the Thursday US-hours move while the home exchange is shut, 2008 to 2020
- outcome: parked after BLOCKED_DATA: no free source reaches the dev window for the Tel Aviv and Tadawul calendars; no verdict
- lesson: No verdict on the idea. A calendar dataset from a library is only as long as the library's history, and a reconstruction would put silent look-ahead into the flag that sets entry and exit, so the Archivist refused it. The card's premise about the Saudi weekend was also wrong before the middle of 2013. The mechanism (closed-underlying overreaction reverting at the home reopening) passed once in H-0133 on Asia-Pacific holidays and was a near miss as a long-side tilt in H-0161.
- avoid: Do not hard-code the Sunday to Thursday week with date literals to get around the data: G0 forbids it and the weekend changes make it wrong in places. Do not ask for a calendar dataset without checking that a free source reaches back to the dev start.
- open questions: Untested: more closure dates through a wrapper whose home calendar is already loadable (the exchange-holiday dataset), or Israel and Saudi only if a verified calendar from 2008 appears. The ordinary-day control for the wrapper effect is still unreported (K-0205).
- related: H-0133, H-0161, H-0157, H-0037

## H-0173 – Oil-specific shocks into country equity ETFs - after a large 5-day WTI move net of world equities, long the most oil-exposed country ETFs and short the least in the shock's direction, hold 5 days

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: about thirty single-country equity ETFs, long high and short low oil exposure after a WTI shock
- outcome: rejected at G1: right-signed average, but below the 95th placebo percentile and gross only matched cost
- lesson: The oil underreaction of H-0114 did not reproduce cleanly in a second cross-section. Both legs were marked, so the placebo mean was near zero and beta is no excuse; the average was right-signed but inside the placebo cloud, and gross only matched the round trip, so a real effect would net about nothing. Earliest third wrong-signed, later two positive. The response was there within a week and gone or reversed by two weeks. Several ETFs share each date, so the independent evidence is event dates over a few oil episodes. The H-0114 pass is most likely US-specific or luck.
- avoid: Do not retune shock_z, n_leg or the exposure window, relist a subset of exporters or importers after seeing which carried it, or flip the sign. No further oil or commodity cross-section under this family without a new information source.
- open questions: The requested split by shock sign and by leg was not reported by the gate, so which side carries the small positive average is unknown. Not tested: exporters only, a long-only tilt on a core, an episode split. Prior for more oil cards is low.
- related: H-0114, H-0056, H-0132, H-0116, H-0119

## H-0174 – Korean retail pump fade - after a Korea-specific Upbit KRW volume surge with a Binance up-move, short the coin's Binance perp vs a BTC/ETH hedge, hold 5 days

- family: `segmented-venue-premium-transmission` · mechanism: flow_structural · instruments: Binance perps of mid-cap coins listed on Upbit, short after a Korea-specific volume surge, BTC/ETH hedge
- outcome: rejected at G1: short side right-signed but below the 95th placebo percentile, gross under cost, one block positive
- lesson: Not a clean refutation, nothing to build on. The pooled fade was right-signed against a negative placebo mean (same coins on shifted dates rose in the boom) but stayed inside a wide cloud and gross fell short of cost. Only the latest third, the 2022 bear, was positive; the earlier two were wrong-signed (pump continuation in 2021, the card's named rival). A short of a high-beta alt against an equal-notional BTC/ETH hedge gains in a bear from beta alone (K-0074). The Korea-specific control was not reported, so the segmentation claim is untested.
- avoid: Do not lower the threshold for more events, retune hold_days, or flip to a long after the surge: the sign would be chosen from dev. Do not refile Upbit-Binance premium or volume gaps under a new family; with H-0076 it is the same channel in one boom-and-bust window.
- open questions: Untested: the Korea-specific against global surge control, a beta-scaled hedge, a split by market regime, delisted Korean coins (missing, bias against the short). A new card should say why a daily lag would exist.
- related: H-0076, H-0125, H-0071, H-0039

## H-0175 – Slow closed-end fund catch-up, pooled across seven fund classes - long a CEF after a 2-sigma 5-session shortfall vs its beta-adjusted ETF anchor, short the anchor, hold one month (21 sessions)

- family: `etf-premium-arbitrage` · mechanism: liquidity_provision · instruments: 44 closed-end funds in seven classes, long after a shortfall vs an ETF anchor, short the anchor, one-month hold, 2001 to 2020
- outcome: rejected at G1: mechanism test and bootstrap bound passed, but net Sharpe stayed far below the absolute floor
- lesson: The slower hold kept the event-study pass but did not make a strategy. The abnormal return was already at its size after about a week and did not build further, so a one-month hold harvested no more than the five-session cards and only diluted it against book volatility. The anchor short lost money and the long leg alone had a higher Sharpe than the hedged book: the hedge cost more than it protected. The earliest third was strongest on few events; later thirds were smaller but positive.
- avoid: Do not refile this event with another hold, z_entry, slot weight, fund class or anchor map to push Sharpe over the floor: it is the fourth book on the same events (H-0077, H-0078, H-0079, H-0175) and the book design is used up. Do not read the pass as a tradable edge (K-0027, K-0064), and do not file it under a new family.
- open questions: Untested: the long leg alone as a tilt on an always-invested core judged against the same core (K-0153, K-0027); an ordinary-day control for the event; fund discounts from net asset values (not loadable). The fund list leans to survivors (K-0102).
- related: H-0077, H-0078, H-0079, H-0037

## H-0176 – Volatility-target de-risking cycle in asset-class ETFs, learned - 28 ETFs long-only, monthly 2-month sleeves, LightGBM on drawdown x vol direction x vol elevation

- family: `trend-follower-deleveraging` · mechanism: liquidity_provision · instruments: 28 liquid US ETFs (equity, bond, commodity, currency), long-only monthly sleeves
- outcome: rejected at G1: entries averaged below the same ETFs on shifted dates, gross a fraction of cost; book not run
- lesson: The de-risking-cycle claim did not show. Top-fifth entries of a gbm score on drawdown, volatility direction and volatility elevation earned a tiny positive average, below the same ETFs on shifted dates, so the picks mark ETFs that do well in any month, not a timing state. Gross was a fraction of round-trip cost, far under the card's own forecast. The gain was largest near a month and gone by the primary horizon; the thirds disagreed and the first was nearly empty from warm-up. The by-state split and the ridge control the card relied on never ran, so the sign-flip claim itself is untested.
- avoid: Do not refile with another hold (the one-month horizon that looks largest is a descriptive pick, not a claim), other leaves, top fraction or volatility windows: same ETFs, same monthly dates, a new trial each. Drawdown from the one-year high is the 52-week-high gap of K-0184, and r12_1 is plain momentum (K-0195); they are not new inputs.
- open questions: The judge cannot output a by-state split (K-0135), so make the state the event: entrants only in the post-peak state, against same-ETF placebos. Never reported: the plain linear sort and the beta gap of picks against peers.
- related: H-0169, H-0143, H-0099, H-0168, H-0041, H-0003

## H-0177 – Cross-asset time-series momentum on a 60/40 core - monthly, SPY tilted by the past year of Treasury (IEF) excess return, IEF tilted against the past year of SPY excess return, SHY absorbs the rest

- family: `cross-asset-momentum` · mechanism: cross_asset_information · instruments: SPY, IEF and SHY, monthly always-invested tilt on past cross-asset excess returns; near-cash Treasury ETFs as peers
- outcome: rejected at G1 mechanism test: events earned less than the same events on shifted dates, gross far under cost; strategy never run
- lesson: The slow-capital claim (past bond returns lead equities, past equity returns lead bond excess returns) left no trace in the SPY/IEF time series: the placebo mean sat above the event mean, the first week was about zero, and the quarter horizon was negative, the opposite of the months-long build the card required. The first block held only the 2007-2008 crisis months (inferred from its few events) and was wrong-signed. The bar is above cost, so a tiny effect is unresolved, but nothing leans toward one. Dev is mostly falling yields, so the bond leg also fought a strong unconditional bond return. The book was never simulated.
- avoid: Do not retune lookback_days, the tilt size or the cash proxy, and do not refile as bond-to-equity or equity-to-bond time-series momentum on SPY/IEF, TLT, AGG or another equity-bond pair: same events, one trial. Do not add a trend or volatility conditioner (H-0003, K-0005). With H-0087, neither the country cross-section nor the US time series of this claim has beaten its placebo.
- open questions: The paper's claim is across many countries; one US pair gives few independent bets (K-0026). Only a many-market time-series design with an always-invested control could add information; the prior is low.
- related: H-0087, H-0178, H-0003, H-0001, H-0041

## H-0178 – Macro-trend pass-through into stock exposures, learned - LIQ-500 long-only, monthly 2-month sleeves of the top fifth of a LightGBM score on rate, oil and dollar betas x the factors' own trends

- family: `cross-asset-momentum` · mechanism: cross_asset_information · instruments: liquid US stocks (LIQ-500), long-only top fifth of a gbm score on rate, oil and dollar exposures crossed with factor trends
- outcome: rejected at G1 mechanism test: entries averaged slightly positive but below the same stocks on shifted dates, and gross fell just short of round-trip cost; strategy never run
- lesson: The card's own named risk materialised: the placebo mean was above the event mean, so the score picked stocks that earn on any date (static exposure identity), not a rotation with the macro trend. The first third was near zero, the middle carried the average, the latest was wrong-signed, and nothing built toward longer horizons. The placebo bar was far above cost, but the event sat below the placebo mean, so this is a measured null, not a power problem.
- avoid: Do not file another stock sort on estimated rate, oil, dollar or credit exposure, keyed to a shock week or to a slow trend, without a new information source. Do not make a gbm interaction the claim without a ridge-on-products control, and do not forecast gross from literature spreads, since the same-stock placebo absorbs them.
- open questions: Untested: use of the trend-by-exposure interaction by trend sign, a market-beta-neutral top fifth (K-0074), the ridge on the three products as primary claim, and a time-series form on the factors themselves (that is H-0177's idea, not this one).
- related: H-0087, H-0177, H-0116, H-0114, H-0119, H-0170

## H-0179 – FX delayed overshooting - six G10 currency trusts, monthly dollar-neutral: long the 2 whose home 10y yield rose most over 3 months, short the 2 that fell most, 2-month cohorts

- family: `fx-delayed-overshooting` · mechanism: cross_asset_information · instruments: six G10 currency trusts, signal from 10-year yield changes, monthly extremes marked
- outcome: rejected at G1 mechanism test as a near miss: right-signed, gross above cost, percentile just under the bar; strategy never run
- lesson: The strongest slow cross-asset result in this batch: currencies whose home yield rose most kept outperforming those whose yield fell most, building from the first week to a quarter (the card's shape condition held), positive in every third, and the placebo mean near zero says it is not just currency identity. But the percentile missed and the placebo bar lay above cost, so this is a coin flip (K-0034), not a refutation or a find. Middle third strongest, latest weakest (K-0060). The marked currencies are single extremes against raw peers, so carry and risk-on beta are not separated (K-0074): yield risers tend to be higher-beta currencies, fallers funding currencies. Inferred, not tested.
- avoid: Do not retune lookback_months, hold_months or the currency list, add the Swedish trust, or swap the yield series to lift the percentile: a near miss re-run is a new trial on the same dates. Do not refile as yield-change carry, rate-news momentum or yield-differential momentum on the same trusts under another family name, and do not blend with currency value (H-0062) to rescue it.
- open questions: Separate delayed overshooting from carry and beta: legs matched on carry and equity beta, or a split by side. Report the book next to the event study (K-0112). ETFs have no forward data, so G4 is the ceiling.
- related: H-0062, H-0087, H-0088, H-0070, H-0177

## H-0180 – Network adoption not yet in the price - Binance spot top-50 long-only, monthly 6-month cohorts of coins whose on-chain active-address growth most exceeds what their own price run implies

- family: `crypto-network-adoption` · mechanism: behavioral · instruments: Binance spot top-50 coins, on-chain active-address growth net of own price run, monthly thirds
- outcome: rejected at G1 mechanism test: under the percentile bar and only one positive block of two required; strategy never run
- lesson: Coins whose user base grew faster than their price ran beat the middle third on average, building with the horizon, and the placebo mean was slightly negative, so unlike earlier crypto sorts (K-0128, K-0184, K-0196) this is not plain coin identity. But the events sit on only a few dozen dates, the placebo cloud was far above cost, the first third was empty (eligibility needs seasoned address history, K-0163), and the gain came from one stretch while the latest third lost: a boom-era result in one cycle (K-0006). Cannot tell, not refuted. The pooled mean also includes the bottom third, which spot cannot short, and no side split was reported.
- avoid: Do not retune lookback_days or hold_days, or swap in transactions, new addresses or active senders on the same coins: same events, new trials. Do not read the positive middle block as support; one boom stretch cannot count as two blocks. Do not file a long-only alt basket without saying what it earns beyond alt beta in a bear market.
- open questions: Needs more than one cycle, a larger eligible set (the community tier lacks several large coins), a control matched on prior price run, and a top-versus-bottom split.
- related: H-0085, H-0058, H-0135, H-0144, H-0004, H-0082

## H-0181 – Slow S&P 500 change reversal held for a year - LIQ-500, long liquid stocks just deleted from the index, short just-added ones, equal slots hedged dollar-neutral with the other members, 12-month hold

- family: `index-inclusion-price-pressure` · mechanism: flow_structural · instruments: LIQ-500 stocks: long just-deleted, short just-added S&P 500 members, year-long hold, hedged
- outcome: rejected at G1: net Sharpe about zero and bootstrap bound below zero; the sixty-session event study sat at the placebo bar
- lesson: The slower horizon did show a larger average at sixty sessions than at twenty-one, with a placebo mean below zero. But nearly all of it came from the middle third of events; the earliest and latest thirds were about zero, which the card itself named as decay, not support. In the book the deletion (long) leg earned and the addition (short) leg lost about as much, so gross was near zero. A few dozen events a year at small fixed slots cannot turn a per-event gap into an annual gain. Reading (inferred): one episode of deleted-stock recovery, not a standing flow effect.
- avoid: Do not file another S&P 500 change card on these same events with a different hold, slot size or hedge: three horizons now give two near misses and a flat book. Do not short additions; they kept rising and that leg lost.
- open questions: The deletion leg alone as a tilt on an always-invested core was never run. Not separated: acquisition deletions, a control matched on prior-year return, the middle block's regime. State the expected annual gain of the book and the latest third.
- related: H-0017, H-0022, H-0018, H-0113

## H-0182 – Overextension vs diffusion in asset-class trends, learned - 47 cross-asset ETFs, long-only 60/40 sleeves, 60-session tranches of the top fifth of a LightGBM score on 3-year overextension x trend

- family: `long-term-reversal` · mechanism: behavioral · instruments: liquid US-listed asset-class ETFs (equity, bond, commodity, currency), long-only in risk and defensive sleeves
- outcome: rejected at G1 mechanism test: new top-scored entrants earned slightly less than the same ETFs on shifted dates, wrong-signed in all three dev blocks; book not run
- lesson: The overshoot-and-diffusion life-cycle claim showed nothing: ETFs the gbm ranked high (continuing trends not yet stretched, or cheap ones that stopped falling) did no better than the same ETFs on arbitrary dates, and slightly worse, at every horizon. Events were plentiful and the placebo bar was above cost, so this is a measured null, not a power problem. The sign was wrong in every era, so there is no decay to rescue. The first block is thin from warm-up. No ridge control was reported, so whether a linear value-plus-momentum sum does better is unknown.
- avoid: Do not refile this ETF sort with other leaves, tree counts, top fractions, sleeve weights or windows: same ETFs, same dates, a new trial each. Multi-year overextension is the country reversal of H-0060, and H-0143 and H-0176 ended the same way; adding trend makes it momentum, not a new mechanism.
- open questions: Make the state the event: entrants only when an ETF is far above its multi-year average after a strong run, against same-ETF placebos, both sides marked in one sleeve. The plain linear sort was never reported.
- related: H-0060, H-0143, H-0176, H-0087, H-0062, H-0088

## H-0183 – Term-premium duration timing on a 60/40 core - bond sleeve in TLT when the 10y-3m Treasury slope is above its trailing 5-year median, in SHY when below, 12-month monthly cohorts

- family: `bond-term-premium-timing` · mechanism: risk_premium · instruments: TLT against SHY as the bond sleeve of a sixty-forty SPY/IEF core; IEF, SPY, LQD unmarked peers
- outcome: rejected at G1: with both legs marked, the abnormal return was barely positive, below the placebo percentile bar, and gross was a small fraction of cost; strategy gates never ran
- lesson: A steep-versus-flat slope state did not separate TLT from SHY beyond what shifted dates earn. The average was near zero, gross far under cost, and it did not build toward the long horizon as a slow premium should. Early third flat, middle positive, latest wrong-signed (K-0060 kill condition). Few independent slope regimes in 2003-2020 and overlapping events widen the cloud, but the point estimate was at zero, so this is a null, not a near miss. Inferred, untested: after 2008 the bill rate was pinned at the floor, so the slope reflected policy, not duration compensation.
- avoid: Do not retune median_months or cohort_months, switch to T10Y2Y, or refile the same TLT-versus-SHY slope bet with a different window: same events, one trial. A pass in the other cohort-based variants of this family would not be independent of this event set if it marks the same TLT/SHY legs on the same monthly dates.
- open questions: Untested: slope outside the zero-lower-bound years, a term-premium estimate instead of the raw slope, a carry or roll-down version, and the tilt as a book against the core (never judged). H-0184 shares this sleeve and cohort machinery; only its information source is new.
- related: H-0184, H-0061, H-0177, H-0087, H-0038, H-0127

## H-0184 – Treasury duration-supply surge and the term premium - 60/40 SPY/IEF core whose bond sleeve sits in TLT after a surge in long-coupon auction sizes, in SHY after a cut, 12-month monthly cohorts

- family: `bond-term-premium-timing` · mechanism: risk_premium · instruments: TLT/TLH against SHY/IEI inside a sixty-forty SPY/IEF core, by auction supply
- outcome: rejected at G1: positive and above cost, but under the placebo percentile bar; strategy gates never ran
- lesson: The supply-surge claim had the right shape: small at one week, larger toward a quarter, positive in every third, the latest not weaker. But placebos with the same sides already earned most of it (long over short duration is a standing premium in a falling-rate sample, and surge months outnumber cuts), so the event sat inside a wide cloud. This is a cannot-tell, not a null: few independent supply cycles, four legs sharing each date. A pass would not separate supply from recession and rate cuts, as the card warned.
- avoid: Do not refile with other supply_cut or base_years values or other duration legs on the same month-ends: same events, one trial. Do not read the unconditional long-duration drift of the dev years as a supply effect.
- open questions: Untested: supply net of central-bank purchases (not loadable), a design whose same-side placebo mean is near zero, and a stock-versus-flow contrast of the supply measure. H-0183 used a price state for the same claim and was a null at zero; this information source did better in shape but not in power.
- related: H-0183, H-0038, H-0127, H-0164

## H-0185 – Breakeven-inflation reversion in TIPS vs nominal Treasuries - weekly 52-week cohorts, long TIP/SCHP and short IEF when the 5y breakeven sits 1 sd below its 3-year mean, the reverse 1 sd above

- family: `tips-breakeven-reversion` · mechanism: risk_premium · instruments: TIP and SCHP against IEF, market-neutral, by the five-year breakeven
- outcome: rejected at G1: small positive average inside the placebo cloud, earliest third wrong-signed; strategy gates never ran
- lesson: A breakeven far from its own multi-year norm did not predict TIPS over nominals beyond what shifted dates earn. The average was small, the placebo mean about zero, the cloud wide against it, and it was flat at short horizons and built only toward a quarter. The earliest third, probably the 2008 liquidity episode (inferred, dates not reported), was wrong-signed: cheap TIPS got cheaper, the risk the card stated. TIP and SCHP share each date and breakeven regimes are few, so events overstate independent evidence. Null-leaning, but the bar was above cost, so a small effect is not excluded.
- avoid: Do not retune lookback_days or the one-sd entry, or add other TIPS funds on the same dates: same events, one trial. Do not call this a liquidity-premium test while TIPS accrual and duration differences are not matched.
- open questions: The card's side split (cheap side alone) was to come from Builder diagnostics and is not in the gate output, so the liquidity reading is untested. Also untested: the post-2010 years alone, a real-yield or liquidity-spread state instead of the raw breakeven, and an inflation-swap measure (not loadable).
- related: H-0183, H-0184, H-0129

## H-0186 – Linear short-term momentum in liquid crypto perps, learned - top-30 Binance perps dollar-neutral, walk-forward ridge on 1-28 day returns, daily 5-day cohorts

- family: `short-term-momentum` · mechanism: behavioral · instruments: top liquid Binance perps, dollar-neutral daily cohorts, walk-forward ridge on past returns, 2020-2022
- outcome: rejected at G1 mechanism test: entries far below the placebo percentile bar, gross a fraction of cost, first block empty (warm-up), 2021 block wrong-signed; strategy not run
- lesson: First scored plain linear continuation claim in liquid perps, and a null with the placebo mean near zero, so not coin identity but absence of timing content. The placebo bar lay above cost: only a large effect could show, and gross was far under cost. The boom block went against continuation and the bear block for it, the cycle (K-0006), not a stable sign. Horizons were mixed, with no build toward a week. With K-0119, daily-to-weekly own-return sorts show neither reversal nor continuation here.
- avoid: Do not refile with a shorter or longer horizon, other leg fractions, lookbacks or features: same dates, new trials. Do not add a gbm, volume- or funding-conditioned interaction on top of this score; its main effect is now measured as absent (K-0182). Do not read the positive 2022 block as continuation: one bear block of one cycle.
- open questions: Ridge coefficients and side split never reached the gate output (K-0135, K-0207). A fixed rule without a model fit would keep the empty 2020 block (K-0163), at the price of fixing the lookback in advance. Untested: BTC alone, news-conditioned own-price events.
- related: H-0134, H-0124, H-0029, H-0039, H-0081, H-0135, H-0144

## H-0187 – Daily stop-cascade breakout on Binance perps - top-30, follow the first close outside a quiet 20-day range (coin-specific, volume-confirmed), BTC-hedged, hold 3 days

- family: `stop-cascade-breakout` · mechanism: flow_structural · instruments: Binance USD-M perps, liquid top coins on daily bars, long/short first close outside a quiet range, BTC-hedged, short hold
- outcome: rejected at G1: positive and about equal to cost, but below the placebo percentile bar, which itself lay above cost
- lesson: Daily breakouts from quiet ranges did not show the forced-flow cascade: almost nothing the session after the break, larger at five days and larger again at ten, the shape of slow drift, not stops firing in a burst. At the primary hold the average was positive but inside the same-coin placebo cloud and about cost. Earliest third strongest, later thirds positive, none reversed. A small effect is unresolved, not excluded; the 15-minute version (H-0063) was front-loaded, this one is back-loaded.
- avoid: Do not refile with the longer holds or wider ranges that looked better in the horizon profile: that is dev-selected and a new trial on the same events. Do not relabel as Donchian, range-expansion or volatility-squeeze breakout on the same perps.
- open questions: The slow build may be beta or coin identity, not breakout timing: the placebo at the long horizons and a beta-matched control were not reported. Untested: a split by breakout side, by BTC direction, and a market-wide breakout day versus a single-coin one. A different card would need a new information source, not another range parameter.
- related: H-0063, H-0135, H-0186, H-0142

## H-0188 – No-news residual reversal at the monthly horizon - S&P 500 beta-neutral, long peer-adjusted 21-session losers / short winners that had no 8-K earnings release in the month, monthly rebalance

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: S&P 500 members, monthly beta-neutral long/short: long peer-adjusted one-month losers, short winners, only names with no 8-K earnings release in the formation month, 2005-2020
- outcome: rejected at G1: right-signed, but under the placebo percentile bar and gross well under round-trip cost
- lesson: The monthly no-news, peer-adjusted reversal is small, not absent. It beat the same-stock placebo mean but not its upper bar, and the bar sat just under cost, so this is a measured miss, not a power problem. Cutting turnover by holding a month did not lift gross enough: H-0030's slow-build argument did not rescue the idea, and the profile grew only modestly with horizon. The earliest third, with 2008-2009, was clearly wrong-signed (reversal books lose in crises); the later thirds were positive, the latest strongest, the reverse of K-0060.
- avoid: Do not refile this sort at another horizon, peer count, leg size or news filter in the S&P 500 or LIQ-500: the gap to cost, not significance, is the problem (K-0044, K-0053). No taker book on it.
- open questions: Not separated: whether the peer adjustment or the no-news filter added anything over plain monthly reversal (no plain control), and whether the first-third loss is the 2008-2009 crisis alone (no per-episode split). Less-covered names, where a concession may be larger, are not loadable. The brief's 1-5 day window in large-cap single stocks is now answered on this mechanism at both ends.
- related: H-0030, H-0007, H-0029, H-0094, H-0117

## H-0189 – Earnings-season beta premium - LIQ-500 long-only weekly, top beta quintile in predicted peak 8-K release weeks, bottom beta quintile otherwise, hold 5 days

- family: `macro-announcement-premium` · mechanism: risk_premium · instruments: LIQ-500 stocks, long-only weekly rotation: top beta quintile in predicted peak 8-K release weeks, bottom beta quintile in other weeks, against SPY total return, 2004-2020
- outcome: rejected at G1: event study passed, but net Sharpe missed the margin over SPY and the bootstrap bound was below zero
- lesson: The high-minus-low beta gap in predicted earnings weeks exists at event level, but the book could not use it. Gross Sharpe was barely above SPY's, the active return was smaller than the cost drag, and the book was almost always invested with a small tracking error, so there was little to earn. The event study scores both legs; the book holds the low-beta quintile most of the time, a different claim the mechanism test never covered. The gap was concentrated in the earliest third (which includes the 2009 rebound, when high beta led, K-0074) and thin later (K-0060); the first session was negative and the effect built over days.
- avoid: Do not retune beta lookback, peak fraction, quintile size or rotation timing, nor add a firm-level reporting filter: these are neighbors of the same book. Do not credit a pass to the season clock when the off-peak leg is a static low-beta book; the family now carries the heavier trial count of K-0089.
- open questions: Untested: a static low-beta quintile as control, a peak-week-only overlay on an always-invested core with the same average exposure (K-0027, K-0153), and the latest third alone. Beta-clock cards (month turn, Fed cycle, earnings season) now all share the early-heavy pattern; a new card would need a different information source, not a fourth clock.
- related: H-0042, H-0045, H-0016, H-0025, H-0023, H-0098

## H-0190 – Quant-crowding unwind rebound, learned - LIQ-500 long-only weekly top fifth of a LightGBM 5-day score on value, momentum, quality and low-vol exposures x the week's style-composite and market moves

- family: `trend-follower-deleveraging` · mechanism: liquidity_provision · instruments: liquid US stocks (LIQ-500), gradient-boosted score on style exposures crossed with style-unwind and market states
- outcome: rejected at G1 on the placebo percentile: positive average, gross barely covered cost, but inside the same-stock placebo cloud; book never run
- lesson: No visible deleveraging concession. In unwind weeks the picks beat peers slightly, but gross was about the size of cost and a small fraction of the card's own forecast, and the same stocks on shifted dates earned a little too. The average grew with the horizon out to a month, the shape of slow style drift, not a concession absorbed in days. The earliest block was strong on few events, the middle about zero, the latest small and positive. Only a few dozen unwind weeks carry the evidence, so the cloud was wider than cost: a small effect is unresolved, but nothing points to the large one the card needed.
- avoid: Do not refile with another unwind threshold, lookback, exposure set, top fraction or hold to get more weeks or a longer horizon: same weeks, new trial. Do not read the strong earliest block (few events) or the growth with horizon as support. Do not name a new forced-selling card deleveraging without saying who sells and how their book is observed.
- open questions: Never reported: the ridge control, the split by market-move state, the split by side. Cleaner: make the market-neutral unwind week the event and compare plain quality and low-volatility entrants with same-stock placebos.
- related: H-0169, H-0176, H-0099, H-0112

## H-0191 – Post-split ex-date demand drift - LIQ-500 market-neutral, long stocks the session after their forward-split ex-date, hedged with the other members, hold 5 days

- family: `split-nominal-price-demand` · mechanism: behavioral · instruments: liquid US stocks (LIQ-500): the split stock from the session after its forward-split ex-date, against the other members, about a week
- outcome: rejected at G1 mechanism test, book not run: split stocks' abnormal return was below zero and below the placebo mean, wrong-signed in all three dev blocks; enough events, so not a power problem
- lesson: No post-ex-date demand drift in large liquid stocks: split stocks lagged the other members over the first days and the latest, thinnest block was the worst. Split stocks are past winners, so the sign reads as give-back, not drift; the one positive horizon was the longest, the generic slow-drift shape. The card's own decimalization and fractional-share decay reading fits, but blocks cannot separate it from era. Clean test of a 1980s anomaly, not a bug: event count matched the forecast and G0 was clean.
- avoid: Do not re-propose post-split drift in LIQ-500 with another hold, ratio threshold or hedge set: the neighbour grid is the same evidence. A long-only variant is not new: the sign was wrong, not just small.
- open questions: Untested: reverse splits, lower-priced or less liquid stocks (not loadable), and a control matched on prior return to separate winner give-back from a split effect.
- related: H-0014, H-0067, H-0068, H-0011

## H-0192 – Earnings news at the 52-week anchor - S&P 500 cap-weighted core, 5-day overweight after large positive 8-K reactions closing near the 52-week high, zero weight at the low

- family: `52-week-high-anchoring` · mechanism: behavioral · instruments: S&P 500 cap-weighted core plus 5-day overweight after large positive earnings reactions near the 52-week high
- outcome: rejected at G1: mechanism cleared the placebo bar narrowly and the book beat SPY with a reliable bound, but the Sharpe margin stayed under the fixed bar
- lesson: Conditioning the release-reaction drift on nearness to the 52-week high gave an event set that behaves like plain reaction drift (positive in every third, slow build to a month, thin sleeve), with no visible anchoring increment; the judge cannot split the two. The tilt was too small to move the Sharpe margin, and net active return was smaller than the cost drag, which was several times the Scout's own arithmetic. That points at core upkeep (monthly proxy-cap rebalancing, index changes), not the tilt, but no core-only control exists (K-0153).
- avoid: Do not enlarge tilt_w, the overweight cap, band or z_min to close the margin (the H-0033 path: new trials, same events). Do not file another release-reaction conditioner (distance to high, size, ownership) as a new family (K-0083, K-0143).
- open questions: Whether the anchor adds anything over plain reaction drift is untested: no card reports the plain-drift average on the same S&P 500 events. A core-only run (K-0153) would show how much of the cost drag and active return belongs to the core. Negative-side events (zero weight at the low) were never reported separately.
- related: H-0033, H-0028, H-0031, H-0083, H-0011, H-0135

## H-0193 – Conviction-sized insider purchases - LIQ-500 market-neutral, long stocks whose trailing 91-day open-market insider buying first crosses $500k, liquid-basket hedge, hold 5 days

- family: `insider-purchase-information` · mechanism: behavioral · instruments: LIQ-500 stocks, market-neutral 5-day slots after large insider buying, liquid-basket hedge
- outcome: passed G1, rejected at G2: threshold neighbours did not hold and nearly all the return came from the earliest third of dev
- lesson: The pass is an early-era effect, most likely the 2008-2009 crisis and rebound when insider buying clustered in beaten-down stocks against a hedge of mega caps, not a stable information effect: the average fades from large to negative across the thirds and the threshold has no monotone dose-response (a lower and a higher cut both fail), so purchase size is not what pays. The long leg carried the book and the hedge lost, so a beta gap is not excluded (K-0074). Random entry lost heavily, so that bar was easy. The S&P 500 variant did not weaken, so it is not a LIQ-500 artifact.
- avoid: Do not retune the dollar threshold, the 91-day window or the hold to find a stable neighbour. Do not read the G1 pass as evidence of informed buying: it is one era. Do not refile the same crossing event with another hedge basket.
- open questions: A card that reports the effect by year, separates the 2008-2009 window from later years and matches the long leg to the hedge on beta and past return would show whether any information survives outside the crisis. The long leg alone as a tilt on a core was not tried.
- related: H-0012, H-0194, H-0011, H-0017

## H-0194 – Which insider purchases are informative, learned - LIQ-500, LightGBM ranks new purchase filings (size vs firm, routine buyer, sales, prior drop), long top half 5 days, hedged

- family: `insider-purchase-information` · mechanism: behavioral · instruments: LIQ-500 stocks, gbm-ranked new insider purchase filings, long top half 5 days, hedged
- outcome: rejected at G1 mechanism test, no book run: entries below same-stock placebos, wrong-signed in every usable block, gross negative
- lesson: A learned ranking of insider filings found no information in large caps after the 2008-2009 window. The best-scored filings did worse than average ones and the loss grew with the horizon, the shape of continuation. Not a power problem: the placebo bar lay below cost and events were plentiful. With H-0193 (a pass in the earliest era only) and H-0012 (no drift), the week after a purchase filing carries no tradable drift outside the crisis; a rule fitted on the crisis years did not carry forward.
- avoid: Do not add a feature (role, cluster, other sales), change top or n_estimators, or lengthen the label to rescue it. The ridge control named in the card did not run (K-0135), so do not claim the nonlinearity is what failed.
- open questions: Insider information may live in less-covered stocks or at monthly to quarterly horizons, not testable in LIQ-500 at this clock. A new card needs a new information source, not a better ranking of the same filings.
- related: H-0012, H-0193, H-0095, H-0104

## H-0195 – Absorbed overnight supply shock - LIQ-500, long no-earnings heavy-volume gap-downs that held the open, liquid hedge, 5 days

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: LIQ-500 US stocks: no-earnings, heavy-volume overnight gap-downs that closed at or above the open, long for five sessions against a liquid hedge basket (event study only, book not run)
- outcome: rejected at G1 mechanism test: right-signed but far below the placebo percentile bar, gross about equal to cost, only the earliest third positive; strategy not run
- lesson: Selecting the supply-shock footprint (gap at the open, abnormal volume, no earnings, session held the open) did not make the generic no-news reversal bigger than cost. The average was about the size of the cost and the placebo cloud was wide, so a small effect is unresolved but nothing suggests a hidden large one. The horizon shape was no concession absorbed over days: slightly positive on day one, about zero at three, larger only at ten. The earliest third, with the 2008-2009 crisis, carried the average, as K-0060 predicts. Events were far fewer than forecast.
- avoid: Another gap, volume, intraday-hold or no-news filter on large-cap droppers with a different threshold, hold or hedge: same event class as H-0030, H-0108 and H-0188, already counted in this family. Do not forecast events from a general gap-rate guess; count them on the series.
- open questions: The control the card asked for (the same gaps that continued lower intraday) is not run by the judge, so whether the intraday hold adds anything is unknown. Observed offering or block data (not loadable) would identify supply shocks directly, and less liquid stocks or crisis-only windows are untested. A new card needs one of those, not another filter on LIQ-500 prices.
- related: H-0030, H-0188, H-0108, H-0105, H-0094

## H-0196 – Buyback desks as buyers of last resort - LIQ-500 neutral, long no-news droppers that are net repurchasers in their open window, hedged, 5 days

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: LIQ-500 US stocks: no-news idiosyncratic droppers that are net repurchasers inside their open trading window, long for five sessions against a liquid hedge basket (event study only, book not run)
- outcome: rejected at G1 mechanism test: average just above cost but under the placebo percentile bar, nearly all from the earliest third
- lesson: The buyback bid did not make the no-news rebound larger than the generic one. Events were plentiful and matched the forecast, and the average just covered cost, but it sat inside the same-stock placebo cloud. The earliest third (2008-2009 crisis) carried more than the whole average, the middle third was negative and the latest about zero. The first session was negative, so no concession was absorbed on entry. That is crisis stress rebound (K-0084, K-0237), not corporate support; the card's own shape and era kill conditions were met or nearly met.
- avoid: Do not refile with another repurchaser cut (yield tercile, window bounds, z_min, slot count) or another no-news filter: same events, new trial. Do not read the large crisis block as support for the channel.
- open questions: The controls the card asked for are not run by the judge: the same drops in repurchasers during the blackout window and in non-repurchasers inside the window. Without them the channel is unseparated from generic reversal. Daily repurchase prints (not loadable) would identify the bid directly; the trailing yield from quarterly filings is stale when firms suspend buybacks in a recession.
- related: H-0195, H-0030, H-0108, H-0188, H-0019, H-0027, H-0086

## H-0197 – Last quarter's earnings reaction priced at the next release - LIQ-500 dollar-neutral, long/short by previous 8-K reaction, 5 sessions around the predicted release

- family: `post-earnings-announcement-drift` · mechanism: behavioral · instruments: LIQ-500 US stocks, dollar-neutral long/short by last quarter's 8-K release reaction, held for a week around the predicted next release (event study only, book not run)
- outcome: rejected at G1 mechanism test: a large wrong-signed average, below every time-shifted placebo and negative in all three dev blocks; events plentiful; strategy not run
- lesson: The opposite of the Bernard-Thomas claim showed up. Stocks that reacted strongly up last quarter lagged, and those that reacted down led, around the next release. The placebo mean was near zero and the placebo bar well under cost, so this is a measured result, not a power problem. The loss built from the release session to the end of the week and was flat after, so it is release-timed, not slow drift, and unlike most effects here the latest third was the most negative. Open: a silent sign inversion (G0 does not test sign), a beta gap between extreme winners and losers (K-0074), and a weekday-calendar date approximation that only adds noise.
- avoid: Do not flip the sign and refile as a rescue: a mirrored card is a new hypothesis that must name who is on the other side (raised expectations, guidance ratchet) and be counted as a new trial. Check the sign first. Do not tune leg_fraction or hold_days: the neighbour grid is the same events.
- open questions: Not reported by the judge: the split by leg (winners lagging versus losers leading), the beta of each leg, and by release season. A control matched on reaction history and run off the release window would show whether this is release timing or the identity of repeat extreme reactors (K-0185). Does it fit the winner give-back of H-0068, H-0091 and H-0191 (K-0234)?
- related: H-0136, H-0028, H-0031, H-0033, H-0023, H-0068, H-0091

## H-0198 – Reporting-cycle reversal concession, learned linearly - LIQ-500 long-only weekly top decile of a ridge 5-day score on reversal x pre-release window x news x vol; mechanism = interaction-only picks

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: LIQ-500 US stocks, long-only weekly top decile of a ridge score on five-day reversal crossed with a pre-release window, news and volatility, mostly invested
- outcome: rejected at G1 on the Sharpe margin: mechanism cleared at the margin, net book below SPY, bootstrap bound below zero
- lesson: The reporting-cycle interaction picks passed only at the bar: gross about equal to round-trip cost, placebo mean near zero, every third positive, the earliest the strongest. The effect was already full at one session, so it is front-loaded. As a book it died of cost and risk, not of the mechanism alone: weekly turnover took a large share of the gross edge, gross Sharpe was already below SPY, and a top decile of volatile losers carried a deep drawdown and a large tracking error against the index. A concession equal to cost cannot pay a long-only book that must beat the market.
- avoid: Do not retune pre_window, top or alpha, or add interaction terms, to close the Sharpe gap: near-neighbour trials of the same score. Do not read the marginal pass as proof that the cycle adds to plain reversal; the volatility term sits in the same interaction set.
- open questions: Not separated: the reporting-cycle term from the volatility term (one ridge with both), and the long leg as a tilt on an always-invested core (K-0153). A fix would need a much larger gross edge per entry or far lower turnover; the pre-release concession may need a maker's execution, not a taker's weekly book.
- related: H-0064, H-0115, H-0117, H-0097, H-0123, H-0107

## H-0199 – Activist 13D disclosure drift - LIQ-500, long a stock the session after an original Schedule 13D first names it as subject, liquid-basket hedge, hold 5 days

- family: `activist-13d-disclosure` · mechanism: flow_structural · instruments: liquid US stocks (LIQ-500) bought after an original Schedule 13D names them, liquid-basket hedge, one-week hold
- outcome: parked at the data stage, never implemented, no gate run: 13D subject role and acceptance time are not obtainable with the EDGAR fetcher
- lesson: No evidence on the mechanism: the card never reached a gate, so nothing here says whether disclosure drift exists in large caps. The lesson is about feasibility. A new stock-attached event dataset that hinges on the filing role and the acceptance time is only as feasible as the fetcher's access to filing headers, and that was not checked before the card was written. The card's own forecasts and its main stated risk (too few liquid-stock events to keep the sparse book invested) remain untested.
- avoid: Do not substitute a volume, price-jump or 13F proxy for the missing 13D flag to get the card running; that is the proxy mistake of H-0008 and H-0015. Do not refile the same idea with the same dataset until the fetcher can deliver role and time. Before proposing a new dataset, check that the fields it hinges on exist in sources the fetcher already reads.
- open questions: If the fetcher is extended the card can run as written. Unresolved: whether large caps have enough original 13D events on distinct dates, and whether the post-filing part is already priced on the filing session.
- related: H-0012, H-0034, H-0008, H-0015, H-0193, H-0194

## H-0200 – Insider buying relative to firm size - LIQ-500, weekly, long the top fifth of 91-day purchase value / market cap among new purchase filers, beta-scaled EW hedge, hold 4 weeks

- family: `insider-purchase-information` · mechanism: behavioral · instruments: LIQ-500 stocks, long top fifth of insider purchase relative to firm size, four-week hold
- outcome: rejected at G1: right-signed and above cost, but just under the placebo bar; strategy not run
- lesson: Insider purchase scaled by firm size and held four weeks was right-signed against a negative placebo mean (so not stock identity) with gross above round-trip cost, but fell just short of the placebo bar, which lies well above cost: a small effect is neither shown nor excluded. Earliest third (crisis years) strongest, middle third wrong-signed, latest positive but smaller. Nil in the first sessions and growing toward the longest horizon: slow drift, not a filing-week effect. Top-minus-bottom on raw returns carries a size and beta gap that the card itself put near the size of the effect; no split by side was reported.
- avoid: Do not retune top_frac or hold_weeks, or chase the longest horizon that looked larger (a hindsight pick). Do not refile with sales netted, officer role or another cohort fraction: a fifth purchase-size card is the same evidence (H-0193, H-0194). Do not read the right sign as support; the bar was not met and the beta gap was not neutralised.
- open questions: Is the top fifth alone better than size- and beta-matched peers (a tilt on an always-invested core, with a core-only control)? Does the latest-third positive sign hold in a by-year split? Less covered stocks are untested and not loadable. A card should pre-state the side split and a linear control as kill conditions.
- related: H-0193, H-0194, H-0012

## H-0201 – Quarterly index share-update pressure, rule-based - S&P 500, dollar-neutral 20 sessions before each quarterly rebalance, long largest pending share increases, short largest decreases

- family: `index-inclusion-price-pressure` · mechanism: flow_structural · instruments: S&P 500 members, dollar-neutral: long pending share increases, short pending decreases, held before each quarterly rebalance
- outcome: rejected at G1: net Sharpe under the absolute floor and the margin, bootstrap bound below zero. The mechanism test passed: event average above the placebo bar and cost, every third positive.
- lesson: With split-consistent share counts (the K-0168 fix) the H-0113 event claim got its first clean test, and it held up as an event: pending-update names beat other members at the rebalance close, above the placebo bar and above cost, with the latest third not weaker. But the gain arrived only in the second half of the window; the early horizons were flat. The book still failed: gross Sharpe was already below the absolute floor before cost, only the long leg earned while the short (pending-decrease) leg lost, so the card's own decrease-leg kill condition fired, and the book was in cash about two thirds of the time.
- avoid: Do not retune the window from this horizon profile: that is a dev-selected trial. Do not read the short leg's loss as proof that decreases do not fall (market drift, no side split: K-0218, K-0207). Do not rebuild the core as shares times unadjusted close (K-0168).
- open questions: A different design, not a variant: only the increase leg as a tilt on a split-consistent S&P 500 core with a core-only control (K-0153). Also untested: a beta-matched control and a side split. The check that marketcap over price tracks sharesbas was never run.
- related: H-0113, H-0181, H-0017, H-0022, H-0018

## H-0202 – BTC-led catch-up sized by expected catch-up - after a 3-sigma 1h BTC move, trade lagging top-10 alts in BTC's direction sized by beta*r_BTC - r_alt, hold 4h

- family: `btc-lead-altcoin-lag` · mechanism: cross_asset_information · instruments: Top-10 Binance altcoin perps, 15m, both BTC directions, 4h hold, 2020-2022
- outcome: rejected at G1: net result clearly negative, bootstrap bound of the mean net trade below zero, drawdown over the limit
- lesson: The owner-queued cure for H-0040's threshold dependence (size by beta-adjusted expected catch-up, trade both BTC directions) lost outright, so the sizing did not rescue the idea. Costs were a multiple of the gross per trade (derived: gross was positive but small), trades were plentiful, so this is not a power problem. A cost floor on the expected gap is not a profit floor: realised catch-up is only a small part of the beta-implied gap. Exposure was low, so the drawdown came from a few clustered BTC-jump episodes.
- avoid: Do not file more variants of this rule (other sizing caps, cost floors, leader thresholds, beta windows, holds, or an up-only or down-only split chosen after this result): the family already carries H-0040, this card, the owner's earlier LEAD variants and a post hoc grid, and each variant is another trial. Do not read a cost floor on the expected gap as evidence of net profit.
- open questions: Which side lost, and whether realised catch-up grows with expected catch-up, is unknown: the judge does not run the trade log (K-0193). The owner's forward test is the clean arbiter.
- related: H-0040, H-0074, H-0035, H-0063, H-0142

## H-0203 – Aggregate call-buying waves and speculative-stock pressure, learned - LIQ-500 dollar-neutral weekly, LightGBM 5-day score on stock speculativeness x Cboe equity call-volume surge

- family: `option-demand-pressure` · mechanism: flow_structural · instruments: LIQ-500 US stocks, weekly dollar-neutral gbm legs crossed with a Cboe call-surge state; event study of leg entrants
- outcome: rejected at G1: right-signed, gross just above cost, every third positive, but the placebo percentile stayed just under the bar
- lesson: A right-signed near miss, not a null. Entrants to the model's legs in call-surge weeks beat their peers in every third, placebo mean near zero, gross only a little above cost. The effect was front-loaded (the first session already as large as the week, nothing left by ten sessions): the shape of a quick pressure unwind, not slow drift. Middle third largest, latest smallest (K-0060). Evidence is the event dates, relatively few, with many correlated stocks per date, so the placebo cloud was wide. Not separated: whether the option state or the static speculativeness sort earned it (no ridge contrast at G1), and which leg.
- avoid: Do not lower the percentile bar, move the n_estimators or num_leaves grid, or swap call_surge for pc_dev or another smoothing of the same Cboe state: same events, same trial. Do not read the front-loaded shape or the positive thirds as confirmation of the option-demand story. A weekly rotation of two hundred names needs a gross edge several times this one to survive turnover cost.
- open questions: The named ridge baseline and the leg split (short leg in surge weeks versus long leg, K-0207) never ran because G1 stopped the card. If the static sort alone earns the same, the option data adds nothing. Per-stock option volume, skew and open interest, the data the mechanism actually needs, is not loadable. The Cboe holdout from 2014-12 is untouched.
- related: H-0165, H-0111, H-0099, H-0098, H-0118

## H-0204 – Expectation ratchet at the next release - LIQ-500, long last quarter's big negative 8-K reactors, short big positive ones, 5 sessions around the predicted release

- family: `post-earnings-announcement-drift` · mechanism: behavioral · instruments: LIQ-500 stocks, fixed-slot long/short around the predicted next 8-K release by last quarter's reaction, five sessions
- outcome: rejected at G3: passed G0 to G2, but the deflated Sharpe was far under the bar after the family and literature trial count
- lesson: The mirror of H-0197 worked on the same dev data, as expected for a sign chosen after seeing that data, so the G1 and G2 passes are not independent evidence. Events beat same-stock placebos clearly with gross several times cost, positive in every third and strongest in the latest, nothing at the first session and still building at ten. The long leg (previous big negative reactors) earned almost all of the book; the short leg earned about nothing. At G3 the book's Sharpe stayed below the hurdle set by the trial count. H-0197's wrong sign was not a bug: an independent build with a sign unit test reproduces it.
- avoid: Do not refile with other z_min or lead_sessions values or a long-only version of the long leg as a rescue: neighbours are the same events and every card adds to the family trial count. Do not treat a pass of a sign chosen on the same dev window as evidence. Leg beta was never reported (K-0074): a part-time long-biased book in a rising 2004-2020 sample is partly market exposure.
- open questions: The 2021-2026 holdout was not reached, so the sign is untested out of sample. Untested: a control matched on reaction history run away from the release window, to separate release timing from the identity of repeat extreme reactors (K-0185); leg betas; whether the long leg alone survives as a tilt on an always-invested core (K-0064 warns it often does not).
- related: H-0197, H-0068, H-0033, H-0136, H-0091, H-0113

## H-0205 – Quarterly index share-update pressure as a long-only tilt - SPY core, 20 % of NAV in the 50 S&P 500 members with the largest pending share increase for the 20 sessions before each quarterly rebalance

- family: `index-inclusion-price-pressure` · mechanism: flow_structural · instruments: S&P 500 pending-share-increase names as a small tilt on a SPY core
- outcome: rejected at G1: above cost but under the placebo percentile bar; tilt book never ran
- lesson: The long side alone did not reproduce the H-0201 pass. Increase names beat other members, but the same stocks on shifted dates also earned a positive amount, so the event was not clearly more than identity. The gain sat in the last sessions before the rebalance and was flat at the shorter horizons, the pre-positioning shape, and the middle third was near zero. So the pooled H-0201 pass leaned on the decrease side, on the contrast with other members, or on noise near the bar. By the card's own arithmetic a small sleeve part of the year could not have carried the Sharpe margin anyway.
- avoid: Do not retune the window from the horizon profile, and do not treat this as independent of H-0201: it is a subset of its events. Do not size the sleeve up to reach the margin; that is a new trial on the same weak event.
- open questions: H-0201's code was not available: the Builder rebuilt the definitions from the card with approximate holiday rules, so the event set is not verified identical to the parent's. Untested: the decrease side alone with the same core-only control, a beta- and size-matched peer set (K-0074), and a split by quarter-end month.
- related: H-0201, H-0113, H-0181, H-0017, H-0022

## H-0206 – Rule 201 short-sale circuit breaker - LIQ-500 neutral, long restricted -10 % droppers, short near misses, ridge-ranked, 2 days

- family: `short-sale-circuit-breaker` · mechanism: flow_structural · instruments: LIQ-500 US stocks: long ten-percent droppers (Rule 201 binds), short near misses, two days
- outcome: rejected at G1: the restricted-minus-near-miss average sat inside the placebo cloud and gross was a fraction of round-trip cost. The ridge and book never ran.
- lesson: The Rule 201 step was not visible in daily bars. The contrast was barely positive at the primary horizon, inside the placebo cloud, with the placebo bar about at cost, so a literature-sized step would have shown. The first session, which the restriction covers, was about zero, so the restriction shape is absent. The contrast turned negative at five and ten sessions (continuation or give-back; not separable). Blocks disagreed in sign and the latest was mostly clustered selloff dates, so events overstate independent evidence. Near-miss contamination dilutes but hardly explains a zero first session.
- avoid: Do not re-run this restricted-versus-near-miss contrast with other bands, alphas, horizons or a gbm: the model was never reached and variants are new trials of the same events.
- open questions: Not run by the judge: the same contrast before 2011 without a price test, and plain rule versus ridge. Intraday lows and less liquid stocks are not loadable.
- related: H-0082, H-0108, H-0030

## H-0207 – Delayed dollar response to scheduled US rate news - after a large 2-year Treasury yield move on a CPI, payrolls or FOMC day, hold six G10 currency trusts on the dollar's predicted side for 5 sessions

- family: `fx-delayed-overshooting` · mechanism: cross_asset_information · instruments: six G10 currency trusts on one dollar side for five sessions after large two-year yield moves on CPI, payrolls and FOMC days; near-cash Treasury ETFs as peers
- outcome: rejected at G1 mechanism test: right-signed, gross about equal to cost, but below the placebo percentile bar and negative in the latest third; strategy not run
- lesson: A near miss, not a refutation: the pooled five-session average was positive, but placebos reached nearly as far, gross only just covered cost and the placebo bar sat at or above cost. Two earlier thirds were positive and the latest negative, the card's own sign kill. Effect was about nil at one and three sessions and larger only at longer horizons: slow drift outlasting the hold, not a quick delayed reaction. All six trusts share each date, so the evidence is the event dates, not the marked events.
- avoid: Do not retune z_threshold or hold_days, or lengthen the hold because longer horizons look larger. Do not split by release type or flip the sign. Do not refile as rate-news dollar momentum or yield sorts on the same trusts (H-0179 family).
- open questions: Is it release-specific? A same-size yield move on non-release days and a yield-up versus yield-down split would separate overshooting from dollar trend or risk sentiment. Why the latest third turned negative is untested.
- related: H-0179, H-0047, H-0070, H-0062, H-0042

## H-0208 – Commodity-index roll pressure in crude ETFs - short front-month USO vs deferred USL/DBO, oil-beta-neutral, month start into the GSCI roll, 5 sessions

- family: `commodity-index-roll-pressure` · mechanism: flow_structural · instruments: short USO, long USL and DBO (crude oil ETFs), oil-beta-neutral, month start
- outcome: parked at DATA_READY by the owner before any gate ran; no result, untested
- lesson: Nothing is learned about roll pressure itself. The parking shows a design gap: with only three funds, all marked, the peers are the other legs, so the abnormal return is read against the same spread that carries contango and oil-beta drift. A never-marked, oil-beta-matched peer set is needed (K-0074) and the card supplied none. The card's own forecast lists likely deaths: placebo bar, cost of the thin deferred funds, latest-third decay, one super-contango episode. Few independent months.
- avoid: Do not resubmit with the same three-fund universe and no peer instruments. Do not read this parking as a failed test of the mandated-flow idea.
- open questions: Whether a dated index roll shows in the front-minus-deferred spread of crude ETFs once contango drift is netted out, and whether sunshine trading absorbed it. Needs an oil-beta-matched peer set (other energy or commodity ETFs) and the thin funds' round-trip cost from the catalog tier.
- related: H-0048, H-0073

## H-0209 – Producer equities catch up to their own commodity - trade miner and E&P ETFs toward a 5-session gap vs their commodity ETF and SPY, hedged, hold 5 days

- family: `etf-premium-arbitrage` · mechanism: cross_asset_information · instruments: gold, silver, oil and gas producer ETFs against their commodity ETF and SPY, hedged
- outcome: rejected at G1: wrong-signed, below the placebo mean and far under the percentile bar; one of three blocks right-signed
- lesson: A producer ETF that lagged or ran ahead of its own commodity did not converge over a week. Events were plentiful, so this is a measured null, not a power problem. Only the earliest block was positive, probably 2008-2009 stress (inferred, K-0084); the later blocks were wrong-signed (K-0060). No catch-up shape across horizons: flat at one session, negative at three and ten. The gap reads as priced cash-flow news or momentum, not an equity-side concession. The card said failure would mean anchor-gap books fail even with the tightest economic anchor; it did.
- avoid: Do not retry the producer-commodity residual with another window, z threshold or producer subset: grid neighbours are the same evidence. Do not file a cross-market gap with no creation/redemption link as a wrapper premium; nothing forces convergence.
- open questions: Side split (lagged-long versus ran-ahead-short) and split by commodity pair were not reported. A different information source (producer earnings or guidance dates, hedge-book disclosures) or a slower horizon with a matched control is different enough; a plain gap rule is not.
- related: H-0080, H-0037, H-0119, H-0173, H-0132, H-0056

## H-0210 – Merton convexity in credit-news diffusion, learned - LIQ-500 ex banks, beta-balanced 5-day legs in credit-specific Baa-Aaa shock weeks, LightGBM vs ridge with products; mechanism = gbm-only picks

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: LIQ-500 stocks ex banks, gbm-only picks in credit-shock weeks, five-session hold
- outcome: rejected at G1 on the mechanism test: gbm-only picks matched same-stock placebos and gross was far under cost; book not run
- lesson: The claim that the credit-news passes (H-0126, H-0158, H-0162) rest on a convex leverage-by-volatility-by-shock shape got no support: the tree's extra picks were no better than placebos and gross was a small fraction of cost. The effect was largest in the earliest block, negative in the latest (K-0060), and longer horizons turned more negative instead of building. Events were many but fell on only about two hundred weeks, so the independent sample is the weeks. The point estimate sat at the placebo mean, so this is a null, not only low power. G0 passed; no framework problem.
- avoid: Do not refile a gbm on leverage, volatility, coverage or other balance-sheet ratios crossed with the Baa-Aaa shock, with another threshold, tree count, feature or leg rule: same weeks, new trials.
- open questions: The ridge side was never run as a book or split by widening and tightening weeks, so whether the linear products pay, and on which leg, is unmeasured (K-0207). A new card here needs a new information source or the linear form as its primary claim.
- related: H-0126, H-0158, H-0162, H-0159, H-0128, H-0170

## H-0211 – US rate news into EM equity fund flows - after a large 2-year Treasury yield move on a CPI, payrolls or FOMC day, EM vs developed country ETFs on the predicted side for 5 sessions, dollar-neutral

- family: `dollar-funding-cycle` · mechanism: cross_asset_information · instruments: EM versus developed-market country equity ETFs, dollar-neutral, after large two-year yield moves on release days, one-week hold
- outcome: rejected at G1 mechanism test: wrong-signed average inside the placebo cloud, gross negative against cost, one of three blocks right-signed; strategy not run
- lesson: No sign of a delayed fund-flow response of emerging markets to US rate news in daily country ETFs. The average was about zero to slightly negative at every horizon, with no build toward longer holds, and the earlier two thirds of dev were wrong-signed with only the latest positive, so this is not the usual early-heavy decay. The placebo bar lay a little above cost, but with a wrong-signed mean power is not the explanation. Marked ETFs share each date, so the independent evidence is the few hundred event dates, not the many marked events.
- avoid: Do not retune z_threshold or hold_days, and do not flip the sign and refile as a rescue. Do not refile with another EM or DM ETF list or another scheduled US rate trigger: the event dates are the same as H-0207, so it is the same trial pool. Do not read the positive latest third as a sign that the idea works lately; it is one block of a null.
- open questions: Not reported: the yield-up versus yield-down split and a same-size yield move on non-release days. EM ETFs carry more world beta than DM ETFs (K-0074). The release session was skipped by design, so a response inside it is untested.
- related: H-0207, H-0156, H-0179, H-0047, H-0070

## H-0212 – Fed purchase-settlement spillover into equities - 60/40 SPY/IEF, overweight SPY the session after a NY Fed Treasury purchase, underweight on quiet programme sessions

- family: `fed-purchase-portfolio-balance` · mechanism: cross_asset_information · instruments: SPY vs IEF in a 60/40 book around NY Fed Treasury purchase settlement sessions
- outcome: rejected at G1 mechanism test: positive average inside the placebo cloud, gross far under cost
- lesson: The cash-reinvestment story left no visible footprint on the settlement session. The average was tiny, the placebo bar sat below cost (a null with power, not a cannot-tell), and the earliest third was wrong-signed. The effect was larger at two and five sessions than at one, the slow-drift shape the card itself named as 'wrong card': it fits QE years being bull years, not a settlement flow. With H-0164 on the same operation dates, neither the bond leg nor the equity leg shows anything at daily level: one piece of evidence seen twice (K-0038).
- avoid: Do not refile the Fed operation calendar with another instrument, lag, bucket, size weighting or side, or lengthen the hold because the five-session average looks larger: same event dates, same trial pool. Do not read a positive average in a bull-market programme as timing.
- open questions: Untested and not loadable: futures or on-the-run yields on operation days, and a dose response by purchase size. A per-programme split was not reported. A QE-regime card would be a different claim (slow macro state) and would need its own always-invested control.
- related: H-0164, H-0038, H-0127, H-0048

## H-0213 – Closed-end fund catch-up as a tilt on the 60/40 core - move a 10 % slot of a SPY/IEF book into a CEF for 5 sessions after its 5-session return falls 2 sigma below what its asset-class ETF implies

- family: `etf-premium-arbitrage` · mechanism: liquidity_provision · instruments: closed-end fund slots tilted out of a 60/40 SPY/IEF core, 2002-2020
- outcome: rejected at G1 strategy: event study passed, book beat 60/40 on the point estimate only, bootstrap bound below zero
- lesson: The event is real and the tilt form does not rescue it: the fifth book on one event. Gross per event was many times the model cost, yet small capped slots funded from the core move a 60/40 book very little, and tracking error was large next to the active gain. Cost drag took a large part of it, and the judge's ETF-tier cost probably understates thin closed-end funds, so the net is flattered. The book earned well under what the event average implies; cap skipping, raw peers and costs are not separated. The Scout's own arithmetic called this death.
- avoid: Do not refile this event with another hold, z_entry, slot size, cap, fund class, anchor map or hedge: five books (H-0077, H-0078, H-0079, H-0175, H-0213) on one event, and the book designs are used up. Do not read the event pass as a tradable edge (K-0027, K-0064), or file it under a new family name.
- open questions: Not tested: an ordinary-day control for the event; fund discounts from net asset values (not loadable); a measured bid-ask cost per fund instead of the ETF tier. The fund list leans to survivors (K-0102).
- related: H-0077, H-0078, H-0079, H-0175, H-0037, H-0033

## H-0214 – Scheduled rate news into funding structure, learned - LIQ-500 beta-balanced legs after CPI, payrolls and FOMC 2y yield moves, LightGBM on debt, net cash x shock, 5 days

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: LIQ-500 stocks, beta-balanced long/short legs after scheduled CPI, payrolls and FOMC releases
- outcome: rejected at G1 mechanism test: slightly negative average, placebo percentile far under the bar
- lesson: Funding structure does not sort stock reactions after scheduled rate news in this window: no average, no horizon build, and same-stock placebos earned more than the marked entries. The earliest third was clearly wrong-signed, the later two near zero. This is the third card on the same release dates (H-0207 currencies, H-0211 EM versus developed ETFs), all null or near null: one piece of evidence seen three times (K-0038, K-0257). The card's pre-registered ridge and shock-size controls were not run, so its asymmetry and kink claims are untested.
- avoid: Do not refile with another stock ratio, release subset, hawkish-only or dovish-only side, top fraction or hold: same dates, same trial pool. Do not add a fourth instrument class on this trigger without a different information source.
- open questions: Not reported by the judge: ridge with products (K-0135), sub-threshold dates, leg split, hawkish versus dovish split. H-0162 passed its mechanism test on weekly curve-shock weeks; a scheduled trigger may have removed the stress weeks that carried it (K-0084). A lean, not shown.
- related: H-0207, H-0211, H-0162, H-0116, H-0126, H-0158, H-0159, H-0210

## H-0215 – Commodity-index roll pressure, peer-tested - short UNG and UGA over sessions 4-8 of each month while index rollers sell their contract, hedged, 5 sessions

- family: `commodity-index-roll-pressure` · mechanism: flow_structural · instruments: short UNG and UGA, hedged with UNL/DBE and USO, over the monthly index roll window; daily ETFs 2008-2020
- outcome: rejected at G1: the gap of the marked funds to the peers was about zero and below the same-fund shifted-date placebos; gross far under cost; strategy not run
- lesson: No roll concession was visible in UNG and UGA. The five-session gap was tiny, below what the same funds earned against the same peers on shifted dates (a short in UNG carries contango drag on any date), and gross was far under cost. The early third was positive, the middle third wrong-signed, the latest near zero. By ten sessions the gap was negative, so the shape is noise plus drag, not a concession that closes. This fits the sunshine-trading reading of pre-announced index rolls. The placebo bar lay above cost, so a small real effect is not excluded, but nothing tradable is suggested.
- avoid: Do not flip the sign (long UNG and UGA) or move start_bd and hold to the best window: a mirror or window picked from this dev result is a new trial of the family. Do not re-mark USO, USL, DBO, DBE or UNL, or refile the same roll calendar as a crude-only card.
- open questions: The futures calendar spread, where a concession would sit, is not loadable. A flow that is not pre-announced would be a separate mechanism. Split by fund and hedge pair was not reported.
- related: H-0208, H-0017, H-0038

## H-0216 – Delayed dollar response to unscheduled US rate news - UUP on the yield's side for 5 sessions after a large 2-year yield move on a calm-VIX, non-release day

- family: `fx-delayed-overshooting` · mechanism: cross_asset_information · instruments: UUP, long or short on the side of a two-year yield move, five sessions, non-release calm-VIX days
- outcome: rejected at G1 mechanism test: wrong-signed average, placebo percentile far under the bar, one of three blocks right-signed
- lesson: This was the control K-0248 and K-0260 asked for, and it came back null. On non-release days the dollar did not keep moving with the yield: the five-session average was wrong-signed and inside the placebo cloud, and other horizons were about zero with no build. The placebo bar was near round-trip cost, so a gross effect above cost would have shown; not a power problem. The H-0207 near miss is therefore not a release-specific delayed reaction, most likely dollar drift or luck. Only the latest block was right-signed, the mirror of H-0207's latest block: noise. No implementation problem; events and controls were plentiful.
- avoid: Do not refile rate-into-dollar with another dollar vehicle, yield tenor, retuned threshold, hold or VIX bound, or a flipped sign: same yield-move dates as H-0207, H-0211, H-0214. Do not read the right-signed latest block as a sign of life.
- open questions: Untested: yield-up versus yield-down split, trigger dates outside US rates, and an intraday read of the dollar around the news. A new card needs a different information source or horizon, not another yield trigger.
- related: H-0207, H-0179, H-0211, H-0214, H-0070, H-0047

## H-0217 – Treasury losses pass into the muni market with a lag - after a Treasury-ETF loss week, short muni ETFs vs duration-matched Treasury ETFs for 5 sessions, market-neutral

- family: `bond-fund-flow-pressure` · mechanism: flow_structural · instruments: short MUB, TFI, SHM (muni ETFs), long IEI and IEF (Treasury ETFs) for a week after a Treasury loss week
- outcome: rejected at G1 on the strategy checks (below T-bills, bootstrap bound below zero); the mechanism test passed
- lesson: The event study cleared its bar: after a fresh Treasury loss week the muni ETFs trailed the Treasury peers by more than the same ETFs did on shifted dates, gross about twice the muni round trip, right-signed in every third. The book did not follow: invested about a quarter of the time, gross Sharpe already far below the floor, costs made it negative, and the legs disagreed: the Treasury long earned while the muni short lost on its own. So the gap fits Treasuries rebounding more than lower-beta munis (K-0074, K-0084), not munis falling on redemptions. Study peers also held TLH and SHY, never traded.
- avoid: Do not refile this event with another threshold, window, hold, hedge weight or muni subset: same events, new trials. Do not flip the sign or add TLH and SHY to the hedge as a rescue, and do not read the event pass as a tradable edge (K-0027, K-0064).
- open questions: Does the muni shortfall survive removing the Treasury rebound (muni-only own-return control, per-peer event returns)? It kept building toward a month, so it may be slow drift.
- related: H-0080, H-0077, H-0072, H-0046, H-0088

## H-0218 – Leveraged-ETF close-rebalancing concession in single stocks, learned - LIQ-500, after sector days with a large mandated LETF rebalance, LightGBM sides the pushed stocks, hedged 5-day slots

- family: `leveraged-etf-rebalancing-pressure` · mechanism: flow_structural · instruments: LIQ-500 stocks on sector flow days, sided by a LightGBM score, hedged with other members; leveraged funds signal only
- outcome: rejected at G1: event study passed the placebo bar, but the book lost to T-bills, gross Sharpe under the floor, short leg lost
- lesson: The event study passed, the book did not, and the shape is not the card's claim. The first session was near zero and the effect kept growing to ten sessions, the card's own slow-drift kill shape, not a one-close concession reversed by the next open. Nearly all of the average sat in the earliest third (crisis years, when the leveraged-fund complexes were smallest); the middle third was about zero. In the book the long leg earned and the short leg lost, as in K-0207, and costs ended it. This fits stress rebound on down-sector days (K-0084, K-0148) better than rebalancing pressure. No ridge control or side split was reported, so the model's interaction is unproven.
- avoid: Do not refile sector or market flow-day reversal with another flow proxy (fund dollar volume, mandated-rebalance formula, ETF ownership), flow_pct, tree count or hold: same flow days, new trials (K-0148). Do not read the event pass as a tradable edge (K-0064) or as proof of a rebalancing footprint.
- open questions: Untested: a down-flow versus up-flow split, the sector-move-only control without the leveraged-fund scaling, and the ridge control. The G0 ticker listing did not show which leveraged funds existed or when, so footprint coverage over time is unverified, and P was z-scored per date, so it works as a cross-sector rank, not a size.
- related: H-0106, H-0107, H-0112, H-0094, H-0217

## H-0219 – Bond-fund fragility after equity-volatility shocks - after a VIX jump (drop) short (long) credit ETFs against duration-matched Treasury ETFs for 5 sessions, market-neutral

- family: `bond-fund-flow-pressure` · mechanism: flow_structural · instruments: credit bond ETFs against Treasury ETFs after VIX jumps or drops, five sessions, market-neutral
- outcome: rejected at G1 mechanism test: right-signed average, but under the placebo bar, gross far below cost, one of three blocks right-signed
- lesson: The fund-fragility sign is neither shown nor refuted. The average was slightly right-signed but inside the same-ETF placebo cloud, and gross was far below cost. The two earlier blocks, which hold the 2008 crisis years, were wrong-signed, the stress-rebound pattern of K-0084, and only the latest block was positive and large, the reverse of the usual decay (K-0060). The effect grew steadily to a month, the shape of slow drift, not a redemption wave absorbed within a week. Marked ETFs share dates, so the evidence is the number of event dates, a few hundred at most. The placebo bar was above cost, so a small effect is unresolved; the card's own disclosure about H-0080 pointed the same way.
- avoid: Do not refile with another k_sigma, VIX window, hold or ETF subset, and do not flip the sign: the card marked the mirror as dev-selected, and a flip costs a trial and gains nothing. Do not file stress-triggered credit-versus-Treasury cards as new evidence; they are stress rebound (K-0084) with a sign choice.
- open questions: Not reported: risk-off against risk-on split, leg split, and duration-matched peers (K-0263). A different card needs direct bond-fund flow or redemption data, or a trigger from the credit market itself, not an equity-volatility trigger, and a hold of weeks if the slow build is the idea.
- related: H-0217, H-0080, H-0041, H-0070, H-0168, H-0165

## H-0221 – Dealer-inventory concession at Treasury auctions - long (short) IEF+TLT 3 sessions after a 5y-30y auction with unusually high (low) primary-dealer takedown

- family: `treasury-auction-supply-concession` · mechanism: liquidity_provision · instruments: IEF and TLT, long after high and short after low primary-dealer takedown at nominal Treasury coupon auctions, against short-Treasury ETF peers
- outcome: parked as a duplicate at the idea stage, never run: the same rule was re-filed as H-0276 and rejected at G1
- lesson: No verdict from this card itself. Its content was tested through H-0276, the same dealer-takedown rule on real auction sessions: no concession in IEF or TLT beyond time-shifted dates, gross below cost, thirds disagreeing. The card stalled twice on data (a start date before the dataset began, then an unresolved v1 text), so the lab paid for a blocked card and a re-file of one idea. Its remaining value is process: the correct event is the session where the value changes, and the baseline counts auctions.
- avoid: Do not reopen or refile this rule with another z_cut, hold, tenor subset, ETF pair or peer set, and do not flip the sign. Do not count H-0221, H-0276 and H-0238 as independent evidence: same dealer-share dates. Check the registry for a re-filed twin before reopening a parked card.
- open questions: Only a different information source could justify a new card on this mechanism, for example on-the-run yields, futures or dealer positions (not loadable), or a stress-only version tested against duration-matched peers.
- related: H-0276, H-0238, H-0225, H-0127, H-0038

## H-0222 – Linear balance-sheet pass-through of credit, curve and rate news - LIQ-500 long-only, ridge on exposure x shock, shock-week top fifth over EW core, 5 days

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: liquid US stocks, long-only tilt on an equal-weight core, in credit, curve and short-rate shock weeks
- outcome: rejected at G1 mechanism test: shock-week entrants earned below zero, far under same-stock placebos, negative in every third of dev; book not run
- lesson: The linear pass-through K-0252 asked for is absent: the ridge's picks in credit, curve and rate shock weeks kept underperforming, as continuation, not delayed catch-up. Event and shock-week counts matched the forecast, so this is a clean null, not a power problem. The earlier learned passes (H-0126, H-0158, H-0162) are not a linear exposure-times-shock mapping. The ridge was fit on all weeks with raw products, so a few stress episodes probably set its coefficients (inferred; signs not reported).
- avoid: Another model on the same exposure-times-shock products, or a long-only leverage or volatility sort in these weeks. Do not file the flipped sign of these picks: it would be chosen on dev results.
- open questions: Not reported: split by widening against tightening weeks and by channel, coefficient signs, beta of the picks (K-0074), core-only control (K-0153). A new card needs a new information source.
- related: H-0126, H-0158, H-0162, H-0210, H-0159, H-0128, H-0116, H-0170, H-0178

## H-0223 – Muni fund flow pressure - after an ICI weekly municipal-fund flow surprise not explained by past Treasury and muni returns, long (short) muni ETFs vs Treasury ETFs for 5 sessions

- family: `bond-fund-flow-pressure` · mechanism: flow_structural · instruments: muni ETFs MUB, TFI and SHM against Treasury ETFs IEI, IEF, SHY and VGIT, market-neutral, weekly, signal from ICI weekly municipal mutual-fund flows
- outcome: parked at the data stage (BLOCKED_DATA, no_pit_history): the ICI weekly fund-flow dataset could not be built with a usable history. No gate ran, so no verdict on the idea.
- lesson: No verdict on the mechanism. The card asked for a new information source, the observed flow of muni mutual funds, which is what the previous bond-fund-flow cards lacked (K-0263). The source cannot be had: the ICI site refuses the framework client, and archive copies hold only rolling yearly files with holes of several years including 2007-2009 and 2018, no release dates, and a mix of first estimates and later revisions. A flow series like this fails the point-in-time rule even if the values were found, because revisions would leak into the signal.
- avoid: Do not rebuild the series from archive snapshots or stamp release dates by rule on revised values: that puts look-ahead into the event. Do not refile this card as it stands or swap in another flow publisher without checking that a free source gives first-release values back to the dev start. Do not read the parked status as support or as a failure of muni flows.
- open questions: Still untested: whether weekly muni fund flows lead muni ETFs against Treasuries. It needs a human to download the ICI yearly files in a browser, with first-release status resolved, or a paid vendor. The related trials are H-0217 (mechanism passed, book failed, Treasury rebound reading) and H-0219 (stress trigger, under the placebo bar).
- related: H-0217, H-0219, H-0224, H-0172

## H-0224 – TIPS liquidity concession net of oil and rates - fade a 5-day TIP move vs IEF/IEI/SHY that WTI and the nominal move do not explain, market-neutral, 5 days

- family: `tips-breakeven-reversion` · mechanism: liquidity_provision · instruments: TIP against an equal-weight basket of IEF, IEI and SHY, market-neutral, faded for a week after a TIP move that WTI oil and the nominal move did not explain, 2007-2020
- outcome: rejected at G1 on the strategy checks (net below T-bills, bootstrap bound below zero); the mechanism test passed the placebo bar with gross only just above cost
- lesson: The event study passed: after an unexplained TIP move, TIP reverted against the basket more than on shifted dates, placebo mean near zero, bar under cost, right-signed in every third though weaker lately (K-0060). Peers were the traded hedge (K-0263), so composition does not explain the book. The effect was negative at one session, peaked near a week and was gone by a month: a real but small concession. Gross per event was barely above the round trip, so gross book Sharpe was about zero and costs finished it, the thin book the card itself forecast. The card also assumed a round trip about half of what G1 modelled.
- avoid: Do not refile with another z_threshold, hold_days, window or oil series: same events, one more trial. Do not read the mechanism pass as support for a book (K-0064); write the annual gain after cost first, with the round trip of the weakest leg's catalog tier.
- open questions: Untested: the negative first session (entry lag may cost the fastest part), a cheap-side versus rich-side split, a month split for TIP's inflation accrual, and an implementation with fewer trades. TIPS fund flow data is not loadable.
- related: H-0185, H-0217, H-0219, H-0223

## H-0225 – Auction dealer overload spills into credit - short (long) IG credit ETFs vs Treasury ETFs for 5 sessions after a high (low) dealer takedown

- family: `dealer-balance-sheet-capacity` · mechanism: liquidity_provision · instruments: investment-grade credit ETFs (LQD, VCIT) against unmarked Treasury ETFs (IEF, IEI, TLH), after Treasury coupon auctions with high or low primary-dealer takedown, 2008 to 2020
- outcome: rejected at G1 on the mechanism test: the side-adjusted credit-minus-Treasury average was wrong-signed, under the placebos and below cost; strategy never ran
- lesson: Credit ETFs did not cheapen against Treasury ETFs after a high dealer takedown, nor richen after a low one. The side-adjusted average was wrong-signed, negative at every horizon from the first session and larger the longer it ran (slow drift, which the card itself named a failure), and negative in the earliest and latest thirds, including the period the claim called binding. The placebo bar lay under cost, so on the events as counted this is a null, not a power problem. Caveat: the reported event count is far above what the auction dataset can hold, so real independent evidence was probably much smaller (see the framework note).
- avoid: Do not refile with another k, hold, tenor subset, credit ETF or peer set, and do not flip the sign: a mirror chosen from this result is a new trial. A Treasury-leg card on the same dealer-share dates (H-0221) shares the events: one piece of evidence seen twice (K-0038, K-0257).
- open questions: Not separated: high versus low side, tenor, residual duration of the VCIT leg (K-0074). Dealer positions or bond-level liquidity would measure capacity directly but are probably not loadable. A rerun first needs an event count that matches the auction calendar.
- related: H-0221, H-0038, H-0127, H-0184, H-0043, H-0080, H-0219

## H-0226 – Weekend thin-liquidity overshoot in crypto perps, learned - top-20 perps dollar-neutral Monday books, LightGBM on residual move x TradFi-closed weekend x volume, funding, 3 days

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: top-20 Binance perps, dollar-neutral Monday-to-Thursday books, LightGBM score, 2019-2022 dev
- outcome: rejected at G1 mechanism test: Monday entrants earned slightly less than peers, far below the placebo bar, cost check and block check failed
- lesson: The weekend thin-liquidity reversal did not show. Monday entrants earned slightly less than unmarked peers over three days and did worse at five and ten days: continuation or slow drift, the shape the card itself listed as a kill. The first third was empty (model warm-up, as the card forecast, K-0163), the 2021 block was negative and only 2022 positive, so the sign follows the cycle (K-0229). The placebo bar lay above round-trip cost, so a cost-sized effect would have been visible: the idea is absent in this window, the test was not too weak.
- avoid: Do not re-file the weekend or TradFi-closed liquidity story with another learner, leg count, horizon or day of week: neighbours are dev-selected trials in a family that already holds many. Do not argue a nonlinear weekend-by-weekday interaction without a card that can show it, because G1 sees only the Monday entrants.
- open questions: Unmeasured because G1 stops at the mechanism test: weekday control, gbm against ridge, long leg against short leg (K-0264). Untested: correction within the first hours of Monday, maker-side (K-0049), or a history beyond one cycle.
- related: H-0120, H-0081, H-0124, H-0186, H-0049, H-0039

## H-0227 – ETF primary-market flows as non-fundamental demand - 30 cross-asset iShares ETFs, weekly long/short, short residual creations, long redemptions, 5 days

- family: `etf-flow-nonfundamental-demand` · mechanism: flow_structural · instruments: thirty iShares ETFs across US and foreign equity, Treasuries, credit, munis, mortgage bonds and metals, weekly long/short on residual share creations and redemptions (never traded)
- outcome: parked at BLOCKED_DATA, no gate run: the issuer site refused the framework client and no other free point-in-time source of shares outstanding was found
- lesson: This says nothing about the mechanism: observed ETF creations and redemptions as non-fundamental demand remain untested, because the data could not be fetched. The refusal rule worked as designed. The card's own arithmetic put the book near the Sharpe floor even in the central case, so the prior for a pass was modest. It is the second flow card parked after H-0223 for a source the framework cannot reach.
- avoid: Do not re-file this card, or a variant on another issuer, until a reachable source of daily issuer shares outstanding is confirmed. Do not substitute flows inferred from price, volume or premium to NAV: that route died in H-0217, H-0219 and the sector-ETF cards (K-0148). Do not rebuild from unvetted third-party scrapes.
- open questions: If a source ever appears: the card needs the own-return-only control, the split by leg and by asset class stated as something the judge can measure, since the Librarian cannot compute them. Which free publishers reach the framework at all, and whether any gives daily fund shares, is for the owner or Archivist to establish, not for another card.
- related: H-0223, H-0217, H-0219, H-0107, H-0106

## H-0228 – Liquidation-sold gold rebound - after a sharp US stock selloff on which gold also fell, move part of a 60/40 SPY/IEF book's bond sleeve into GLD/SLV for 5 sessions

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: GLD and SLV bought out of the bond sleeve of a 60/40 SPY/IEF book for a week after a sharp US stock selloff on which the metal also fell; SHY, TIP, AGG, SPY and IEF as unmarked peers
- outcome: rejected at G1: gain above cost but well inside the placebo cloud of the same metals on shifted dates
- lesson: Gold sold alongside stocks did not rebound reliably. The positive average was mostly gold's own drift, which the placebos earned too. It came almost entirely from the earliest third of dev, which very likely holds the 2008 forced-selling episode, was about zero in the middle and negative in the latest. The next-day move was slightly negative and the gain showed only at ten sessions: continued selling, then slow drift, not a quick concession. The placebo bar lay far above cost, so only a very large effect could have been seen: the test could not detect a small real one, but nothing suggests one.
- avoid: Do not retune k_sigma or hold_days, or move to the ten-session horizon that looks larger. Do not re-file as silver alone, another safe haven (yen, franc, Treasuries) or another stress gate (VIX, credit spread) on the same stress days: same few episodes, new trials. The long leg was not the stressed asset, but this is still the stress-rebound pattern of K-0084 and the decay of K-0060.
- open questions: Whether gold behaves differently in the few true funding-stress episodes can only be asked with a direct funding-stress measure, and the events are too few to power a daily test. A time-series design that keeps gold in an always-invested core and reports each stress episode separately would at least show whether 2008 alone carried it.
- related: H-0041, H-0070, H-0168, H-0035, H-0006, H-0081

## H-0229 – Leveraged-ETF retail lean as contrarian timing - 60/40 SPY/IEF tilted to equities for 5 sessions after excess bear-twin trading (net of market move and vol), away after excess bull-twin trading

- family: `leveraged-etf-retail-sentiment` · mechanism: behavioral · instruments: SPY, QQQ and IWM against IEF as a stock-bond core tilted for a week; signal from dollar volume of leveraged bull and bear index-fund twins, never traded
- outcome: rejected at G1: event study at the placebo bar with gross above cost, but the tilt book lost to 60/40 even gross of costs and the bootstrap bound was below zero
- lesson: Residual bear-side trading in leveraged twins (net of the market's own move and volatility) was followed by an equity-over-bond premium, contrarian as claimed, placebo mean near zero. But the earliest third carried it (probably the crisis years), the latest third was about zero (K-0060), and it kept building toward two weeks: slow drift, not a one-week unwind. A partial tilt turned a small per-event gap into a small active return with large tracking error; switching cost took part of it. Same shape as H-0165.
- avoid: Do not refile the contrarian equity-over-bond week tilt with another sentiment gauge (other ETF volume, fund flows, positioning) or tune z_entry, tilt, hold or controls: same claim, new trial.
- open questions: Untested: bear side against bull side (bear excess after drops may be stress rebound, K-0084), the raw twin lean without the market-move residual, an equity-only comparison without the bond leg. Does twin volume add anything over the market's own drawdown?
- related: H-0165, H-0218, H-0041, H-0168, H-0169

## H-0230 – Fiat stablecoin mint shocks re-order crypto, learned - spot top-20, BTC core plus 5-day sleeve in a LightGBM pick on mint shock x beta x liquidity

- family: `stablecoin-flow-pressure` · mechanism: flow_structural · instruments: twenty liquid Binance spot coins: BTC core plus week-long sleeves into a LightGBM pick after stablecoin mint or burn shocks
- outcome: rejected at G1: picked coins slightly lagged their peers, sat far below the placebo percentile bar, gross was negative against cost
- lesson: The claimed week-long re-ordering of the crypto cross-section after fiat stablecoin mint or burn shocks was not there. Picks were slightly negative at one, three and five days, barely positive only at ten with no build-up, and both blocks that had events were wrong-signed (the first third had none: warm-up). Events were many but shared a modest number of shock dates, so the sample was the dates. The placebo mean was positive, so beta and liquidity picks earn on any date, and shock days were no better. The placebo bar lay above cost, but the point estimate was negative, so not a hidden positive. No sign of a bug.
- avoid: Do not retune z_entry or n_estimators, swap in other stablecoin keys, or add date-level supply features to the same sort: a second trial of one idea. A ridge variant is pointless: date-level inputs cannot re-rank coins in a linear score, so it is the static beta and liquidity sort already empty in crypto spot (K-0128, K-0196).
- open questions: Untested: the shock as a time-series switch on BTC alone with an always-invested control, on issuer-level supply (H-0005 used revised DefiLlama totals, K-0002); exchange-held balances. USDT and non-Ethereum issues were missing, so late inflows were understated. Mint versus burn split and ridge control were not reported (K-0135, K-0218).
- related: H-0005, H-0130, H-0134, H-0144

## H-0231 – Equity-to-FX rebalancing outside the month-end fix - six G10 currency trusts, weekly, short the currency whose stock market outran the US, long the laggard, 5 sessions

- family: `rebalancing-flow-pressure` · mechanism: flow_structural · instruments: six currency trusts against the dollar, weekly, five sessions, outside month-end; country equity ETFs as signal only; 2007 to 2020
- outcome: rejected at G1 on the mechanism test, strategy not run: the abnormal return was slightly wrong-signed, inside the placebo cloud, no dev block positive, and below cost
- lesson: The equity-gap-to-currency rebalancing claim is absent in ordinary weeks. Marked trusts did not weaken after their home stocks outran the US; the average was slightly the opposite and every third of dev agreed. The placebo bar lay below cost, so the test had power: absence, not a cannot-tell. Horizons of a day or three were about flat and longer ones turned more wrong-signed, the shape of FX momentum or risk-on/risk-off drift, not a week-long dealer concession. H-0044's narrow pass looks specific to the fix window or luck.
- avoid: Do not refile this gap with other lookbacks, other country ETFs or another skip window: same dates and mechanism, so new trials of one claim. Do not flip the sign: the average is inside the placebo cloud, so there is no inverse signal either. Do not cite H-0044's narrow pass as support for a general equity-to-FX channel.
- open questions: The extremes probably pick commodity currencies against safe havens, so a risk-on/risk-off confound (K-0074) was never separated; a peer set matched on equity sensitivity is untested. Flow around the fix itself needs intraday FX, which is not loadable. Hedge-ratio or fund-flow data would be a different information source.
- related: H-0044, H-0002, H-0046, H-0050, H-0131, H-0070, H-0062

## H-0232 – Japanese outward portfolio flow pressure on the yen - short (long) FXY vs five currency trusts for 5 sessions after extreme weekly MoF net foreign purchases (sales)

- family: `cross-border-flow-fx-pressure` · mechanism: flow_structural · instruments: FXY (yen trust) against five other G10 currency trusts, weekly, five-session hold; Japanese weekly MoF outward securities flows as signal only; 2006 to 2020
- outcome: rejected at G1: right-signed, gross about equal to cost, but just under the placebo percentile bar; latest third wrong-signed
- lesson: Extreme Japanese outward-flow weeks gave a right-signed yen-versus-peers average that landed just under the placebo bar, with gross about equal to cost and a bar slightly above cost: a small possible effect the test could not resolve, not a clean null. Two earlier thirds were positive, the latest reversed (K-0060). Nothing on the first session; the average built toward the longest horizon, though ten sessions was weaker than five, so it is slow drift or noise, not a reaction to the release. Dates are the sample: one marked trust per date.
- avoid: Do not retune the tail fraction, lookback or hold to lift the percentile over the bar: that is a second trial of one claim. Do not cite this as confirmation of a flow channel into FX, and do not add the other outward flow keys or inward flows as a variant on the same dates.
- open questions: Untested: the side split (equity repatriation against purchases), a control for yen safe-haven moves on global risk days (K-0074), a longer hold argued from the slow build, and first-release versus revised flow vintages, since the weekly figures were taken as served today. Hedge ratios or daily flow data would be a different information source.
- related: H-0231, H-0044, H-0051, H-0057, H-0062, H-0070

## H-0233 – Index-option expiration hedge cycle into stocks vs Treasuries - 60/40 SPY/IEF book overweight SPY in the 5 sessions up to the monthly expiration, underweight in the 5 sessions after

- family: `option-expiration-hedging-flows` · mechanism: flow_structural · instruments: SPY against Treasury ETFs (IEF traded; TLT, SHY, IEI as unmarked peers), calendar tilt of a stock-bond core around the monthly index-option expiration, 2002-2020
- outcome: rejected at G1: positive pooled average, but well under the placebo percentile bar and just under round-trip cost; no book run
- lesson: The index-level dealer-hedge cycle did not show in SPY against Treasuries. With both sides of the cycle marked (placebo mean near zero, equity premium cancelled), the average was slightly positive but inside the placebo cloud and below cost. The earliest third carried it, the middle third was wrong-signed, the latest barely positive; short horizons leaned right and ten sessions was negative, so it is not slow drift either. With H-0020 the claim is null in two cross-sections (a stock liquidity proxy, now the index). The placebo bar was above cost, so only an effect larger than the card forecast could have shown.
- avoid: Do not retry the third-Friday calendar with another window length, tilt size, peer set or instrument pair (grid neighbors are not new evidence), and do not split the two events or the thirds after the fact. Do not refile it as an index-futures or QQQ variant of the same dates.
- open questions: Only option open interest or dealer gamma by strike (not loadable) would separate heavy from light positioning months. Side split not reported; the Builder approximated holiday months.
- related: H-0020, H-0045, H-0042

## H-0234 – Foreign-market news not yet in US multinationals, learned - LIQ-500 beta-balanced weekly, LightGBM on foreign-equity exposure x foreign-specific ETF moves vs own response, hold 5 days

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: LIQ-500 US stocks, weekly beta-balanced long/short; SPY, EFA, EEM as signal only
- outcome: rejected at G1 mechanism test: entrants' abnormal return was inside the placebo cloud and gross was a small fraction of cost; strategy not run
- lesson: Foreign equity markets (EFA, EEM net of SPY) mapped to stocks through return-estimated exposures showed no foreign-news catch-up in large caps over a week. Power was not the limit: events were abundant and the placebo bar was near cost. The average was right-signed only at the shortest horizon and turned negative at ten and twenty sessions, the opposite of the slow diffusion the card cites. The thirds disagreed in sign and the latest was positive, so this is not the usual late decay. Estimated exposures are noisy and partly persistent identity (K-0219).
- avoid: Do not refile a weekly stock sort on return-estimated exposure to an outside market or factor with only a new ETF or shock changed: foreign equity is the family's latest new source and it is null. Do not move to a monthly hold just to match the paper; the longer horizons here were negative.
- open questions: Untested: exposure from reported foreign sales (not loadable), timing at stale foreign closes, the gbm-vs-ridge control and the opposed-vs-flat entrant split (not run, G1 stopped first), less covered stocks.
- related: H-0116, H-0114, H-0178, H-0123, H-0013, H-0222

## H-0235 – US-move overreaction in country ETFs during multi-session home closures outside Asia-Pacific - fade the SPY move in the closed-home ETF vs open-home peers until reopening

- family: `etf-premium-arbitrage` · mechanism: flow_structural · instruments: US-listed country ETFs with home exchange shut, against open-market European and Canadian ETFs, fading the SPY move
- outcome: rejected at G1: too few events; the placebo percentile and cost check also failed; strategy never ran
- lesson: Only a minority of the intended closures could be tested. The holiday dataset carried a calendar for five of the sixteen candidate exchanges; the card's fallback treated a missing exchange as never closed, so eleven ETFs were silently never marked and the event count fell far under the forecast and under the gate minimum. On those events the two-session average sat at the placebo mean, was flat at one session and negative at longer horizons, and the latest and largest block was wrong-signed. The placebo bar lay above cost, so a cost-sized effect was invisible, but the point estimate was far below cost. No support for a US-move overreaction in closed-home ETFs outside Asia-Pacific.
- avoid: Do not refile with another k_sigma, max_hold or the same five exchanges: grid neighbours are the same events. Do not write a fallback that turns a missing calendar into silence; a card that depends on many markets must list which have data. Do not read this as a refutation of the Asia-Pacific pass in H-0133.
- open questions: Untested: the eleven exchanges without a calendar (Turkey, Israel, Greece, Poland, Gulf, Egypt, Vietnam, Argentina, Norway), the ordinary-day control (same rule with the home market open) and a split by exchange and holiday length. A calendar built from rules with documented history, or a smaller list with data on every date, would be a different test.
- related: H-0133, H-0161, H-0157, H-0037

## H-0236 – Deep- vs thin-session price discovery - top-30 Binance perps, BTC-hedged weekly cohorts held 28 days, long deep-session minus thin-hour residual gainers, short the mirror

- family: `session-price-discovery` · mechanism: liquidity_provision · instruments: top liquid Binance perps, BTC-hedged weekly cohorts held 28 days, long coins whose recent BTC-residual gain came in their deep session and short those whose gain came in thin hours
- outcome: rejected at G1 on the mechanism test: positive 28-day average, gross above cost, but inside the same-date placebo cloud; the latest third was wrong-signed; strategy never ran
- lesson: The deep-minus-thin session score gave a positive average that did not beat shifted dates. The bar lay several times above round-trip cost, so a cost-sized effect could not be seen: a cannot-tell more than a clean null. The shape fit the claim (slightly negative at one day, building out to the longest horizon), but the earliest third carried most of it, the middle third less, and the latest third, the 2022 bear market, was wrong-signed, which was the card's own kill condition. Weekly overlapping 28-day cohorts share returns, so independent evidence was a few dozen months, not the event count. The sign follows the single boom-and-bust cycle (K-0060, K-0229).
- avoid: Do not refile with another lookback, leg fraction, session cut-off or horizon: neighbours are the same evidence. Do not read the build past the hold as support, since it never reached a tradable size against the placebo cloud. Do not add session features to another crypto sort as a rescue (H-0120).
- open questions: Not separated: long leg from short leg, the deep and thin components on their own, and a plain BTC-residual return control. A history with more than one cycle would help, but a spot-coin sort risks the coin-identity trap of K-0196. Same information source as H-0120, at a slower horizon; that is now two cards on one hourly decomposition.
- related: H-0120, H-0081, H-0145, H-0085

## H-0237 – Commodity-currency news not yet in commodity prices - monthly long/short in four DB commodity ETFs on the AUD/CAD/NZD/NOK move over the DM majors net of each ETF's own move, 3-month cohorts

- family: `commodity-currency-lead` · mechanism: cross_asset_information · instruments: four DB commodity ETFs, long or short monthly on commodity-currency moves net of each ETF's own move, three-month cohorts
- outcome: rejected at G1 mechanism test: wrong-signed 60-session average, far under the placebo cloud, right-signed in one of three blocks
- lesson: Commodity-currency news did not lead the commodity ETFs. The average was negative at every horizon from five to sixty sessions, the same-ETF placebo mean was positive, and only the latest third was right-signed, the reverse of the usual decay (K-0060). The placebo bar lay far above cost, so this is not a power problem. Note the score subtracts the ETF's own window return, so a wrong sign is also what own-trend continuation in these funds would produce; the test cannot separate the two. The published result concerns commodity price indices and futures, not ETFs with roll drag.
- avoid: Do not flip the sign and refile: a mirror chosen from a wrong-signed result is a new trial. Do not retune lookback_days, z_entry or the currency basket; neighbours share the same four ETFs and dates. Do not refile as a commodity trend card without saying how the own-move subtraction differs.
- open questions: Untested: the signal against futures-based or index series (not loadable), a single-commodity pair with an unmistakable link (oil and NOK, copper and CAD), and a version that does not residualise on the ETF's own move, which would need its own trend control.
- related: H-0056, H-0179, H-0156, H-0051

## H-0238 – Auction dealer overload spills into credit, re-run on real auction sessions - short (long) IG credit ETFs vs Treasury ETFs for 5 sessions after a high (low) dealer takedown

- family: `dealer-balance-sheet-capacity` · mechanism: liquidity_provision · instruments: investment-grade credit ETFs (LQD, VCIT) against unmarked Treasury ETFs (IEF, IEI, TLH), after Treasury coupon auctions with high or low primary-dealer takedown, 2008 to 2020
- outcome: rejected at G1: side-adjusted credit-minus-Treasury average about zero and slightly wrong-signed, mid placebo cloud, below cost, right sign in only one dev block
- lesson: First valid test of the dealer-capacity spillover into credit: auction sessions were found as value changes and the event-date count fell inside the card's own validity window. Credit ETFs did not cheapen against Treasury ETFs after a heavy takedown, nor richen after a light one. The average was about zero and sat in the middle of the placebo cloud, below cost. Only the latest third was right-signed; the longest horizons were increasingly wrong-signed, slow drift the card itself named as a failure. The placebo bar was under cost and events were plentiful, so this is a null, not a power problem.
- avoid: Do not refile with another k, hold, tenor subset, credit ETF or peer set, and do not flip the sign: the owner's rule closes the line on a wrong-signed result and a mirror chosen from it is a new trial. Do not cite the invalid H-0225 run as extra support. A Treasury-leg card on the same dealer-share dates (H-0221) would be this evidence seen a third time.
- open questions: Not tested: a design that only fires when dealer constraints visibly bind (acute stress episodes, too few events for this schema), direct capacity data (dealer positions, bond-level bid-ask), high versus low side split, per tenor. Residual duration of the VCIT leg was not hedged (K-0074). The latest third being right-signed is one block inside the cloud, not a lead.
- related: H-0225, H-0221, H-0127, H-0038, H-0043, H-0080

## H-0239 – Lottery demand vs coin news in crypto perps, learned - top-30 perps beta-balanced, weekly 8-week sleeves, LightGBM on residual tail shape x liquidity, surge, age

- family: `skewness-lottery-preference` · mechanism: behavioral · instruments: top thirty Binance perps, beta-balanced long/short, weekly, eight-week sleeves, LightGBM
- outcome: rejected at G1 mechanism test: entrants below same-coin placebos, one positive block, first block empty; code shows only the event floor
- lesson: The lottery-versus-news switch was not visible. Entrants earned less than the same coins on shifted dates, so the sort picked coin identity, not timing. The average was negative in the middle block and positive only in the 2022 bear block, the beta or bear-tilt reading the card named as a kill condition. Nothing built toward the eight-week hold. The first block was empty from warm-up, so both later blocks had to be positive. The ridge control never ran: the idea may be wrong, but this test also had little power.
- avoid: Do not file another learned sort of liquid perps on return-shape, liquidity, volume or age features held weeks to months in the 2020-2022 window: the same-coin placebo has beaten every such crypto sort so far. Do not read the code g1_mechanism_events as 'too few events' without the other failed checks. Do not rely on a pass that depends on the bear year.
- open questions: Untested: the plain linear tail-shape sort as the primary claim, the lottery marker as a dated own-price event (a coin's own spike day) instead of a weekly sort, a beta-matched or bear-excluded peer set, and a shorter label or faster refit so the first block is not empty.
- related: H-0111, H-0120, H-0134, H-0236, H-0144, H-0085, H-0058

## H-0240 – Overhead-supply release in liquid crypto - Binance spot top-100, 6-month slots on a BTC core in coins that reclaim their one-year closing high after a 40 % drawdown

- family: `52-week-high-anchoring` · mechanism: behavioral · instruments: Binance spot top-100 coins; first reclaim of the one-year high after a deep drawdown
- outcome: rejected at G1: too few events, and the event mean was below the same-coin placebo mean
- lesson: The event count was the first failed check, not the reason for death. Reclaim events earned less than the same coins on shifted dates (a boom-era placebo mean), the effect was largest at five days and faded toward sixty (a burst, not the slow drift claimed), the first block was nearly empty and the 2021-2022 block was negative. Gross was just under round-trip cost. So no timing content beyond coin identity and the cycle; more events would not rescue it. The strategy was not run.
- avoid: Do not loosen drawdown_min, shorten the history requirement or switch horizon to get more events: the card forbade that and the sign is the problem. Do not refile a near-high or reclaim event on spot coins under a new name (H-0135, H-0240 share the mechanism).
- open questions: BTC alone as the traded asset, or the same event in US stocks with a drawdown-and-recovery path control, are untested; the sixty-day schema cap hides a year-long hold, but the short horizons here gave no sign of a slow build.
- related: H-0135, H-0011, H-0083, H-0192, H-0144

## H-0241 – First profit after a loss year - LIQ-500 long-only, hold for 12 months each stock whose filed trailing and latest-quarter GAAP net income turn positive after at least a year of trailing losses

- family: `profitability-screen-eligibility` · mechanism: flow_structural · instruments: LIQ-500 US stocks; first filed GAAP profit after a year of trailing losses
- outcome: rejected at G1: wrong-signed average, below the same-stock placebo mean, one positive block of three
- lesson: A wrong-signed null, not a power problem: plenty of events on many dates, the placebo bar above cost, but the event mean was below zero and below the placebo mean, and also flat or negative at the one- and two-month horizons and about zero at five days. No sign of slow buying by newly eligible holders, nor of a filing-day reaction. Likely the first profit is already priced in liquid names at the filing, and one-off GAAP gains add noise. The first and latest blocks were negative. The strategy was not run.
- avoid: Do not retune loss_days or hold_days, or add a surprise size, recovery-year or beta filter on the same events: same events, new trials. Do not refile as a loss-to-profit or earnings-turnaround drift card (PEAD family, K-0185).
- open questions: The S&P eligibility channel applies only to non-members and the judge does not split members from non-members; that split, and less covered stocks (not loadable), are untested. The year-long hold was never simulated; G1 saw only the first quarter, which showed nothing.
- related: H-0033, H-0028, H-0221, H-0086

## H-0242 – Credit-cycle distress premium, learned - LIQ-500 long-only monthly 3-tranche top fifth, LightGBM on leverage, vol, size, ROA x Baa-Aaa spread level and change

- family: `default-spread-risk-premium-timing` · mechanism: risk_premium · instruments: LIQ-500 stocks, long-only top fifth of a LightGBM score crossed with the Baa-Aaa spread
- outcome: rejected at G1: entries averaged below same-stock placebos; every other check passed
- lesson: The percentile was far under the bar although the average was positive and above round-trip cost: the learned credit-state score marks stocks that earn on any date, not a timing effect. Entries were plentiful but sit on a few hundred overlapping monthly dates from a handful of credit cycles. Block signs alternated (the middle block negative), so not the usual early-era decay. G1 cannot split entries by credit state (K-0218) and no ridge control ran (K-0135), so whether post-peak entries carry timing content, the actual claim, is unseen. Death of the pooled design, cannot-tell on the state claim. The strategy was not run.
- avoid: Do not refile with another n_estimators, top fraction, spread threshold chosen on dev history or extra feature: same entries, new trials. Do not file leverage or volatility sorts on credit moves as new families (H-0126, H-0128, H-0159, K-0204).
- open questions: A dated event, the first month after a spread peak, with beta-matched peers and no model, would test the state claim directly, but dev holds few credit cycles. H-0061 (market direction) was wrong-signed; the relative claim inside equities is now unsupported on the pooled test too.
- related: H-0061, H-0126, H-0128, H-0159, H-0158, H-0116

## H-0243 – Currency value net of carry - 10 country equity ETFs, 12-month beta-neutral sleeves, long cheapest / short richest currency vs 5-year average within carry halves

- family: `long-term-reversal` · mechanism: risk_premium · instruments: ten country equity ETFs, market-neutral, year-long beta-weighted sleeves on currency value inside carry halves
- outcome: mechanism test passed; rejected at G1 on the strategy: net Sharpe about equal to T-bills, far under the absolute floor, bootstrap bound of the difference below zero
- lesson: Carry matching and beta-neutral sizing did not rescue the H-0088 pattern. The sixty-session test passed clearly: cheap-minus-rich marks beat every shifted placebo, gross several times cost, positive in all three dev blocks, though the latest was much weaker (K-0060). Yet the year-long book earned about T-bill returns: gross near zero, the long leg earned and the short leg lost a similar amount, the card's own kill condition. Study and book still disagree: the test sees only the first quarter of a year hold and uses raw unmarked peers (K-0074), while the book is inverse-beta weighted and partly in cash.
- avoid: Do not file another country-ETF currency-value book (new lookback, hold, country set, hedge ratio or carry split): three cards share this signal and their trials count together. Do not cite the mechanism pass as support for a strategy, and do not lever the book to reach the floor.
- open questions: Only a different test adds information: the event average by leg and at horizons past a quarter (G1 does not report them), a vehicle without the equity leg, or a long-only tilt on an always-invested country core. Whether the weaker latest block is publication decay or regime is not separated.
- related: H-0088, H-0062, H-0060, H-0182, H-0153, H-0179

## H-0244 – Sudden insider silence before the next release - LIQ-500 neutral, long habitual sellers who stopped selling, short heavy sellers, 5 sessions around the predicted 8-K

- family: `insider-trading-silence` · mechanism: other · instruments: LIQ-500 stocks, market-neutral: long habitual insider sellers gone silent, short heavy sellers, around the predicted 8-K
- outcome: rejected at G1 mechanism test: average abnormal return slightly right-signed but inside the same-stock placebo cloud and a fraction of cost; G0 passed
- lesson: Sudden silence in routine insider selling (and its heavy-selling mirror) did not show up as a release-window return in liquid US stocks. Entries averaged barely above zero, indistinguishable from the same stocks on shifted dates and a fraction of cost, with ample events and dates, so this is a null for this form, not low power. The average did not step up over the sessions that contain the release, horizons were mixed in sign rather than building, and the latest third of dev was wrong-signed (K-0060). Both sides were pooled, so which side carried the small average is unknown.
- avoid: Do not refile with other habit_quarters, lead_days, silence windows or percentile bands: grid neighbours are the same events. Do not re-wrap the same insider-sale filings with another anchor (filing date, post-release, monthly) or as one more conditioner on insider purchases; the insider channel in LIQ-500 now has several nulls on both signs.
- open questions: Untested: a by-side split (silence alone is the paper's claim), insider-level rather than firm-level routine (the dataset counts transactions, not persons), the measured hit rate of predicted release dates, and less covered stocks (not loadable). Per-person insider data would need an Archivist request first.
- related: H-0012, H-0193, H-0194, H-0200, H-0093, H-0032, H-0023

## H-0245 – Unscheduled earnings disclosures - LIQ-500 market-neutral, follow a large reaction to an off-cycle 8-K Item 2.02 (no release a year earlier at that date), liquid net hedge, hold 5 days

- family: `post-earnings-announcement-drift` · mechanism: behavioral · instruments: LIQ-500 stocks, market-neutral slots: follow big reactions to off-calendar earnings 8-Ks, five-day hold
- outcome: rejected at G1 mechanism test: average abnormal return wrong-signed, inside the same-stock placebo cloud, gross below cost, one of three dev blocks positive; strategy not run
- lesson: Unscheduled earnings news, the content-without-a-schedule case that K-0094 left open, showed no drift in liquid US stocks. Events and dates were ample, so this is a null for this form, not low power. The shape: slightly positive over the first sessions, then negative at ten sessions and a month, a small move that gives back, not slow absorption. The earliest and latest thirds were wrong-signed, only the middle positive; the latest third failing is the card's own kill condition. Reading: drift on scheduled releases probably needs the schedule bundle (consensus anchor, attention, known date).
- avoid: Do not refile with another z threshold, hold or unscheduled window (grid neighbours are the same events), and do not widen the window for more events. Do not trade the sign flip: the longer-horizon reversal is inside the cloud.
- open questions: Unmeasured: split by side (warnings versus positive), the scheduled complement on the same dates, share of events that are merely shifted regular releases. Needs a cleaner marker of an unplanned warning; not loadable now.
- related: H-0028, H-0031, H-0033, H-0034, H-0136, H-0104, H-0105

## H-0246 – Abnormal short-selling flow against short-term buying, learned - LIQ-500 dollar-neutral weekly, LightGBM 5-day score on FINRA daily short-volume ratio x past return x off-exchange share, hold 5 days

- family: `short-selling-flow-information` · mechanism: liquidity_provision · instruments: US liquid stocks (LIQ-500), dollar-neutral weekly, learned score on FINRA short-sale volume, five-day hold
- outcome: parked at the data stage, never implemented, no gate run: the free source needs far more requests than the fetch cap allows
- lesson: This is a data limit, not a result: nothing was learned about short-selling flow, and the lab still has no short-sale data. The registry code says no free source, but the source exists and is free; the block is the fetch cap on requests. Sources delivered as one file per day or facility over a decade cannot be ingested by the current fetcher. The card's period also began before the first published file, which the period check would have blocked later (K-0091).
- avoid: Do not refile with the same dataset until the owner decides on a bulk download. Do not shrink to the recent consolidated files: too short for a learned card. Do not use volume or off-exchange proxies for short flow (H-0008, H-0015).
- open questions: Whether the owner allows a bulk download. Whether a coarser series with few files, such as twice-monthly short interest, is reachable: unchecked. If reopened, report results by leg: the central claim is the short leg (K-0264).
- related: H-0199, H-0227, H-0223, H-0117

## H-0247 – Peer-news overreaction corrected at the own release - LIQ-500 market-neutral, fade a late announcer's move on its peers' 8-K release sessions over its own predicted release window, hold 5 days

- family: `peer-lead-lag-diffusion` · mechanism: cross_asset_information · instruments: US liquid stocks (LIQ-500), market-neutral: fade a late announcer's move on its peers' release sessions, five-day slots
- outcome: rejected at G1: event average right-signed and just above the placebo bar, but the book earned about nothing gross, net Sharpe below the T-bill bar, bootstrap bound below zero; short leg lost
- lesson: Fading sympathy moves on peers' releases gave a thin positive event average, strongest in the earliest third and weakest in the latest. It was about nil at one session and larger at ten to twenty-one: slow drift, which the card's own kill condition names, not a correction at the late announcer's release. As a book it did not show: the short leg lost, the long leg was flat, and the hedge basket cost far more than the event legs. Study peers and book hedge also differed, so the pass was weak support.
- avoid: Do not retune z_min or peers_k, or lengthen the hold because the average is larger at ten to twenty-one sessions: dev-selected. No more correlation-peer earnings read-through cards (H-0013, H-0066, H-0247).
- open questions: Event average by side was never reported; the leg result hints the short side does not work. The predicted-date hit rate is unmeasured. Untested: long-only tilt on stocks that fell on peer releases, beta-matched controls.
- related: H-0066, H-0013, H-0064, H-0023, H-0197

## H-0248 – Earnings-reaction drift in low-attention large caps - LIQ-500 long-only, cap-weighted core plus a 5-day overweight in large positive 8-K release reactions of the low-turnover half

- family: `post-earnings-announcement-drift` · mechanism: behavioral · instruments: LIQ-500 US stocks, long-only core plus one-week tilt in positive release reactions of the low-turnover half
- outcome: rejected at G1 on cost: passed the placebo test, but gross per event stayed just under round-trip cost
- lesson: The quiet half does carry reaction drift: events beat shifted-date placebos clearly, the sign held in all three thirds and the gain was already there in the first session after entry (not a slow style drift). But gross stayed just under the cost of trading these names, whose spreads are wider. Selecting where the drift is larger also selected where trading is dearer, so the gap to cost did not close. The latest third was weaker than the earliest again (K-0060). The attention reading is untested: the high-turnover half and a core-only run were not logged.
- avoid: Do not slice the same release reactions by another liquidity or attention proxy (turnover, volume, size, coverage) hoping for gross above cost: each cut raises the edge and the cost together. Do not retune z_threshold or hold_days.
- open questions: Reporting the high-turnover half next to the low-turnover half on the same rule would show whether attention matters at all. Only a cheaper way to take the same drift is different enough to deserve a card.
- related: H-0033, H-0028, H-0031, H-0101, H-0102, H-0104

## H-0249 – Dividend-month premium - LIQ-500 dollar-neutral, monthly: long regular payers in their predicted ex-dividend month, short regular payers outside it, hold one month

- family: `dividend-month-premium` · mechanism: flow_structural · instruments: LIQ-500 US stocks, monthly dollar-neutral: regular payers long in predicted ex-dividend month, quiet-month payers short
- outcome: rejected at G1: average inside the same-stock placebo cloud, earliest third carried it, latest third negative
- lesson: The published monthly premium is not visible in liquid stocks. The same payers earned most of the average in months without a predicted dividend, so it is stock identity and market drift, not a dividend-month clock. About zero in the first week, building only toward the month: not the ex-day effect of H-0010 either. The earliest third carried it and the latest, after the 2013 publication, was negative (K-0060). The placebo bar was above cost, so a small effect is unresolved, but the decay gives no reason to expect one.
- avoid: Do not retry with another years_back, payer-regularity rule or leg weighting, or rename it dividend-clientele or income demand: the within-stock control already took the average.
- open questions: Both dividend cards (H-0010, H-0249) are answered in LIQ-500; the published effect may live in less covered stocks that are not loadable. A by-side split was never reported.
- related: H-0010, H-0015, H-0053

## H-0250 – Accruals that need outside money, learned at the 10-Q/10-K filing - LIQ-500 market-neutral 5-day slots in fresh filers ranked by a small LightGBM on accruals x external financing x idiosyncratic risk

- family: `anomalies-at-earnings-news` · mechanism: behavioral · instruments: LIQ-500 US stocks at the quarterly filing, market-neutral week-long slots ranked by LightGBM on accruals and financing
- outcome: rejected at G1: entries below same-stock placebos, gross under half of round-trip cost
- lesson: The claim that accruals mislead only where the firm needs outside money, learned as a tree interaction, did not show. Entries were below same-stock placebos, so the picks mark stocks that do well on any date, not a filing-week gap. The first sessions were nearly flat and the average built only toward a month: slow drift. Unlike the plain accrual sort (H-0092), the earliest third was about zero. The ridge check was never triggered, and nothing supports a nonlinear filing effect.
- avoid: Do not add another conditioner (financing, volatility, size, reaction) to fresh-filer rows with another learner: two learned filing cards (H-0097, H-0250) are now at or under the placebo level. Do not retune top or n_estimators.
- open questions: Plain accrual and issuance sorts passed the filing event study (K-0139); the long leg alone, with beta-matched legs, was never reported. Less covered stocks are not loadable.
- related: H-0092, H-0097, H-0019, H-0032, H-0093, H-0033

## H-0251 – Tax-deadline loss selling, plain rule - LIQ-500 beta-matched 12-month losers vs winners, short losers into the Oct/Dec deadlines, long after, 5-day cohorts

- family: `capital-gains-tax-timing` · mechanism: flow_structural · instruments: LIQ-500 US stocks, beta-matched 12-month winners and losers around the October and December tax deadlines
- outcome: rejected at G1: wrong-signed, below the placebo mean, faded from right-signed to clearly wrong-signed across thirds
- lesson: The plain sign flip at the tax deadlines is absent in liquid stocks. This is the control H-0118 left open: its near miss came from a learned score, and the fixed-sign rule did not reproduce it, so the deadline clock shows no content (K-0162 weakened). The first session was about zero and the average grew more negative toward a month: slow continuation, not a week-long pressure and release. Beta was matched by tercile. The judge does not split pressure from release, so which phase lost is unknown.
- avoid: Do not flip the sign (it would be selected on dev) and do not tune cohorts_per_phase or leg_quantile. Do not add loss state, volume or another deadline to the same legs: three cards (H-0110, H-0118, H-0251) are in this family.
- open questions: A tax clock needs a shared purchase date such as an IPO or spin-off; none is loadable. A phase split would be one more trial on the same events.
- related: H-0118, H-0110, H-0065, H-0091

## H-0252 – Overnight-daytime tug of war - LIQ-500 beta-matched long/short, weekly 4-week cohorts, long stocks whose up-opens were most often erased by the close

- family: `overnight-intraday-tug-of-war` · mechanism: behavioral · instruments: US liquid stocks (LIQ-500), beta-matched long/short on how often up-opens were erased by the close (event study only)
- outcome: rejected at G1 mechanism test: entrants earned slightly less than peers and sat well inside the placebo cloud, so gross was negative against cost; events were ample, so not a power problem
- lesson: The frequency of erased up-opens carried no slow correction in liquid large caps. Entrants were wrong-signed already in the first session and at every horizon tested, so it is neither the slow-correction shape the card claimed nor a fast reversal. The placebo mean was near zero, so the identity trap the card feared was not the cause; the sort simply had no content. The middle block of the dev period carried the loss, while the earliest and latest blocks were about zero. The published decile spread comes from all US stocks. Within beta terciles of the most liquid names this proxy for daytime over-selling shows nothing above cost.
- avoid: Do not retest this sign-pattern count with another lookback, leg size, hold or horizon: same signal, new trials. Do not rebuild it as a reversal, overnight-gap or opening-auction variant, because the one-session and weekly horizons were no better than the month. Do not rescue it by flipping the sign: the wrong sign is small, sits inside the cloud, and was concentrated in one block.
- open questions: Not reported by the judge: long and short legs separately, and the effect in low-priced or less liquid names where the published spread should live (not loadable in LIQ-500). Untested: a continuous overnight-minus-intraday return gap rather than a count of sign patterns. Any new card should argue why small caps or another clock would differ and state the gross it needs relative to cost.
- related: H-0007, H-0103, H-0115, H-0117, H-0195, H-0105

## H-0254 – Accrual-driven reactions reverse at the next release, learned - LIQ-500 long/short 5-day slots in predicted 8-K window entrants, LightGBM on last reaction x accruals

- family: `post-earnings-announcement-drift` · mechanism: behavioral · instruments: LIQ-500 stocks, long/short week-long slots in predicted-release window entrants ranked by a gbm on reaction x accruals
- outcome: rejected at G1: right-signed and at the placebo bar, but gross per entry was below round-trip cost; book not run
- lesson: Accrual-conditioned reversal did not show as a tradable event. Learned leg entrants beat peers over the week and just reached the placebo percentile bar, but gross per entry stayed under round-trip cost, far below the card's own forecast. No release-correction shape: the effect appeared at the primary horizon only, was flat or negative at one, ten and twenty-one sessions, and the middle dev block was wrong-signed. H-0204's plain ratchet beat cost on similar dev data, so the learned accrual conditioning added nothing visible. Leg split and ridge control never ran: the short-leg and sign-flip claims are untested, not refuted.
- avoid: Do not add another conditioner to release-window entrants with a learner, or retune num_leaves or top: same events, one more family trial (K-0245). Do not cite this for or against the sign flip (chosen on dev, K-0279).
- open questions: Does the short leg earn anything? Does a ridge on the same features match the gbm? A control matched on reaction history away from the release (K-0185) would separate timing from identity.
- related: H-0204, H-0197, H-0092, H-0096, H-0097, H-0250

## H-0256 – Cash-backed earnings at the 10-Q/10-K filing, long side only - LIQ-500 cap-weighted core plus 5-session overweight in fresh filers with bottom-quintile TTM accruals

- family: `anomalies-at-earnings-news` · mechanism: behavioral · instruments: LIQ-500 US stocks: fresh 10-Q/10-K filers in the lowest accrual quintile (trailing-twelve-month fields), week-long long-only slots proposed as a tilt on a cap-weighted core
- outcome: rejected at G1 mechanism test: abnormal return positive but at the same-stock placebo level, gross below round-trip cost; book not run
- lesson: The long (low-accrual) half of the filing events did not carry the effect alone. The week's average was positive, but same-stock placebos on shifted dates earned most of it, so low-accrual, cash-rich filers behave like stocks that earn on any date (identity), not a filing-week repricing. Gross was under round-trip cost and the placebo bar lay above cost, so power was not the limit. The first session was flat and the earliest third wrong-signed, unlike H-0092. Inferred, not shown: H-0092's pass came from the contrast between legs or from the high-accrual side, which cancels identity. Fields and event timing differ from H-0092 (K-0188). The book was never run.
- avoid: Do not refile the low-accrual long leg as a core tilt with other hold days, quantiles or ARQ instead of TTM fields: same events, new trials, and the leg-level mechanism already failed, so no core arithmetic can rescue it. Do not add accrual or cash-flow conditioners at the filing: H-0097, H-0250 and H-0256 are now all at placebo level.
- open questions: Untested: the high-accrual side alone (costly to short, and the unhedged short lost in H-0092), a peer set matched on cash richness, size and beta that cancels identity, and filing events in less covered names (not loadable). A new card must argue why an accrual effect would be timing rather than identity.
- related: H-0092, H-0097, H-0250, H-0019, H-0033

## H-0258 – Fire sales of 13F-crowded stocks, learned - LIQ-500 long-only weekly top fifth of a LightGBM 5-day score on own sell-off x abnormal volume x observed 13F crowding-in, 2013-2020

- family: `trend-follower-deleveraging` · mechanism: liquidity_provision · instruments: liquid US stocks (LIQ-500), long-only weekly top fifth of a gradient-boosted 5-day score on own sell-off, abnormal volume and quarterly 13F ownership change, 2013-2020
- outcome: rejected at G1: entrants that were recent losers with rising institutional ownership matched same-stock placebos, far under the 95th percentile bar, gross a fraction of cost; book not run
- lesson: Observed holdings did not rescue the fire-sale idea. The average was near zero with a placebo mean near zero, so not stock identity, and the placebo bar sat well above cost: only a large effect was visible, and none appeared. The next session was negative and the gain showed only at a month, so selling continued, then drifted: news, not a concession absorbed in days. The middle third was clearly wrong-signed. Quarterly 13F, usable weeks after quarter end, is a stale crowding label for a one-week sell-off. Events were far fewer than forecast; the first block was nearly empty from model warm-up.
- avoid: Do not refile with other crowding cut-offs, top fractions, sell-off depths or holds: same weekly dates, same loser sort, new trial. Do not read the month-horizon average as support. Name who sells and how their book is observed in time.
- open questions: Not reported: the ridge control (the judge stopped earlier) and the plain loser sort without the crowding condition. A fresher holdings or flow source than quarterly 13F is not loadable now.
- related: H-0190, H-0169, H-0176, H-0102, H-0099, H-0094, H-0117

## H-0259 – Low-volatility index reconstitution pre-positioning - S&P 500 dollar-neutral, long predicted entrants / short exits, reference date to effective date

- family: `index-inclusion-price-pressure` · mechanism: flow_structural · instruments: S&P 500 stocks, dollar-neutral: long predicted entrants, short predicted exits of a rebuilt low-volatility index
- outcome: rejected at G1 mechanism test: positive, above cost, but percentile just under the placebo bar; no book run
- lesson: A near miss, closer to a cannot-tell than a refutation. Entrants minus exits earned a positive abnormal return over the window, above round-trip cost, with a placebo mean about zero (so not stock identity) and the latest third not the weakest, unlike K-0060. The profile peaked mid-window and was gone after the effective date: a window shape, not slow drift, so the card's shape kill did not trigger. But the average was well short of the gross the card's own arithmetic said a book needs, and a few dozen dates stand behind it, so the placebo cloud was wide. No book was run.
- avoid: Do not retune vol_window, exit_offset or the reference date to chase the missing sliver of percentile: a new trial on the same events. Do not file another smart-beta list under a new family name.
- open questions: Untested: side split (entrants vs exits), a beta-matched peer set (K-0074), and the real index's published dates; the calendar here was weekday arithmetic and the list a reconstruction, which dilutes the test.
- related: H-0201, H-0205, H-0113, H-0181, H-0017, H-0022

## H-0260 – Periodic-report timing after the earnings release - LIQ-500 neutral, long unusually fast 10-Q/10-K filers, short unusually slow ones vs own habit, 5 days

- family: `earnings-date-delay-signal` · mechanism: behavioral · instruments: Liquid US large-cap stocks: long unusually fast 10-Q/10-K filers, short unusually slow ones against their own habit, five sessions
- outcome: rejected at G1 mechanism test, strategy not run: abnormal return wrong-signed, below the placebo median, negative against cost; only the latest third had the predicted sign
- lesson: The gap between earnings release and periodic report, read against the firm's own habit, carried no tradable information in liquid US stocks. Events and event dates were plentiful and the event mean sat below the placebo mean, so this is not a power problem. No effect over the first sessions and a negative mean at two weeks: not an announcement effect. The wrong sign was in the earlier thirds and the right sign only in the latest, the reverse of K-0060; the XBRL phase-in may sit in the early third, not separated. With H-0026, both disclosure-timing variants are dead in this universe.
- avoid: Do not refile disclosure timing in LIQ-500 with another lag definition, threshold, hold or filing type: same events and family as H-0026, trials count together. Do not read the right-signed latest third as support.
- open questions: Untested: late filers alone, an episode split excluding the XBRL phase-in years, and less covered stocks (not loadable). Filing content (restatement or non-reliance language) is a different information source from timing.
- related: H-0026, H-0092, H-0256, H-0019

## H-0261 – Merger-arbitrage spread in pinned takeover targets - LIQ-500 long-only, buy stocks whose price jumped and then froze near an offer price, hold to delisting or 126 sessions

- family: `merger-arbitrage-spread` · mechanism: risk_premium · instruments: LIQ-500 US stocks, long-only: price-inferred pinned takeover targets held to delisting
- outcome: rejected at G1: too few events, and the abnormal return was negative at every horizon and in every dev third
- lesson: This test could not tell, and the point estimate leans against it. Inferring takeover targets from price alone gave fewer events than the minimum and fewer than the card forecast. The pinned stocks lagged the other members past a week, the gap growing with horizon, in every third. Two readings are not separated: the beta gap the card predicted (a pinned target has near-zero market exposure against raw peers, K-0074), and a price-only filter that also catches non-deal jumps or mishandles delisted targets. No deal data identified the events, so the spread itself was never measured.
- avoid: Do not loosen jump_min, the pinning ratio or the refractory rule to reach the event count: that is a retune aimed at the gate. Do not refile the same price-pinned filter at another hold or universe. A raw-peer comparison for a near-zero-beta set cannot pass in a rising market.
- open questions: A fair test needs announced deals with offer price and completion or break dates (not loadable) and beta-matched peers. Whether delisted targets enter at terminal consideration was not reported. Liquid-500 cash deals are rare per year, so power needs a wider universe (K-0026).
- related: H-0021, H-0017, H-0206

## H-0262 – Dealer delta-hedging of net single-stock option demand, learned - LIQ-500 dollar-neutral daily 5-day cohorts on Cboe call-vs-put shock days, LightGBM on shock x option-intensity proxies

- family: `option-demand-pressure` · mechanism: flow_structural · instruments: LIQ-500 US stocks, dollar-neutral daily cohorts on Cboe call-put shock days, LightGBM leg entrants
- outcome: rejected at G1: average sat mid-cloud of the placebos, gross a small fraction of cost, one dev third positive
- lesson: A clean null, not a near miss. Leg entrants on shock days matched same-stock shifted dates, with the first sessions already wrong-signed, so the front-loaded unwind of H-0203 did not reappear. The signed net call-versus-put state and put-heavy days added no information. Thousands of events came from a few hundred correlated dates, so the count adds little power. With H-0165 and H-0203 this is the third aggregate-Cboe card; the earlier near misses now read as luck or as the static speculativeness sort, not the option state.
- avoid: Do not file another aggregate Cboe state (call surge, put-call deviation, net shock, other smoothings) as a conditioner for a stock sort: same series, same dates, now three trials. The gbm-minus-ridge contrast is not tested at G1, so it cannot be the claim (K-0135).
- open questions: Per-stock option volume, skew and open interest, which the dealer-hedging story needs, are not loadable, so the mechanism is untested in its own terms. A new card needs a stock-level option source, not another market-wide ratio. The Cboe holdout from 2014-12 is untouched.
- related: H-0203, H-0165, H-0020, H-0099

## H-0263 – Pre-release attention run-up of past winners - LIQ-500 long-only core plus 4-session slots in 12-month top-decile winners before their predicted 8-K release

- family: `earnings-announcement-premium` · mechanism: behavioral · instruments: LIQ-500 US stocks, long-only: slots in 12-month winners before their predicted 8-K release
- outcome: rejected at G1: pre-release abnormal return negative at every horizon and in every dev third, below placebos
- lesson: The pre-release half of the attention story is absent, and the sign is wrong, not just small. Past winners before their predicted release did worse than the same stocks on shifted dates, whose placebo mean was positive from momentum, as the card expected. No horizon showed a run-up, so the claim was not just a few sessions too short or long. With H-0068, K-0121 and K-0234, winners in large caps lag or give back around the release; the run-up has no support. Power was not the limit.
- avoid: Do not retune lead_sessions, winner_quantile or the guard window, and do not refile the predicted-date window as a pre-announcement or attention premium: this family already holds several date-anchored premium trials. A slot of this size could not move a core book anyway (K-0153).
- open questions: The predicted-date hit rate was never measured and only dilutes. Untested: winners matched on beta and past return against raw peers (K-0074), and winners on actual release sessions split by reaction sign. Less covered stocks are not loadable.
- related: H-0068, H-0023, H-0015, H-0091, H-0136

## H-0264 – Japanese foreign-bond buying waves into US Treasuries - after an extreme weekly MoF net purchase (sale) of foreign long-term debt, hold a 60/40 book's bond sleeve in TLT (SHY) for 5 sessions

- family: `cross-border-flow-fx-pressure` · mechanism: flow_structural · instruments: TLT and IEF marked on both sides against SPY, SHY, SHV, BIL as peers; Japanese weekly MoF foreign-debt flow as signal only; 2007 to 2020
- outcome: rejected at G1 mechanism test: wrong-signed, far under the placebo bar, positive in only one of three blocks; book not run
- lesson: Moving the Japanese flow signal from the yen (H-0232) to the asset the flow actually buys did not help: events were plentiful, both sides were marked so the duration premium cancelled, and the average was still below placebos. The two earlier thirds were wrong-signed and only the latest positive, the reverse of the usual decay (K-0060). Horizons showed no coherent shape, so it is noise, not a burst or a slow build. The placebo bar lay above cost, so only a large effect could show. The yen near miss is more likely safe-haven drift or luck than a flow channel.
- avoid: Do not file another Japanese MoF flow card on a different asset, flow key, lookback, z cut or hold: the series now has a yen near miss and a Treasury null, so a variant on the same release dates is the same evidence again. Do not flip the sign: the average is inside the placebo cloud.
- open questions: Untested: the 2014 definition break and first-release values, hedged against unhedged buying, and the side split of net buying against net selling. A finer-frequency or first-release flow measure would be a different information source.
- related: H-0232, H-0231, H-0044, H-0048, H-0184, H-0183

## H-0265 – Tax-withholding nowcast of the jobs report - short (long) IEI/IEF/TLT for the 5 sessions up to each payrolls release when daily withheld-tax receipts accelerate (decelerate)

- family: `tax-receipts-labor-nowcast` · mechanism: cross_asset_information · instruments: IEI, IEF and TLT long or short for the five sessions up to each payrolls release; near-cash Treasury ETFs as peers; 2007-2020
- outcome: rejected at G1 on the absolute net-Sharpe floor only; mechanism test and margin checks passed
- lesson: New fiscal-cash source and a rare Treasury mechanism pass: the side-adjusted move beat the placebo cloud (both sides marked, so bond drift of the dev years is not the explanation), kept its sign in every block and was larger through the release session than before it, as claimed. It died only on the net-Sharpe floor: gross per event was a small multiple of round-trip cost, there is about one bet per release, and costs took a large part of gross Sharpe. Independent evidence is the release dates, not the marks (three ETFs share each date).
- avoid: Do not retune recent_days, base_days or the five-session window, add CPI or other releases, flip the sign or swap durations on these dates: same events, new trials of this family. Do not read the pass as proof that withholding predicts the payrolls surprise; the card never measured that. Do not refile with a longer hold to gain exposure.
- open questions: Event average by side was not reported; the long leg earned more, so a bond-drift reading is open (K-0250). Cost binds: a duration switch on an always-invested Treasury core pays only on the change (K-0153 core-only control needed). Holdout windows cross the 2023 table splice.
- related: H-0127, H-0038, H-0184, H-0207, H-0211, H-0214, H-0047, H-0042, H-0052

## H-0266 – Withheld-tax nowcast into the stock cross-section, learned - LIQ-500 dollar-neutral, LightGBM on payroll-day sensitivity x DTS acceleration, 5 sessions up to payrolls

- family: `tax-receipts-labor-nowcast` · mechanism: cross_asset_information · instruments: LIQ-500 US stocks, dollar-neutral top and bottom fifth of a LightGBM score before payrolls; withheld-tax nowcast as input
- outcome: rejected at G1 mechanism test: picks averaged slightly below peers, mid placebo cloud, gross below cost, right sign in one of three blocks; book not run
- lesson: The fiscal-cash nowcast did not reach the stock cross-section: picks ranked by payroll-day sensitivity crossed with the nowcast did no better than the same stocks on shifted dates, with no horizon shape. Counts matched the forecast, so power was not the limit. The two earlier dev blocks were wrong-signed and only the latest positive, but the first block held few dates. This is the card's own pre-registered fail, so the H-0265 Treasury pass reads more like bond drift or luck than labor information.
- avoid: Do not file another stock or ETF cross-section on the withheld-tax nowcast or the payrolls dates (other sensitivities, holds, ridge or products variants, other releases): same signal, same dates, a second null. Do not retune top or n_estimators. Do not flip the sign: the average sits inside the placebo cloud.
- open questions: Never measured: overlap of top-fifth picks between acceleration and deceleration months (does the model only pick high beta before payrolls), the nowcast's own link to the payrolls surprise, and the event average by side. The H-0265 pass still needs a side split.
- related: H-0265, H-0214, H-0047, H-0042, H-0114

## H-0267 – Yield-level demand and issuance in IG credit - after a large calm-VIX 10y yield move, IG credit ETFs vs rate-beta-matched Treasury ETFs in the move's direction, 5-day cohorts

- family: `yield-level-credit-demand` · mechanism: flow_structural · instruments: IG credit ETFs (LQD, VCIT) vs rate-beta-weighted Treasury ETFs, week-long cohorts after calm-VIX ten-year yield moves
- outcome: rejected at G1 mechanism test: slightly wrong-signed average inside the placebo cloud, one of three dev blocks right-signed
- lesson: No week-long credit response to the Treasury yield level was visible. The average sat in the middle of the placebo cloud (not an effect either way), flat at one and three sessions and drifting wrong-signed toward a month: slow continuation of Treasuries rebounding against lower-beta credit, the H-0217 reading, not a concession absorbed within days. The latest block was the worst, the card's own decay kill. The placebo bar was under cost with plentiful events, so this is a null with power, not a cannot-tell. Marked ETFs share dates, so independent evidence is the event dates.
- avoid: Do not file the mirror: the opposite reading was pre-registered, the average is inside the cloud, and a flip is a new trial. Do not retune threshold, window, credit ETF or peers. A fifth credit-vs-Treasury trigger is the same evidence again.
- open questions: Untested: direct issuance or buyer-flow data instead of a price trigger, a trigger from credit's own spread, a hold of weeks with a beta-matched control (the wrong-signed drift grew with horizon), and a yields-up versus yields-down split.
- related: H-0217, H-0219, H-0238, H-0225, H-0080

## H-0268 – US macro-release reactions drifting in crypto perps - top-20 Binance perps dollar-neutral, after each CPI, payrolls or FOMC session follow the coins' BTC-residual release reaction, hold 5 days

- family: `post-macro-announcement-drift` · mechanism: cross_asset_information · instruments: top-20 Binance perps ex BTC, dollar-neutral by BTC-residual reaction to CPI, payrolls and FOMC, five-day holds
- outcome: rejected at G1 on event-count and event-date minimums; average barely positive, inside a wide placebo cloud, far under cost
- lesson: Cannot tell, and no hint of an edge. The release trigger produced far fewer cohorts than forecast, below the gate's minimum of dates, and eight events per date share a date, so independent evidence was a couple of dozen cohorts. The pooled average was barely positive, well inside a very wide cloud, with gross a small fraction of the perp round trip, so even the point estimate could not be traded. Only the earliest block, a couple of cohorts, was strongly positive; later blocks were flat to negative. Gains sat in the first sessions and were gone by ten: nothing like multi-day diffusion.
- avoid: Do not loosen top_k, hold or eligibility to push events up: events per date share one date. Do not refile one release type alone (fewer dates). Count real release resets on the perp calendar before filing (K-0120). The ETF version died at the same test (H-0047).
- open questions: Untested: BTC alone as a time series around release sessions, and a longer window if crypto history allows (K-0006). Release-day against ordinary-day sort is unmeasured because the test never had power. Otherwise low prior (K-0229).
- related: H-0047, H-0042, H-0186, H-0081

## H-0269 – Month-end dash for cash offset by settlement convention - 60/40 SPY/IEF core, SPY cut into bills over sessions T-7..T-4, SPY over IEF on T-3..T-2 while Treasuries are still being sold

- family: `turn-of-month-flows` · mechanism: flow_structural · instruments: SPY long against IEF and TLT short before month end, bills as peers; stock-bond core tilt never run; daily ETFs 2007-2020
- outcome: rejected at G1 mechanism test: positive but small average, inside the placebo cloud, gross under cost, predicted sign in only one dev block
- lesson: The dash-for-cash offset (equities stop being sold before Treasuries) left no visible trace in daily ETF bars. The whole positive average came from the earliest third (the 2007-2009 era); the middle and latest thirds were wrong-signed, and the effect turned negative by a week. Both the card's own kill conditions (blocks, latest third) fired. Event count and controls were fine, so this is a null with power, not a thin test. The leg split was not reported, so whether bonds or equities misbehaved is unknown.
- avoid: Do not retune the dash length, tilt or the two windows, or move the same month-end dates to other ETF pairs (TLT, AGG, QQQ). H-0001, H-0002, H-0048 and H-0269 all use the same month-end sessions in the same stock-bond ETFs. Do not refile it as settlement-cycle or cash-need timing: same dates, new trials.
- open questions: The published reversal is measured in individual securities and futures at higher frequency, and the settlement-shortening argument says the equity cutoff moved during dev. Untested and probably not loadable: futures or intraday bars, a split of the equity leg from the Treasury leg, and a holdout-only view after the settlement change.
- related: H-0001, H-0002, H-0048, H-0016, H-0025, H-0098

## H-0270 – Commercial-paper funding shocks into refinancing-dependent stocks, learned - LIQ-500 ex banks, beta-balanced legs in tier-2 CP spread shock weeks, LightGBM on rollover gap x shock, 5 days

- family: `oil-shock-equity-underreaction` · mechanism: cross_asset_information · instruments: LIQ-500 stocks ex banks, beta-balanced weekly legs in commercial-paper spread shock weeks, LightGBM on rollover gap
- outcome: rejected at G1 mechanism test: entrants inside the same-stock placebo cloud, far under the percentile bar, gross tiny against cost; book not run
- lesson: The new money-market information source did not rescue the funding-news line. Entrants were no better than the same stocks on shifted dates, gross was far under cost, and the placebo bar lay under cost, so this is not a power problem. The earliest third was wrong-signed and only the latest positive. The effect was slightly positive at one session, then negative at three, ten and twenty: no build, no delayed response. The rollover channel on the right maturity does no better than the Baa-Aaa proxy, so the earlier passes (H-0126, H-0158, H-0162) look like stress-week or trial-count luck.
- avoid: Do not lower the shock threshold, retune trees, switch paper tenor or direction, or refile the flipped sign: same weeks, same trial pool, chosen on dev results. No further date-level funding or credit shock sorted on balance-sheet ratios.
- open questions: Not reported: ridge with the product feature (K-0135), widening versus tightening split, leg split. Builder deviations (no carry-forward cap, approximate weekly dates, K-0175) are too small to explain this null. Only firm-level information would be a different card.
- related: H-0126, H-0158, H-0162, H-0128, H-0159, H-0210, H-0214, H-0222

## H-0271 – Commodity open interest into Treasury duration - 60/40 core, bond sleeve in TLT after weak (SHY after strong) CFTC open-interest growth, weekly, 5 sessions

- family: `commodity-open-interest-macro` · mechanism: cross_asset_information · instruments: Treasury ETFs IEF and TLT (marked) against SPY, SHY, SHV, BIL; signal from CFTC commodity open interest
- outcome: rejected at G1 mechanism test: right-signed but under the placebo percentile bar and gross below round-trip cost; book not run
- lesson: Fast versus slow commodity open-interest growth did not separate Treasury duration from peers within a week. The average was right-signed with a placebo mean near zero (so not just the bond bull market) but inside the placebo cloud and under cost. It grew steadily out to a month: slow drift, not a weekly signal. The earliest third was wrong-signed and the latest strongest, the reverse of K-0060. The placebo bar lay above cost, so a small effect is unresolved, not excluded. The state changes a few times a year, so independent evidence is far smaller than the event count.
- avoid: Do not retry with other growth or history windows or another Treasury sleeve (SHY, TLT, IEF) at a weekly hold: it samples the same few regimes again.
- open questions: The commodity leg of the source paper (open interest into commodity ETFs or futures) is untested. A longer hold or a multi-market time-series design with an always-invested control would be a different card.
- related: H-0051, H-0057, H-0183, H-0184, H-0185, H-0177

## H-0272 – China-closure liquidity gap in metals - 60/40 core, tilt into metal ETFs that fell while mainland exchanges are shut for a multi-day holiday, hold 3 sessions

- family: `closed-venue-liquidity-gap` · mechanism: liquidity_provision · instruments: US metal ETFs tilted on a stock-bond core during China exchange closures
- outcome: rejected at G1: positive, above cost, right-signed in all blocks, but below the placebo percentile bar; book not run
- lesson: A near miss, not a clean null. Metals that fell during the closure beat the unmarked peers on average, but inside the same-metal placebo cloud, whose bar lay well above cost. The shape does not fit a give-back at the reopening: first and second sessions were tiny and the average kept building toward five and ten sessions, like slow metal drift. The earliest block was strongest, the latest weakest (K-0060). Many events share about a hundred and forty-five dates and correlated metals, so the evidence is the dates, not the events.
- avoid: Do not refile with another hold, slot size, metal subset or holiday subset: same dates, same trial. Do not pick the horizon where the average is largest; it was seen after the fact.
- open questions: Unreported: split by metal type (copper versus gold), by direction, and an ordinary-day control. Daily US bars may miss the Asian-hours reopening.
- related: H-0273, H-0235, H-0133, H-0161, H-0228

## H-0273 – Home-holiday FX overshoot - fade the yen (FXY) or Australian dollar (FXA) trust's move over a Tokyo or Sydney exchange holiday against the other four currency trusts, hold 5 sessions

- family: `short-term-reversal` · mechanism: liquidity_provision · instruments: FXY and FXA fund trusts faded against four other currency trusts after Tokyo and Sydney holidays
- outcome: rejected at G1: average about zero and slightly wrong-signed, mid placebo cloud, below cost, right-signed in one block only; book not run
- lesson: The pre-registered FX control came back null. Fading the yen or Australian-dollar trust's residual move gave nothing at one session and no give-back shape at longer horizons. Only the earliest third was right-signed; the latest was worst (K-0060). If missing home liquidity were the channel of the Asia-Pacific pass (K-0282), the FX version should show it; it does not, leaning toward a stale-anchor wrapper effect or luck. Caveats: the reopening happens in Asian hours before the next US open, and the placebo bar lay above cost.
- avoid: Do not refile with another hold, trust pair or peer set: same dates, same null. Do not flip the sign; the thirds disagree.
- open questions: Untested: intraday FX around the reopening (not loadable), an ordinary-day control, split by yen and Australian dollar.
- related: H-0272, H-0133, H-0157, H-0235, H-0167

## H-0274 – On-chain usage news not yet in perp prices, learned - top-30 Binance perps with Coin Metrics active addresses, LightGBM on activity shock x persistence x price response, dollar-neutral 5-day cohorts

- family: `crypto-network-adoption` · mechanism: cross_asset_information · instruments: liquid Binance perps with Coin Metrics address data, dollar-neutral five-day cohorts
- outcome: rejected at G1: entries no better than same-coin shifted-date placebos, gross far under cost, first third empty and latest third negative; book never run
- lesson: The fast, learned form of the on-chain usage idea is null. Entries were indistinguishable from same-coin placebos, gross was far under cost, and the one-, three- and ten-day horizons were all slightly negative, so the slow build that H-0180 hinted at is absent here too. Signs followed the usual cycle: empty warm-up third, positive middle third, negative latest third (K-0006, K-0060). Usage news does not show up as a lagged catch-up in perp prices at weekly scale, and the interaction claim (persistence times price response) was not separable from noise.
- avoid: Do not retune n_estimators or top_k, or swap in transactions, new addresses or active senders on the same coins: same events, new trials. Do not file another learned perp card on this three-year dev window without accepting that the first third is empty and the block check then needs both later thirds positive.
- open questions: Untested: a plain linear activity-shock sort and a ridge control (the gate stopped before them), a side split, a time-series use on BTC and ETH alone, and more than one cycle. Coverage is old coins and the series is a current vintage, so any future pass would need the forward paper test.
- related: H-0180, H-0239, H-0120, H-0186, H-0130, H-0085

## H-0275 – Leveraged-twin retail lean across asset classes - 30 unlevered ETFs, weekly market-neutral, long excess bear-twin trading, short excess bull-twin, within own-move halves, 5 days

- family: `leveraged-etf-retail-sentiment` · mechanism: behavioral · instruments: thirty unlevered ETFs across asset classes, weekly dollar-neutral; signal from leveraged twin funds' dollar volume
- outcome: rejected at G1: event test passed, but costs ate most of the gross; bootstrap bound of the Sharpe difference below zero.
- lesson: First card of the family whose event study clearly cleared the placebo bar, so a relative twin-trading lean may carry a small real signal that the market-level tilt (H-0229) could not show. It was not a quick pressure give-back: near zero at one session, building to ten sessions, which is the card's own slow-drift kill condition. Gross was about one round trip per event, weekly turnover cost more than the card's arithmetic, and the short leg lost alone (bull-lean names kept rising; legs not beta-split). Event pass, no book (K-0027).
- avoid: Do not refile the same lean with other lean_days, top_k, hold, buffer or a dropped short leg after seeing this: same signal, new dev-selected trial. Do not swap in another twin gauge. State turnover cost from this realised drag, not a guess.
- open questions: Untested: beta-matched legs or a split by asset class; a slower lower-turnover design with its own mechanism, since the effect still built at ten sessions; whether the lean adds anything beyond each market's own past drift. Twin coverage over time unreported (K-0265).
- related: H-0229, H-0218, H-0165, H-0169

## H-0276 – Dealer-inventory concession at Treasury auctions, re-filed on real auction sessions - long (short) IEF+TLT 3 sessions after a 5y-30y auction with unusually high (low) primary-dealer takedown

- family: `treasury-auction-supply-concession` · mechanism: liquidity_provision · instruments: IEF and TLT, long after high and short after low primary-dealer takedown at coupon auctions, against five short-Treasury ETF peers, 2008 to 2020
- outcome: rejected at G1 mechanism test (book not run): positive average inside the placebo cloud, under the percentile bar, gross about half of round-trip cost
- lesson: First valid test of the Treasury leg of the dealer-takedown story: auction sessions were found as value changes and the event-date count fell inside the card's own validity window, so this is a verdict, not an artifact. IEF and TLT showed no dealer-inventory concession. The average was small and right-signed, but not distinguishable from time-shifted dates and below cost. The thirds disagreed (the middle one wrong-signed) and longer horizons turned wrong-signed rather than building. The placebo bar lay near cost, so an effect of cost size would have shown.
- avoid: Do not refile with another z_cut, hold, tenor subset, ETF pair or peer set, and do not flip the sign: a mirror chosen from this result is a new trial. Do not count this and H-0238 as two independent tests: same dealer-share dates (K-0038, K-0257). Do not rerun the plain auction calendar (H-0127).
- open questions: Not loadable: on-the-run yields, futures, dealer positions. Untested: stress-only version, split by tenor or side, duration-matched peers (K-0074). Needs a new information source, not another cut of these events.
- related: H-0221, H-0238, H-0225, H-0127, H-0038

## H-0278 – US macro-release beta premium in crypto, learned - spot top-20, BTC core plus a release-day tilt into top LightGBM picks (beta x release clock x VIX)

- family: `variance-risk-premium-timing` · mechanism: risk_premium · instruments: Binance spot top-20 coins: BTC core plus a one-day long tilt into learned high-beta picks on US release eves
- outcome: rejected at G1 mechanism test: wrong-signed, near the bottom of the placebo cloud; first dev block empty, strategy not run
- lesson: The release-day beta premium did not show in crypto: picks of high-beta, high-residual-risk coins on release eves did worse than the same kind of coins on ordinary days, in both usable dev blocks, so it is not decay. The placebo bar lay below cost, so a cost-clearing effect would have been visible. One- and two-day results were negative and only the one- to two-week ones slightly positive: slow drift or beta, which the card listed as a kill. The eve count was far below the card's forecast, unexplained.
- avoid: Do not file the mirror (underweight high beta on eves): a flipped sign chosen after the result is a new trial. Do not loosen the eve definition or the model to raise counts; events on one date share that date. A further US-release clock for crypto coins, whatever the learner, is the same evidence again (H-0268, H-0130).
- open questions: Untested: BTC alone as a time series around release sessions, intraday bars around the release, and a ridge-with-products control (never run, the gate stopped first). First check the real count of release eves on the crypto calendar, because the forecast and the observed number of event dates differ by a large factor.
- related: H-0268, H-0130, H-0189, H-0042, H-0045, H-0052, H-0274

## H-0279 – Pension glide-path duration demand - after a funded-status jump (stocks up, Aaa yields up), 60/40 bond sleeve in TLT instead of IEF for 5 sessions

- family: `pension-glide-path-duration-demand` · mechanism: flow_structural · instruments: Stock-bond core with the bond sleeve in TLT after a funded-status jump; TLT, TLH, EDV marked against SPY, IEF, SHY, AGG, IEI; daily ETFs 2004-2020
- outcome: rejected at G1: right-signed, gross above cost, positive in every third, but just under the placebo percentile bar; bar above cost; strategy not run
- lesson: Long-duration Treasury funds beat shorter peers after a stocks-up, corporate-yields-up week by more than the round trip, but the same funds on shifted dates also earned a positive average and the event stayed just under the percentile bar. The effect was nil on the first session and kept building toward a month, close to the card's own slow-drift kill shape, and the latest third was far the weakest. The marked set is long minus short duration, so yield direction and generic duration drift (K-0074, K-0263) are not separated. Bar above cost: a cannot-tell, not a refutation, and not evidence of pension flow.
- avoid: Do not retune the quantile, hold or weights, swap in other long funds, or refile as LDI or pension rebalancing flow: same dates, new trials. Trigger dates overlap H-0131 and H-0046 (K-0038). Gross above cost is not an edge for a minority sleeve held a week a few times a year.
- open questions: Does anything survive a duration-matched control (long end against belly, both marked, or yield-up weeks without the equity leg)? Is the funded-status interaction more than 'long bonds after yields rose'? Pension flow data is not loadable.
- related: H-0131, H-0046, H-0048, H-0072, H-0038

## H-0280 – Announcement-risk premium in currency carry - six G10 currency trusts, long 2 highest / short 2 lowest yield across each CPI, payrolls and FOMC release, 2 sessions

- family: `variance-risk-premium-timing` · mechanism: risk_premium · instruments: Six G10 currency trusts, long two highest and short two lowest home yield across CPI, payrolls and FOMC windows; SHY, SHV, BIL peers; daily 2007-2020
- outcome: rejected at G1: average far under cost, well under the placebo percentile bar, only one of three dev blocks positive; strategy not run
- lesson: No announcement-risk premium is visible in currency carry at daily trust bars. The high-minus-low yield spread earned about nothing over the release window: gross a small fraction of the round trip, the shifted-date placebo mean near zero (so no generic carry drift to blame), the first two thirds slightly negative and only the latest positive. Every other horizon was negative and more so at longer holds, so the spread did not build into or out of the release. The average is nowhere near cost in either direction, so the placebo bar above cost leaves no obvious hidden tradable effect. This is a null, not a near miss.
- avoid: Do not retune legs or exit lag, rank on another yield, flip to short carry, or narrow to FOMC days after this result: subsets or flips of the same events are new trials (K-0026). Trusts and dates are shared with the fx-delayed-overshooting cards (K-0281, K-0038).
- open questions: The documented premium is FOMC-only; CPI and payrolls were pooled to reach exposure and may have diluted it. An FOMC-only version is a subset, a new trial, and would need a tilt on an always-invested core. Intraday FX is not loadable.
- related: H-0042, H-0045, H-0052, H-0207, H-0216, H-0070, H-0179

## H-0281 – Muni reinvestment-season demand - long national muni ETFs vs short duration-matched Treasury ETFs in June-July and December-January, flat otherwise, monthly

- family: `muni-reinvestment-calendar-flow` · mechanism: calendar · instruments: Seven national muni ETFs long against four Treasury ETFs short in June, July, December, January, flat otherwise; Treasuries as peers; daily ETFs 2007-2020
- outcome: rejected at G1: right-signed, gross above cost, positive in every third, but just under the placebo percentile bar; bar above cost; strategy not run
- lesson: Muni ETFs beat Treasury peers over the in-season month by more than the round trip, in every third (the latest among the strongest, not the usual decay of K-0060), against a slightly negative shifted-month placebo mean. It still fell just under the percentile bar, and the bar lies above cost: a cannot-tell, not a refutation. The shape is not a clean seasonal wave: about as much was earned in the first week as over the month, it dipped at two weeks, then rose again toward six weeks. Independent evidence is a few dozen month starts paired inside seasons. At the point estimate a spread held a third of the year gives a small annual gain next to the Sharpe margin the book needs.
- avoid: Do not retune season_months, add or drop months, or swap the ETF sets: same dates, new trials. Do not refile as muni seasonality or a January effect. Consistency across thirds is not confirmation: duration and credit were not matched (K-0074, K-0263) and the reference overlaps dev.
- open questions: Is the in-season gap separable from ordinary muni-minus-Treasury drift in other months (a full-year control)? A new card needs a duration-matched hedge, an argued annual gain, and the first-week shape as the claim. Muni flow and issuance data are not loadable.
- related: H-0217, H-0223, H-0077, H-0053, H-0048

## H-0282 – Carry with a crash-state switch across bond, gold and currency ETFs, learned - 14 ETFs, long/short 2-month sleeves, LightGBM on yield-implied carry, volatility and VIX beta x VIX and Baa-Aaa state

- family: `cross-asset-carry` · mechanism: risk_premium · instruments: 14 bond, gold and currency ETFs; long/short two-month sleeves from a learned carry score with stress-state inputs
- outcome: rejected at G1 mechanism test: leg entrants slightly trailed peers, far under the placebo bar, gross below cost; book never run
- lesson: Carry ranked across bond, gold and currency ETFs with a learned stress-state switch gave leg entrants nothing over peers. Events and dates were ample, so the mean was not noise-limited, though the placebo bar sat above cost. Horizons flipped sign with no build, the first block was empty from warm-up (K-0163) and the latest was negative (K-0060). The switch itself was never seen: no per-state averages or ridge control ran (K-0135). The carry input was a crude proxy (long rates for short-rate gaps; gold carry is only minus the bill rate).
- avoid: Do not refile with other tree counts, top_n, state thresholds, another credit spread or yield proxy: same ETFs and month-ends, a new trial each. Do not refile plain currency carry on the same trusts (H-0280, H-0179 share them).
- open questions: Carry measured properly (forwards, futures roll, short rates) is not loadable. A cheaper test: a plain carry rule with event averages by calm and stress state, or a small tilt on an always-invested core.
- related: H-0280, H-0179, H-0073, H-0070, H-0182, H-0176, H-0143

## H-0283 – US news diffusing into foreign markets at monthly horizon - after a large US month, 12 developed country ETFs vs SPY in the US move's direction, dollar-neutral, 1-month hold

- family: `peer-lead-lag-diffusion` · mechanism: cross_asset_information · instruments: a dozen US-listed developed-country equity ETFs marked against SPY (IVV, DIA, IWB as unmarked peers), dollar-neutral, month-end decisions after a large US month, one-month hold, 2001 to 2020 dev
- outcome: rejected at G1 mechanism test: abnormal return near the placebo mean and gross a fraction of cost; strategy not run
- lesson: The US-leads-foreign monthly diffusion claim is not visible in US-priced country funds. The average was about the placebo mean, the earliest third was positive, the middle third wrong-signed and the latest about zero, and the horizon profile alternated in sign instead of building toward a month. The funds are priced at the US close, so the time-zone lag is already removed and the slower diffusion part is what is left; it is not there. Independent evidence is the event months, each shared by a dozen funds.
- avoid: Do not retune us_window_days, z_entry or the hold, or add more country funds or a currency hedge, hoping to find a month where it works: the pooled test is at the placebo mean, so there is nothing to tune. Do not refile it as a weekly or daily US-to-foreign version; mrel and H-0234 already found daily to weekly lead-lag null.
- open questions: Untested: a side split (UP versus DOWN months), a beta-matched peer set (the foreign basket carries a beta gap to SPY that flips sign with the state, K-0074), local-currency returns, foreign futures at their own close, and emerging markets. The placebo bar lay above cost, so a small effect is unresolved, but the point estimate gives no hint of one.
- related: H-0013, H-0066, H-0247, H-0234, H-0087, H-0173, H-0235

## H-0285 – Gold-to-platinum disaster-risk gauge on a 60/40 core - weekly SPY/IEF tilt toward equities when gold is rich against platinum relative to its own 10-year history, away when cheap

- family: `disaster-risk-premium-timing` · mechanism: risk_premium · instruments: SPY against IEF, weekly tilt around a stock-bond core; signal from monthly gold and platinum prices
- outcome: rejected at G1 on the book: event study passed, but net Sharpe fell below the benchmark and the bootstrap bound of the difference was below zero
- lesson: The idea is not refuted: the event study cleared the placebo bar, was right-signed in every third and gross was far above cost, though about half the average was generic stock-over-bond drift (high placebo mean). The book still lost: active return was positive and the information ratio matched the Scout's own arithmetic, yet Sharpe ended below the benchmark and drawdown was deeper. Inferred, not reported: a trending ratio keeps the trailing z mostly positive, so the tilt added equity risk faster than active return, and it overweights stocks in fear states where crashes continue. The first third had few events, so signal history was probably missing before the view start (K-0108).
- avoid: Do not retune tilt or window_months, add a stress or trend filter, or swap in another metal or commodity ratio under a new name: same stock-bond tilt, same dates. Do not file another state-variable equity tilt without stating its expected average equity weight against the benchmark and comparing with a static mix of the same average exposure (K-0005).
- open questions: Does the gain sit in the overweight or the underweight side? No by-side report exists. A tilt forced to average the benchmark weights (symmetric, capped, or volatility-scaled), or the gauge used as a drawdown marker, would be a different claim. Delivered signal history before 2002 is needed for the early years to count.
- related: H-0055, H-0061, H-0177, H-0003

## H-0286 – VIX and credit stress time momentum crashes, learned - LIQ-500 long-only monthly top fifth, LightGBM on 12-1 momentum and beta x VIX, Baa-Aaa change, market state

- family: `cross-sectional-momentum` · mechanism: behavioral · instruments: liquid US stocks (LIQ-500), long-only monthly top fifth of a learned momentum and beta score crossed with VIX and credit state
- outcome: rejected at the G1 mechanism test: entrants lagged peers and the same-stock placebo, right-signed in one of three blocks; strategy never run
- lesson: The momentum-switch claim found no support. Entrants lagged the other members and did worse than the same stocks on shifted dates, short horizons were negative and nothing built toward a quarter. Only the earliest third was positive; the later two were wrong-signed. So the model neither kept the calm-market momentum premium nor found a rebound in beaten-down high-beta stocks. Inferred: entrants differ in beta from peers in opposite directions in calm and panic states (K-0074), and dev holds few panic episodes to learn from. The ridge control and the by-state split never ran (K-0135, K-0218), so a wrong learner cannot be separated from wrong features.
- avoid: Do not flip the sign into a contrarian rule or retune n_estimators or top. Do not add more date-level states to the gbm: volatility, credit, calendar and drawdown states have now all failed as conditioners (K-0162). Do not refile under a momentum-crash or state-dependent momentum name; it is the same family and trial count.
- open questions: Make the panic the event itself (for example the first month after a bear-market low, beta-matched peers, no model) so the pooled test is the state test (K-0218). Dev holds only a few such episodes, so only a large effect would show.
- related: H-0054, H-0143, H-0098, H-0099, H-0061, H-0242

## H-0287 – Delayed FX overshooting net of carry - six G10 currency trusts, monthly, long the 3-month 10y-yield riser and short the faller inside each yield-level half, 2-month cohorts

- family: `fx-delayed-overshooting` · mechanism: cross_asset_information · instruments: six G10 currency trusts, monthly dollar-neutral cohorts sorted by home ten-year yield change inside carry halves
- outcome: rejected at G1 on the book: event study narrowly passed, but net Sharpe was far below the T-bill hurdle and the bootstrap bound was not above zero
- lesson: Matching on carry did not kill the reading: risers beat fallers inside yield-level halves, right-signed in every third, placebo mean near zero, gross above cost and growing from the first week to the longer horizons, clearing the bar where H-0179 stopped just under it. As a book it was too small: gross Sharpe was low, the short leg earned almost nothing, costs took a large part of the rest, and six trusts with monthly decisions give little power. The middle third was strongest and the latest weakest (K-0060). Carry is only proxied by the ten-year level and risk-on beta is not controlled.
- avoid: Do not retune lookback_months or hold_months, add the Swedish trust, or refile as yield momentum or yield-differential sorts on these trusts; the family has several trials on the same dates and this pass follows a near miss from the same data. Do not state an absolute Sharpe hurdle without the expected annual gain of the book.
- open questions: Which leg and which side carry it (no split reported)? A beta-matched control, short-rate carry (not loadable), or more currencies would test whether the effect is separate from risk-on exposure and large enough to matter. ETFs have no forward data, so G4 is the ceiling.
- related: H-0179, H-0207, H-0216, H-0062, H-0177
