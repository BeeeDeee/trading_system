# Lab knowledge base

Durable findings across hypotheses (per-hypothesis lessons are in lessons.md). Append-only: a correction
is a new entry that supersedes the old one. Written by the Librarian, the Chair and the owner;
rendered by the framework.

## Markets and mechanisms

### K-0012 US stock intraday-return reversal is fragile

A weekly long/short on intraday-return reversal in LIQ-500 beat T-bills in dev on the point estimate and against random entries, but not in the S&P 500 universe, with most of the return in the earliest era and a peaked parameter choice, the same pattern as research 5.

*confidence medium · 2026-10-06 · human · evidence: H-0007; research 5*

### K-0024 Large-cap short-horizon event anomalies vanish; mandated-flow events survive

Five-session event studies on documented US single-stock anomalies (ex-dividend run-up, stale 52-week-high breakouts, insider purchase filings, correlated-peer catch-up, abnormal volume, predicted earnings dates) found nothing distinguishable from time-shifted placebos among the most liquid stocks, and gross effects were far below spread cost. The only two events with an effect that cleared or nearly cleared the placebo bar were driven by mandated flows rather than information or sentiment: the month-turn beta spread and index inclusion. Together with K-0012 this suggests the large-cap short-horizon cross-section is efficient at this cost level, and the remaining candidates are flow events.

*confidence medium · 2026-10-09 · librarian · evidence: H-0010; H-0011; H-0012; H-0013; H-0014; H-0015; H-0016; H-0017*

### K-0038 The month-turn high-beta advantage passes the placebo test but fades in the later years

Two designs on the same month-turn window in liquid US stocks (a high-minus-low beta spread, and a long-only rotation between a high-beta and a low-beta quintile) both cleared the mechanism test against time-shifted placebos, and in both the effect was strongest in the earliest third of the sample and weakest in the latest, in the rotation reversing sign. The two cards share events and data, so this is one piece of evidence seen twice, not two confirmations. It fits a published flow effect that is being arbitraged away, or a beta payoff that depends on the bull-market era. The rotation also gave no drawdown protection relative to the market. A month-turn beta claim should be expected to fail sub-period and publication-decay checks unless a new design shows the latest years separately.

*confidence medium · 2026-10-12 · librarian · evidence: H-0016; H-0025; K-0027; K-0030*

### K-0039 Large-cap earnings-date events fail the placebo test: premium, surprise, delay

Real release dates now support three claims in liquid US stocks over a five-session window: a long premium around the predicted date (H-0023), surprise drift at concurrent filings (H-0024) and a short on late releases (H-0026). None cleared the placebo bar. Surprise drift is a near miss whose bar lies above cost, so it is a 'cannot tell'; the delay signal has a bar below cost and reversed sign in the latest third, so it is not tradable in this form. Large-cap releases are pre-announced and heavily covered, so timing and surprise are likely priced quickly. With K-0024, further date-based earnings cards in this universe have a low prior unless they change the horizon to the release session, the stocks to less-covered names, or the data to announced dates.

*confidence medium · 2026-10-12 · librarian · supersedes K-0037 · evidence: H-0023; H-0024; H-0026; K-0024; K-0034*

### K-0046 The release-session reaction drift reproduces on the same events in three book designs, and the long side alone shows it

Three cards built on the same real-release-date reaction events (a long/short book, a fixed-slot long/short book, and a long-only tilt on positive reactions) each cleared the placebo bar with gross above cost and a positive sign in every third of the sample. They share events, so this is one piece of evidence seen three times, not three confirmations. What is new: the positive side alone carries drift, so the effect is not only a short-side artifact, and within the positive-only set it weakens from the earliest to the latest third while staying positive. The effect is real in an equal-weight event study but small next to cost: the market-neutral books lost to T-bills, and the long-only tilt on an always-invested core came nearest to a pass, beating the market on the point estimate with a reliable bound but not by the required margin.

*confidence low · 2026-10-14 · librarian · supersedes K-0043 · evidence: H-0028; H-0031; H-0033; K-0043*

### K-0049 Crypto forced-flow rebounds exist before stress but a taker cannot keep them

The conditional rebound after fast, high-volume, taker-dominated moves in liquid crypto perps (H-0035, both directions) left a positive average trade after modeled taker costs and beat random-timed trades, so a liquidity-provision effect appears to exist. It did not survive costs at twice the model, and its profit sat in the first two thirds of the 2020-2022 dev period while the last third lost. Together with the hourly reversal finding of study mrel-1h (harvestable only as a maker) and the daily dip-buy H-0006 (could not tell), the pattern is that crypto reversal is paid to whoever provides liquidity at the stress moment and is small or negative for a taker who enters a candle later with optimistic slippage. The effect looked faster than the hold: the result halved with a one-candle later fill. Whether it is absent in sustained crashes is untested.

*confidence low · 2026-10-14 · librarian · evidence: H-0035; H-0006; prior_studies mrel-1h*

### K-0060 Short-horizon effects that clear the pooled placebo test are usually weakest or reversed in the latest third of dev

Across the lab's event studies that cleared or came near the placebo bar, the effect is typically largest in the earliest third of the dev period and smallest in the latest, in several cases with the opposite sign: month-turn beta, index inclusion, trading-window flow, short-horizon reversal, weekday mood in speculative stocks, twin-ETF gaps and perp funding crowding. Only earnings-reaction drift stayed positive in every third, and it also weakened. New: the pattern also holds for a full strategy that passed its absolute and bootstrap bars, the BTC-led altcoin catch-up (H-0040), where the middle third carried most of the return and the latest third lost, so G2 killed it on concentration. The three crypto perp cards (H-0035, H-0039, H-0040) share one short dev window, a single boom-and-bust cycle, so their thirds are regimes rather than independent samples, and the latest third was the weakest in each. A pooled result therefore overstates what a card can expect going forward. A Scout should expect decay by default and state the latest-third sign as a kill condition. Three equal blocks of one history cannot separate publication decay from a change of regime or cost level.

*confidence medium · 2026-10-15 · librarian · supersedes K-0052 · evidence: H-0016; H-0017; H-0025; H-0027; H-0029; H-0032; H-0035; H-0036; H-0037; H-0039; H-0040; K-0038; K-0046*

### K-0063 Fed-calendar equity premia against bonds: positive on average, near the placebo bar, not tradable, weakest lately

Two designs on the Fed's pre-announced calendar, the scheduled announcement sessions (H-0042) and the even-week cycle of FOMC time (H-0045), both gave a positive equity-over-bond or high-beta-over-low-beta average that was inside or just under the time-shifted placebo cloud. The two live at different horizons: the announcement design shows its gain on the announcement session only, while the cycle design shows nothing at one session and builds over several, so the cycle result is not the announcement-day effect again. Both are weakest in the latest third of dev, which includes publication, and gross is thin relative to cost. A design that marks both sides (even long, odd short) gives a placebo mean near zero, which is a cleaner test than the one-sided H-0042, where part of the gain was generic equity drift. A further Fed-calendar card on equities and Treasuries has a low prior unless it changes the instrument (index futures, equity-only comparison) or the horizon; this extends K-0060 without superseding it.

*confidence low · 2026-10-16 · librarian · evidence: H-0042; H-0045; K-0060; K-0034*

### K-0083 On real earnings dates only own-price-move events cleared the placebo test; no such book survived

On real 8-K earnings dates the mechanism tests that cleared the placebo bar condition on the stock's own price move at or around the release: reaction drift (H-0028, H-0031, H-0033), the pre-release reversal (H-0064) and, new, the post-release give-back of year-long winners (H-0068). Sorts on a second variable or another stock did not (H-0024, H-0026, H-0027, H-0032, H-0067, H-0066), nor did date-only premia (H-0023). New: H-0068 shows a slow own-price sort can pass, but only at the margin, with the mean in the earliest third and the effect still building beyond the hold: slow drift, not an announcement effect. Its market-neutral book lost to T-bills like those of H-0028, H-0031 and H-0064; only the long-only H-0033 came near. Hindsight pattern, not a tested rule. State the expected annual gain of the book, not the per-event gap.

*confidence low · 2026-10-20 · librarian · supersedes K-0081 · evidence: H-0028; H-0031; H-0033; H-0064; H-0068; H-0023; H-0024; H-0026; H-0027; H-0032; H-0066; H-0067; K-0064*

### K-0088 Short VIXY timing: the unconditional roll-down is the effect

Two cards short the VIX-futures ETP VIXY on a timing rule: over scheduled macro-release steps (H-0052) and in steep contango of the implied-volatility curve measured directly from index options (H-0073). Both had positive averages with gross many times cost, and in both time-shifted placebos of the same instrument earned most of the average, so the rule added little beyond holding the short. Both effects grew roughly evenly with the horizon, the shape of carry, not of an event. K-0070 left implied volatility measured directly as an untested control; the slope is now that control for the carry reading and it does not rescue the idea. In H-0073 the effect was clearly weaker in the later thirds of dev (K-0060), so the roll-down itself may have shrunk. Untested: tail days and drawdown of a timed versus an untimed short, borrow cost, and the actual futures curve. A further short-VIXY timing card has a low prior unless it argues a tail-risk gain, not an average one.

*confidence low · 2026-10-21 · librarian · evidence: H-0052; H-0073; K-0070; K-0060; K-0025*

### K-0090 CFTC speculator positioning through commodity and currency ETFs: levels and weekly changes both come out empty

Two designs on the same CFTC non-commercial positioning and almost the same commodity, metal and currency ETFs found no tradable effect: monthly positioning levels against their own history (H-0057) and the weekly change in speculator net position traded for five sessions (H-0051). Averages were about zero or wrong-signed and inside the placebo cloud, with no consistent sign across the thirds of dev: the levels design was positive only in the earliest third, the changes design only in the latest. In H-0051 the short horizons were flat and only the longest leaned the predicted way. Likely reasons are the reporting lag (entry days after the as-of date), futures roll and tracking noise in the ETFs, and physical trusts that do not hold the futures. The published premiums concern futures, so this does not refute them. A third ETF-based CFTC card has a low prior unless it changes the instrument to the futures themselves or controls for the market's own past return.

*confidence low · 2026-10-25 · librarian · evidence: H-0051; H-0057*

### K-0110 Net repurchasers versus issuers: filing-anchored pass, no release flow, no slow drift

The same repurchaser-versus-issuer sort was tested at three anchors in LIQ-500. Anchored to the quarterly filing, a five-session spread cleared the placebo bar clearly (H-0019). Anchored to the real release it did not, built slowly and reversed lately (H-0027). As a slow style premium, the route K-0041 left open, new entries to the extreme quintiles over a quarter (H-0086) averaged below same-stock placebos, were slightly negative in the first weeks, and faded from clearly positive in the earliest third to clearly negative in the latest. Reading: the filing-anchored pass was filing-linked news or an early-era effect, not a trading-window flow and not a drift visible in large caps. Caveats: the placebo bar lay well above cost, repurchasers have lower beta than issuers so late bull years bias the raw comparison (K-0074), no split by side was reported, and the year-long hold was never simulated. Treat the family as closed for event-study cards in LIQ-500 unless beta-neutral, side-split or in less covered stocks.

*confidence low · 2026-10-29 · librarian · supersedes K-0041 · evidence: H-0019; H-0027; H-0086; K-0041; K-0060; K-0074*

### K-0119 Daily reversal in liquid crypto perps: four conditioners found none

Daily designs on the top perps (2020-2022 dev) conditioned the big moves on funding level (H-0039), funding change (H-0049), perp-versus-spot volume (H-0071) and, new, a US implied-volatility stress gate with both sides marked (H-0081). None gave an average clearly above the placebo cloud with the predicted sign; H-0039 barely cleared, in one episode. In H-0049, H-0071 and H-0081 longer horizons turned negative, the shape of continuation. The placebo bar lay under cost in H-0071 and H-0081, so not a power problem. A positive third was a different third each time: regimes of one boom-and-bust cycle (K-0060). The unconditional daily reversal among these perps was never reported and is the missing control. Open interest and liquidations are not loadable; maker-side reversal (K-0049) and smaller pairs are untested.

*confidence low · 2026-10-31 · librarian · supersedes K-0085 · evidence: H-0081; H-0071; H-0049; H-0039; H-0006; K-0085; K-0084; K-0049; K-0060*

### K-0121 Holders' capital-gain overhang does not predict a short-horizon edge in liquid US stocks: two designs, both wrong-signed

Two designs gated the news response of liquid US stocks by holders' unrealized gain. H-0009 followed volume-shock moves that agreed with the 12-month gain and lost money. H-0091 used real earnings-release reactions and long gain-overhang, short loss-overhang stocks, a contrast built to cancel generic reaction drift; its average was wrong-signed, below every time-shifted placebo, negative in every third of dev and at every horizon, and absent in the first session. The shape is slow drift, not an announcement effect, and fits the winner give-back of H-0068 (K-0083) because overhang is mostly a past-winner marker. A beta gap between legs (K-0074) was not neutralized; no split by news sign or no-release control sort was run. So a disposition channel is not supported in large caps over days, and the opposite sign is not shown to be an effect either. A new overhang card should separate good-news and bad-news cells and match legs on beta and past return.

*confidence low · 2026-11-01 · librarian · evidence: H-0091; H-0009; H-0068; K-0083; K-0074; K-0060*

### K-0127 A predicted-release fundamentals sort cleared the placebo bar but not cost, and grew rather than decayed

K-0083 found that on real 8-K dates only sorts on the stock's own price move cleared the placebo test. Earnings seasonality (H-0093) sorts on a second variable and cleared the percentile narrowly, with a placebo mean near zero and a bar below cost; the composite sort H-0032 did not. Its shape fit the claim (small early, larger by the end of the week, flat beyond) but gross stayed below round-trip cost. The latest block was the strongest, the reverse of K-0060, yet the first block had almost no events, so only two blocks are usable. This weakens K-0083 without refuting it. The date hit rate was never measured. A further predicted-window fundamentals sort in LIQ-500 has a low prior unless gross is argued clearly above cost.

*confidence low · 2026-11-01 · librarian · evidence: H-0093; H-0032; H-0092; K-0083; K-0126; K-0060; K-0064*

### K-0128 Supply-side crypto sorts did not find the expected laggard in four designs; persistent coin identity carries the average

Four cards tried to short coins on a supply-side characteristic: young spot listings (H-0004, could not tell), perps aged between one month and one year (H-0058, wrong-signed), the first weeks after a perp launch (H-0082, wrong-signed) and, new, the fastest token supply growth within beta halves (H-0085). In H-0085 the time-shifted placebo of the same coins was about as negative as the marked average, so the sort picks persistent coin identity (old slow-issuance coins against emission-heavy ones) and says nothing about timing. In the dev window the slow-issuance side lagged, and the sign swung with the cycle across thirds, as in H-0058, so beta-matching legs by halves did not cure the confound that K-0074 names. Only protocol issuance was visible, not vesting unlocks. All of it sits in one boom-and-bust window (K-0006). A further overhang or dilution card has a low prior unless it uses within-coin timing (changes in issuance), matches on prior return, or sees unlock schedules.

*confidence low · 2026-11-03 · librarian · supersedes K-0107 · evidence: H-0085; H-0058; H-0082; H-0004; K-0107; K-0074; K-0006; K-0025*

### K-0143 Learned earnings-reaction cards: ownership, event time and non-filed gaps added nothing

K-0141 asked for a new information source or for the interaction to be reported directly. Both came in and failed. Institutional ownership with arbitrage risk (H-0102) gave entries below same-stock placebos, gross a fraction of cost and a slow-drift horizon shape. Event-time features of the latest reaction scored over all members (H-0104), tested as picks only the gbm makes against a ridge, were also below placebos and grew with horizon instead of fading. Overnight gaps with no filing and earnings windows excluded (H-0105) went wrong-signed against the ridge. With H-0095, H-0100 and H-0101, five learned cards in the reaction family have died on the mechanism test, and none beat the plain reaction rule of H-0033; the only near miss (H-0100) had a bar under cost. Second variables did not add at the release (K-0083), and a learned combination of them does not either. A further learned card on release reactions or overnight news in LIQ-500 has a low prior. Untested: other stocks (not loadable) and holds beyond a week argued from the slow build.

*confidence low · 2026-11-06 · librarian · supersedes K-0141 · evidence: H-0102; H-0104; H-0105; H-0101; H-0100; H-0095; H-0033; K-0141; K-0083*

### K-0148 Sector-ETF flow days: the constituent reversal did not reproduce once market-wide stress was removed

H-0106 found a reversal after sector-ETF flow days that beat placebos and covered cost (K-0146), but its sector moves were mostly market-wide. H-0107 removed that by construction: the push was the wrapper's move residual to SPY, stocks with an own filing that day were excluded, industry ETFs added flow days outside market stress. Entries were no better than same-stock placebos, gross was about half of cost, the first sessions were negative, ten sessions flat, and the thirds disagreed in sign. The placebo bar lay above cost, so a small effect was unresolved, but nothing suggests a hidden tradable one. The H-0106 pass most likely belonged to market-wide stress days (K-0084), not to wrapper-specific basket flow. The cards also differ in model, entry rule and side, so this is a lean, not a refutation. Untested: ordinary-day control, up-push side, ridge rule. A further ETF-flow card has a low prior without a stress control or ownership data.

*confidence low · 2026-11-06 · librarian · supersedes K-0146 · evidence: H-0107; H-0106; K-0146; K-0084; K-0024*

### K-0160 The linear reversal score in the volatile half of liquid stocks did not reproduce when re-specified

K-0155 read H-0115 as a clean liquidity concession: a ridge score in the high-volatility half of a liquid universe beat same-stock placebos, covered cost, kept its sign in every third and eased after the first week. H-0117 re-used the claim with the score rebuilt from the lesson text, new leg entries as the event, and a buffered, beta-neutral book as the change. Its entries stayed under the placebo percentile bar, gross per entry was under round-trip cost, a large share of the average was earned by the same stocks on shifted dates, the latest third was much weaker, and the effect grew toward the longest horizon instead of easing. The two cards differ in inputs, event definition and trial luck, so this is not a refutation of H-0115, and it is not a confirmation either. Reading: the volatile-half concession is, so far, one pass that did not repeat, with a market-exposure reading (K-0074) still open. Treat it as unconfirmed; the nonlinear failures of K-0155 stand. A further card on this score needs the exact H-0115 inputs, a beta-matched or volatile-versus-calm control, or a different information source.

*confidence low · 2026-11-08 · librarian · supersedes K-0155 · evidence: H-0117; H-0115; H-0094; H-0103; H-0112; K-0155; K-0074; K-0060*

### K-0162 Learned date-level state and calendar interactions in liquid US stocks: two nulls and one near miss at a legal deadline

Two learned cards gave a gradient-boosted score date-level inputs that are the same for every stock on a date: month-turn and macro-release clocks (H-0098) and volatility and drawdown state (H-0099). Both ended with entries no better than same-stock placebos and gross far under cost. A third, the October and December tax-deadline clocks interacting with holders' loss state (H-0118), came closer: right-signed, placebo mean near zero, gross just above round-trip cost, percentile just under the bar, and a bar above cost, so a small real effect is not excluded. Unlike the usual decay (K-0060) its earliest third was wrong-signed and the later two positive, and the horizon profile was slow rather than a quick release. So the only date-level conditioner that did not read as null is a clock tied to a dated legal deadline, and that is one near miss on a part-time book. In none of the three could the model's use of the date inputs be seen. The reading of K-0137 stands for month-turn, macro-release and volatility states: switching a static tilt with them adds nothing. A further card of this type should report how the state was used, or be a tilt on an always-invested core.

*confidence low · 2026-11-09 · librarian · supersedes K-0137 · evidence: H-0118; H-0098; H-0099; H-0110; K-0137; K-0152; K-0027; K-0034; K-0060*

### K-0169 Learned large-cap sorts: the dollar price grid and macro-cleaned residuals add nothing either

K-0166 listed fundamentals, ownership, attention, calendar, tax clock, return-distribution shape and information-asymmetry markers as learned conditioners that did not lift a short-horizon large-cap sort above cost. Two more sources failed. H-0122 used the price level on the dollar grid (next-session hold, picks only a gbm makes against a ridge): entries beat peers slightly, but a sizeable share was earned by the same stocks on shifted dates, gross was a small fraction of cost, and the effect was largest early and grew with the horizon. H-0123 split the weekly move into a cross-asset part and a residual for a ridge: entries matched placebos, gross was near zero, and the thirds disagreed. In both the placebo bar lay below cost, so not a power problem. In the most liquid stocks neither a behavioral microstructure input nor a cross-asset input brings gross near a taker's round trip. Any grid effect probably sits in low-priced names or needs resting orders. A further learned conditioner has a low prior.

*confidence low · 2026-11-10 · librarian · supersedes K-0166 · evidence: H-0122; H-0123; H-0121; H-0117; K-0166; K-0152; K-0142; K-0160; K-0060*

### K-0179 US risk-state inputs do not visibly re-order the crypto cross-section over days

Three cards conditioned a crypto coin sort on a TradFi state. A VIX-gated reversal in perps (H-0081) was inside the placebo cloud and below cost. A learned sort on beta, idiosyncratic risk and liquidity crossed with VIX and real-yield shifts (H-0130), tested as the picks only the gbm makes against a ridge on the same features, was positive on the point estimate but inside the cloud, below cost, flat or negative at one and ten days, with almost all of the gain in one third of dev and about nothing in the latest. The third, a VIX-switched momentum card (H-0124), never produced a score. So the flight-to-quality ladder story (levered altcoin holders de-risking with a lag after a US shock) found no usable ordering at the daily to weekly scale, and nonlinear state-by-characteristic interactions added nothing over the linear control, as in liquid US stocks (K-0162). Caveats: one boom-and-bust window, events on few dates, the sign flip between risk-off and risk-on was never reported, and the beta gap between picks is not neutralised (K-0074). Not tested: slower horizons, BTC alone as the traded asset, funding or stablecoin data as the transmission channel.

*confidence low · 2026-11-11 · librarian · evidence: H-0130; H-0081; H-0124; K-0119; K-0162; K-0142; K-0074; K-0006*

### K-0180 Stock-bond flow: a rally-side control did not reproduce the H-0046 pass

H-0046 passed the event study on band-breach days of both directions, so stress rebound could not be separated from rebalancer flow (K-0068). H-0050 (quiet trigger) was slightly wrong-signed. New: H-0131 kept only the rally side, where no stress rebound exists. Equities lagged bonds, above a negative placebo mean (equity premium) but inside the placebo cloud, gross about equal to cost, latest third reversed, and the effect grew with horizon out to weeks: slow drift, not a week-long concession. Two different controls now fail to reproduce the pass, so the reading that H-0046 caught generic reversal after large spread moves and stress rebound (K-0084) is stronger. Still a lean: triggers differ, the H-0131 placebo bar lay above cost, H-0050 was thin. Four equity ETFs share dates, so independent evidence is the event dates. A further daily-ETF mechanical-flow card has a low prior unless the flow is seen where it trades.

*confidence low · 2026-11-11 · librarian · supersedes K-0068 · evidence: H-0131; H-0050; H-0046; H-0002; K-0068; K-0084; K-0060; K-0034*

### K-0185 Earnings-reaction drift in liquid US stocks lives in the first weeks; held a quarter it matches same-stock placebos

On real 8-K dates a large positive reaction cleared the same-stock placebo over the first week in three designs (H-0028, H-0031, H-0033). H-0136 held the same kind of events to the next release. The abnormal return stayed positive, above cost, positive in every third with the latest among the strongest, and grew with horizon. But placebos of the same stocks on shifted dates earned more on average, so beyond the first weeks the set marks stocks that do well in any quarter (repeat positive reactors, persistent winners; K-0025, K-0184). This answers the open item of K-0143 (holds beyond a week) with a negative, and it is not the later-year large-cap decay of the literature, since the latest third did not weaken. Caveats: raw peers (K-0074); confirming releases of held stocks overlap; the book was never run. A longer-hold card on the plain rule has a low prior; only a control matched on reaction history could separate timing from identity.

*confidence low · 2026-11-12 · librarian · evidence: H-0136; H-0028; H-0031; H-0033; H-0104; K-0025; K-0046; K-0083; K-0143; K-0184*

### K-0194 15m crypto perp taker rules at the US open: coin-specific volume selection in alts did not lift the breakout above cost

K-0192 found that of four breakout conditioners on BTC and ETH only a narrow-range one cleared round-trip cost, and that fragilely. H-0142 changed the cross-section instead of the state: only liquid alts with a coin-specific opening-volume shock, both sides, exit at the US close. It was worse than the unselected BTC/ETH rule. Derived gross per trade was near zero against a round trip that is larger for alts, trades were plentiful, the bootstrap bound of the mean net trade was below zero and drawdown was deep with little exposure. So the idea that a breakout carries information only when the coin has its own news did not transfer from stocks to crypto at taker cost in 2020-2022; the three variants that used a market-wide state or selection (volatility, alignment, coin volume) all failed and only contraction came close. A selection that picks high-volume alts probably picks high-beta flow in a factor-driven market. Unmeasured: the no-filter and lowest-volume controls, side split and thirds, because the judge does not run them (K-0193); and the maker route and holds longer than a session.

*confidence low · 2026-11-13 · librarian · supersedes K-0192 · evidence: H-0142; H-0137; H-0138; H-0139; H-0140; K-0192; K-0193; K-0006; prior_studies 16*

### K-0197 Perp crowding markers: no reproducible edge in six cards

Six cards used leveraged-demand markers of liquid crypto perps: funding level (H-0039), funding change after crashes (H-0049), perp-versus-spot volume (H-0071), a US stress gate (H-0081), a learned momentum-by-basis score (H-0134) and, new, a slow own-history basis sort in half-year cohorts (H-0145). None cleared the same-coin placebo test with a bar under cost. H-0145 is a cannot-tell: right-signed with a negative placebo mean, so not coin identity, but the cloud was wide, the early third wrong-signed and the middle third carried the average. Open interest and liquidations remain unmeasured; the plain linear basis sort was never reported. Low prior for another crowding card on these perps without forced-flow data or a multi-cycle history.

*confidence low · 2026-11-13 · librarian · evidence: H-0145; H-0039; H-0049; H-0071; H-0081; H-0134; K-0119; K-0006*

### K-0199 Volatility risk premium: the cross-section of stocks by loading on volatility innovations is empty too

K-0129 read the failed implied-over-realized rankings as inferred evidence that any premium is global and cancels in a relative sort, and left a time-series design as the only open route. H-0155 tested the cross-sectional form of the global premium directly: liquid stocks most hurt by VIX innovations, matched on beta and idiosyncratic volatility, held for months. Entries were right-signed in every third, but the same stocks on shifted dates earned far more, short horizons were negative and there was no build to a quarter, so the sort picks stocks that do well anyway and timing adds nothing. Beta was held fixed by cell, so the usual beta confound (K-0074) is an unlikely excuse; the placebo bar lay above cost but the event mean was below the placebo mean, so power was not the limit. The family now has five cards across stocks, ETFs and a volatility ETP. The loading was estimated from a noisy collinear regression; loadings from option prices are not loadable. A further card here has a low prior unless it is a time-series design across many markets with an always-invested control.

*confidence low · 2026-11-14 · librarian · supersedes K-0129 · evidence: H-0155; H-0084; H-0073; H-0052; H-0055; K-0129; K-0074*

### K-0200 Session-VWAP setups on BTC/ETH five-minute perps: four directions, none pays at taker cost

Four cards from one leaflet traded the UTC-session VWAP and its bands on BTC and ETH five-minute perps: continuation after acceptance outside the bands (H-0147), a fade of a rejected band-edge test (H-0148), the re-entry after a failed excursion (H-0149) and a held VWAP test continuing to the far band (H-0150). All died at G1 with negative net Sharpe, a bootstrap bound below zero and drawdown over the limit. Trade counts were large, several times the forecast for the two later setups: the faster clock buys events, not gross per event. Derived gross per trade (from mean net trade and cost share; not reported by the judge) was closest to cost for H-0147 and a small fraction of cost for the others. H-0149 and H-0150 take opposite sides of the same re-entries and both lost, so no direction is left to flip. With H-0137 to H-0142 and study 16 these are nine price-level taker rules on BTC and ETH with one fragile near pass (K-0194). Owner controls did not run (K-0193). Untested: maker execution, holds beyond a session.

*confidence low · 2026-11-14 · librarian · evidence: H-0147; H-0148; H-0149; H-0150; H-0137; H-0142; K-0193; K-0194; prior_studies 16*

### K-0201 Quarter-horizon stock sorts: nine designs, none beat the same-stock placebo, which takes most of the average

Since K-0111, five more designs held liquid US stocks on a quarter-long label and ended at the mechanism test: asset growth by cash-flow discretion (H-0146), healthy cheap stocks (H-0151), large share-count jumps (H-0152), bond-proxy dividend stocks by rate state (H-0154) and aggregate-volatility loading (H-0155). With H-0054, H-0059, H-0083 and H-0086 that is nine, none passed: wrong-signed (H-0151); below the placebo mean (H-0154, H-0155, H-0086); mostly placebo identity (H-0146, H-0059); tiny in a wide cloud (H-0152); near misses with bars above cost (H-0054, H-0083). In the new cards the placebo mean was positive and about as large as the event mean: the sort picks stocks that earn on any date. Entry-only events remove that trap but widen the cloud (K-0111). Four of the five were long-only against raw peers (K-0074, K-0153). The three learned cards reported no ridge control and no split by state or side (K-0135). A further quarter-horizon stock sort has a low prior unless it reports the linear control and a beta-matched peer set.

*confidence low · 2026-11-14 · librarian · supersedes K-0111 · evidence: H-0146; H-0151; H-0152; H-0154; H-0155; H-0086; H-0083; H-0059; H-0054; K-0111; K-0074; K-0153; K-0135*

### K-0204 Credit-shock news into stocks: plain leverage and volatility sorts both fail

K-0203 asked for a volatility-only control of the two learned credit-shock passes (H-0126, H-0158). H-0159 supplied it: a beta-matched volatility sort in credit-specific shock weeks was inside the placebo cloud, gross far under cost, bar under cost, so not a power problem. The earlier thirds, with the 2001-2002 credit episode wrong-signed as in H-0128, were wrong-signed; only the latest was positive. The effect grew steadily with horizon, the shape of slow drift. Neither leverage nor volatility alone carries the passes, so they needed their combined inputs and the model, or were luck from the family's trial count. Not measured: widening against tightening weeks, leg split, episode split, ridge control (K-0135). Stress rebound (K-0084) remains the leading reading. A new card needs a new information source, not another sort on this shock.

*confidence low · 2026-11-14 · librarian · supersedes K-0203 · evidence: H-0159; H-0158; H-0126; H-0128; K-0203; K-0172; K-0135; K-0084*

### K-0208 Implied volatility as a signal for ETFs and stocks: the premium reading and the information reading are both empty

Cards built on implied volatility measured from options have now tested two opposite readings across stocks, ETFs and a volatility ETP. The premium reading (rich implied over realized pays the holder or seller, ranked across assets or timed in one) found no relative signal, and short-VIXY timing was mostly roll-down (K-0088, K-0199). H-0163 tested the opposite: an excess move in an ETF's own implied-vol index, net of the VIX and of the ETF's price move, as information flowing to the underlying. It was right-signed but inside the same-ETF placebo cloud, below cost, flat at short horizons and larger only at ten sessions, with only the latest third positive. So neither sign of an index-level implied-vol signal has produced a tradable ETF effect in the dev window. Caveats: the vol series are available only next morning and several were discontinued in 2022; option-level data (skew, volume, open interest) is not loadable and was never tested. A further index-level implied-vol card has a low prior.

*confidence low · 2026-11-14 · librarian · evidence: H-0163; H-0084; H-0073; H-0155; H-0055; H-0052; K-0088; K-0199; K-0084*

### K-0209 Daily cross-asset ETF event cards: the latest third is weak or negative again, and near misses are slow drift

Four more ETF event cards ended at the mechanism gate: excess equity put demand as a contrarian equity-over-bond signal (H-0165), the Asia-Pacific pre-holiday run-up (H-0167), the stock-and-Treasury hedge-failure rebound (H-0168) and the trend-follower deleveraging spillover (H-0169). None cleared the same-instrument placebo bar. In all four the latest third of dev was negative, and in three of them the earliest or the middle third carried the average, so K-0060 now holds for stress, positioning and calendar cards in ETFs. The two right-signed near misses (H-0165, H-0169) differ in shape: one built slowly toward two weeks, the other faded within two weeks; neither looks like a flow that is absorbed in a session. Marked ETFs on one date share that date, so independent evidence is the number of event dates, which was a few dozen to a few hundred, and the placebo cloud stayed wide in the stress-based cards. Neither the bond condition in H-0168 nor the positioning condition in H-0169 improved on generic stress rebound (K-0084).

*confidence low · 2026-11-15 · librarian · evidence: H-0165; H-0167; H-0168; H-0169; H-0041; K-0060; K-0084; K-0034*

### K-0219 Estimated macro-factor exposure in liquid US stocks: the slow-trend form also fails the same-stock placebo

K-0212 covered dated macro-shock weeks mapped to stock exposures. H-0178 tested the slow-trend form: stock exposures to rates, oil and the dollar crossed with each factor's own multi-month trend, as a learned long-only score held two months. Entries averaged below the same stocks on shifted dates, gross was just under round-trip cost, the latest third was wrong-signed and nothing built toward longer horizons. The score marks persistent exposure identity, not a rotation that follows the trend. Caveats: no split by trend sign, ridge control not run (K-0135), market beta of the picks not neutralised (K-0074). A new macro-to-stock card needs a new information source.

*confidence low · 2026-11-18 · librarian · evidence: H-0178; H-0116; H-0114; H-0170; K-0212; K-0204; K-0074; K-0135; K-0060*

### K-0221 S&P 500 membership changes: three horizons, no book; the slow average sits in one era

Membership-change cards in liquid US stocks now span three horizons: additions only over five days (H-0017), additions plus deletions over five days (H-0022) and both directions over sixty sessions with a year-long hold (H-0181). The first two ended just under the placebo bar. The third reached the bar at the margin with a clearly larger average than at shorter horizons and a negative placebo mean, so the slow-build reading of K-0093 was right about the shape. It gave no strategy: almost all of the average came from the middle third of events, the earliest and latest thirds were about zero (K-0060), and in the book the long deletion leg earned while the short addition leg lost, leaving gross near zero. Reading, inferred: the deletion side holds whatever effect exists, and additions are momentum that keeps running. A few dozen events a year at small slots caps the gain of any such book. Further cards on the same events are retries; untested are the deletion leg alone as a tilt on a core, acquisitions excluded, and a control matched on prior-year return.

*confidence low · 2026-11-19 · librarian · supersedes K-0093 · evidence: H-0181; H-0017; H-0022; H-0113; K-0093; K-0060; K-0207*

### K-0222 ETF sorts on price-derived state: five designs, none above same-ETF placebos

K-0217 listed four sorts of country and asset-class ETFs that did not beat the same ETFs on shifted dates. A fifth, H-0182, changed the horizon and state: a learned score on multi-year overextension crossed with trend, held for a quarter in sleeves. Entrants averaged slightly below the same-ETF placebos, wrong-signed at every horizon and in all dev blocks, so no early-era effect faded. The placebo bar was above cost and events were plentiful, so a slow state does not escape the null by building over time. The five designs share ETF identity and few dates: close to one piece of evidence seen five times. Not tested: the plain linear sort, a ridge control, a beta-matched peer set, the state as a dated event. Low prior for another ETF sort on price, trend, path, volatility or overextension state.

*confidence low · 2026-11-19 · librarian · supersedes K-0217 · evidence: H-0182; H-0176; H-0143; H-0060; H-0087; K-0217; K-0184; K-0163; K-0135; K-0074; K-0060*

### K-0223 Oil-specific shock underreaction: the US-stock pass did not reproduce in a second cross-section

The delayed response to oil-specific news has been tried in three settings: SPY against Treasuries (H-0056, wrong-signed), a learned stock sort in a liquid US universe (H-0114, passed the mechanism test but not as a book, latest third wrong-signed) and, new, a plain rule on single-country equity ETFs with both legs marked and exposure estimated (H-0173). The ETF version was right-signed but inside the same-ETF placebo cloud, gross about equal to round-trip cost, the earliest third wrong-signed, and the effect gone or reversed by two weeks. The card pre-registered that failure meant the H-0114 pass was US-specific or luck. Reading: the oil channel has one unreplicated pass; independent evidence is a few oil episodes, not thousands of events, because several marked ETFs share each date. Not reported: split by oil direction and by leg. A further oil-to-equity cross-section has a low prior.

*confidence low · 2026-11-20 · librarian · evidence: H-0173; H-0114; H-0056; H-0132; K-0220; K-0074; K-0060*

### K-0224 Korean segmented-venue demand: price-premium catch-up and volume-surge fade both fail the placebo test in Binance perps

Two cards used the Upbit KRW market as a segmented retail venue transmitting into Binance perps. A daily sort on the Upbit price premium (H-0076) was slightly wrong-signed and far under cost. A rare Korea-specific volume surge with an up-move, traded as a fade (H-0174), was right-signed against a negative placebo mean but inside the cloud, under cost, and positive only in the 2022 bear third, where a short of a high-beta alt against an equal-notional BTC and ETH hedge profits from beta (K-0074). Early thirds were wrong-signed: pump continuation in the 2021 boom. So neither the price gap nor the volume surge shows a tradable daily lag; the sign pattern follows the crypto cycle (K-0006), not the Korean event. The control of Korea-specific against global surges was not reported, so the segmentation claim itself is untested. Delisted Korean coins are missing, which biases against the short. Intraday arbitrage speed and withdrawal frictions are not measurable at daily resolution.

*confidence low · 2026-11-20 · librarian · evidence: H-0174; H-0076; H-0125; K-0006; K-0074; K-0060*

### K-0228 Cross-market signals at monthly horizons: equity-bond pairs null, carry-laden targets near the bar

Four cards used a signal read in one market to predict another over months. Past bond returns against equities, as a country cross-section (H-0087) and as a US time series (H-0177), left nothing beyond the same assets on shifted dates, and the stock-level macro-trend form (H-0178) was no better. Yield changes into G10 currency trusts (H-0179) and on-chain user growth into crypto coins (H-0180) were right-signed, built with the horizon and had a placebo mean at or below zero, so they were not plain identity, but both ended just under the percentile bar with the bar above cost, the latest third weakest, and the confound untested: the predicted assets are carry and beta carriers (high-yield currencies, alt coins), so a risk-on loading could explain the sign (K-0074). The pattern is a lean, not a rule: the signals tied to core asset-class prices were null, those tied to a different information source near the bar. Independent evidence in all four is a few regimes, not hundreds of events, so the gate resolves only a large effect (K-0026, K-0034). A further card of this type needs a beta- or carry-matched control and a side split.

*confidence low · 2026-11-20 · librarian · evidence: H-0177; H-0179; H-0180; H-0087; H-0178; K-0026; K-0034; K-0060; K-0074*

### K-0229 Liquid crypto perps: own-past-return sorts over days show neither continuation nor reversal; the sign follows the cycle

K-0119 found no daily reversal under four conditioners and K-0182 recorded that crypto momentum itself was unscored. H-0186 now scored the plain linear form: a walk-forward ridge on one-day, one-week and weeks-two-to-four returns with volume, volatility and funding controls, entries to both legs of daily cohorts in the top perps. The average was barely positive, well inside the same-coin placebo cloud with a placebo mean near zero, gross per entry a fraction of round-trip cost, and the placebo bar above cost, so only a large effect could have shown. The 2021 boom block went against continuation and the 2022 bear block for it, as in the other perp cards (K-0006, K-0224), and horizons gave no build. Reading: in this window liquid perps show no tradable cross-sectional timing content from own past returns at daily to weekly scale, in either direction; any sign belongs to a block of the one boom-and-bust cycle. Not measured: ridge coefficients, side split, a rule without a fitted model, other perps. Low prior for another own-return momentum or reversal card on these perps unless it adds a new information source.

*confidence low · 2026-11-21 · librarian · evidence: H-0186; H-0134; H-0124; H-0039; H-0049; H-0071; H-0081; K-0119; K-0182; K-0196; K-0006*

### K-0230 Perp range breakouts: front-loaded at 15 minutes, slow drift at daily scale

The stop-cascade claim has now been tested at two clocks on liquid Binance perps. At 15 minutes (H-0063) continuation existed but was front-loaded: a one-candle later fill erased it. At daily closes (H-0187) a coin-specific, volume-confirmed first close outside a quiet range, BTC-hedged, showed almost nothing the next session and an average that grew with the horizon out to ten days, the shape of slow drift, not a cascade spent in a burst. The average at the primary hold was positive, about equal to round-trip cost, and inside the same-coin placebo cloud, with the placebo bar above cost. So the fast version is too early for a taker and the slow version is not separable from persistent coin identity or beta. With the BTC/ETH price-level taker rules (K-0194, K-0200) and the own-return sorts (K-0229), no breakout or trend rule on these perps has beaten its control. Untested: the long-horizon placebo, a beta-matched control and a side split; one boom-and-bust window (K-0006).

*confidence low · 2026-11-21 · librarian · evidence: H-0187; H-0063; K-0194; K-0200; K-0229; K-0006*

### K-0232 Three calendar clocks for the high-beta advantage: early-heavy event gap, no book beats SPY

The claim that high beta is paid on scheduled-information days has now been tried on three clocks: the month turn (H-0016, H-0025; K-0038), the Fed calendar (H-0042, H-0045; K-0063) and, new, the predicted earnings-season weeks in liquid US stocks (H-0189). The newest cleared the same-quintile placebo test with gross just above cost, the best event-level result of the three, and still lost as a book: gross Sharpe was barely above SPY, the active return was below the cost drag, and the bound of the difference was below zero. In all three the gap is largest in the earliest third and thin in the latest (K-0060), and the early blocks include the 2009 rebound when high beta led, so a market-direction reading (K-0074) is not excluded. A long-only rotation holds the low-beta leg most of the time, which the event study, scoring both legs, does not test; no core-only or static low-beta control exists (K-0153). A fourth beta clock has a low prior unless it reports the static low-beta control or works as a tilt on an always-invested core.

*confidence low · 2026-11-22 · librarian · evidence: H-0189; H-0016; H-0025; H-0042; H-0045; K-0038; K-0063; K-0027; K-0060; K-0074; K-0153*

### K-0234 A scheduled non-information flow event in large caps (post-split) also failed: past-winner give-back, not drift

K-0024 named non-information flow events as the remaining candidates in liquid US stocks after information and sentiment events failed. A published scheduled one of that kind, the sessions after a forward-split ex-date, was tested against same-stock time-shifted placebos and failed: the abnormal return of split stocks was below the placebo mean and wrong-signed in all dev blocks, most in the latest. Split stocks are past winners, so the sign fits give-back, the same direction as the post-release winner give-back and the nearness-to-high identity results (K-0083, K-0184). The surviving flow events remain the mandated ones (index changes, month-turn); price-grid and clientele stories have no support in the most liquid names. Low prior for another nominal-price or retail-clientele card in LIQ-500; smaller, lower-priced stocks are untested and not loadable.

*confidence low · 2026-11-22 · librarian · evidence: H-0191; K-0024; K-0083; K-0184; K-0060; K-0169*

### K-0236 Nearness to the 52-week high: no timing content alone, and as a conditioner on release reactions it adds nothing visible

K-0184 closed plain near-high sorts (H-0011, H-0083, H-0135: they pick persistent winners) and left open nearness to the high as a conditioner on a dated own-price event. H-0192 tested it: large positive earnings reactions closing near the one-year high, as an overweight on an always-invested S&P 500 core. The mechanism cleared the placebo bar only at the margin, positive in every third, the shape of plain reaction drift (K-0046, K-0185); the book beat SPY on the point estimate with a reliable bound but missed the Sharpe margin, as H-0033 did. The anchoring increment over plain reaction drift is not separated, and cost drag was several times the Scout's tilt arithmetic with no core-only control (K-0153). Reading: the anchor is at best a re-selection of plain post-earnings drift. Low prior for another near-high card unless it reports the plain-drift control and a core-only run.

*confidence low · 2026-11-23 · librarian · supersedes K-0184 · evidence: H-0192; H-0011; H-0083; H-0135; H-0033; K-0046; K-0153; K-0185*

### K-0238 Large-cap reversal: event and calendar conditioners stay near cost

K-0237 found no-news reversal in liquid US stocks near cost however the droppers were selected. Two more conditioners came in. H-0196 added the firm's own buyback bid: net repurchasers in an open trading window, after no-news drops. The average just covered cost and sat inside the same-stock placebo cloud, almost all of it from the earliest third (the 2008-2009 crisis), with a negative first session. H-0198 added the reporting cycle in a linear score: the interaction picks cleared the placebo bar only at the margin, gross about cost, and the long-only book lost to SPY after turnover cost. Selection by news state, supply-shock footprint, value, quality, buyer of last resort or reporting cycle has not produced a rebound clearly beyond cost. What remains concentrates in crisis liquidity stress (K-0084, K-0060). The corporate-bid and blackout-window controls were never run by the judge. A further conditioner on LIQ-500 reversal has a low prior.

*confidence low · 2026-11-24 · librarian · supersedes K-0237 · evidence: H-0196; H-0198; H-0195; H-0188; H-0030; H-0108; H-0064; H-0115; H-0117; K-0084; K-0060; K-0207*

### K-0239 Insider purchases in liquid US stocks: a slow near miss at monthly horizon, still no usable drift

K-0235 covered three designs at five sessions and left longer horizons open. H-0200 used them: purchase value over market cap ranked among each week's new filers, held four weeks, both sides marked. The average was right-signed against a negative placebo mean and above round-trip cost, but fell just under the placebo bar, which lies well above cost, so a small effect is unresolved. It was nil in the first sessions and grew toward the longest horizon, the shape of slow drift, not a filing-week reaction. The earliest third (2008-2009 crisis) was strongest and the middle third wrong-signed; unlike H-0193 the latest third was positive, though smaller, so the K-0235 reading 'only the crisis era' is softened, not reversed. Raw top-versus-bottom comparison carries a size and beta gap (K-0074) of the same order as the average, and no side split was reported, so relative stake is not separated from small beaten-down firms. Dollar thresholds, learned rankings, first-after-quiet and relative stake have now all failed to give a tradable result at weekly to monthly horizons in LIQ-500. Untested: size- and beta-matched peers, the long side alone as a tilt, less covered stocks (not loadable).

*confidence low · 2026-11-24 · librarian · supersedes K-0235 · evidence: H-0200; H-0193; H-0194; H-0012; K-0235; K-0074; K-0060; K-0135*

### K-0241 BTC-led altcoin catch-up: proportional sizing and the down side did not cure it

K-0058 read the long-only BTC-led catch-up rule as strong at its primary setting but dependent on a high threshold and one sub-period. H-0202 replaced the binary lag cut-off by a beta-implied expected catch-up with proportional sizing and added the down direction, keeping threshold, window, hold and leader. It was not more stable: it died at the first gate, with a clearly negative net result, a bootstrap bound of the mean net trade below zero, and costs a multiple of the gross per trade. So the parent's pass at that gate looks tied to the long-only binary-lag form, and the claim that sizing by expected gap makes the threshold matter less is not supported. The lag side after a BTC drop and the dose response (do larger expected gaps catch up more) were not separated, because the judge does not report side splits or per-trade terciles (K-0193). A beta-implied gap is a gross-up of the full beta move and probably overstates what is realised in four hours. The family now has two rejections and a parked duplicate; further variants have a low prior, and the owner's forward test is the clean evidence.

*confidence low · 2026-11-24 · librarian · supersedes K-0058 · evidence: H-0202; H-0040; H-0074; K-0058; K-0059; K-0060; K-0193*

### K-0249 S&P 500 quarterly share-update pressure: the event passed pooled, the long side alone did not clear; no book

H-0201 cleared the placebo bar with both sides marked, positive in every third, but its book lost: the long leg earned and the short leg lost (K-0240). H-0205 isolated the long side as a tilt on an always-invested core, with the other members as peers. Increase names beat other members on the point estimate and gross was above cost, but same-stock placebos also earned a positive amount and the event stayed under the percentile bar. The gain again came in the last sessions before the rebalance, flat at shorter horizons, and the middle third was near zero. So the pooled pass cannot be attributed to the long side; the decrease side, the contrast with other members or noise near the bar remain open. The two cards share events, so this is one piece of evidence seen twice. H-0205 was rebuilt without the parent's code, so event equality is unverified. A further card on this event needs the decrease side as a tilt, a size- and beta-matched peer set, and a core-only control; the long-only form has a low prior.

*confidence low · 2026-11-26 · librarian · supersedes K-0240 · evidence: H-0205; H-0201; H-0113; K-0240; K-0207; K-0153; K-0074*

### K-0256 Expectation ratchet at the next release: an owner check outside the judge shows the reversal on both legs

The previous earnings reaction predicts the opposite direction around the next release in liquid US stocks (H-0197, rebuilt with real dates in H-0204; one piece of evidence seen twice, the second sign chosen after the first result). New: an owner check on the real data outside the judge, with equal-weight members as the market, found no bug. Both legs carry the reversal (the top-reaction leg lagged the market, the bottom-reaction leg beat it), each with beta near one, so it is not a beta artefact, and the sign held in three sub-periods. This corrects the earlier reading that the long leg alone carried it: that came from the book (K-0207); the event study shows both. Pooled t-statistics overstate the evidence because events cluster in earnings seasons. The idea is post hoc on this sample; a flipped H-0197 is not a rescue, and any reversal card needs its own mechanism and counts H-0197 as a trial in post-earnings-announcement-drift. It did not clear the deflated Sharpe hurdle.

*confidence low · 2026-11-27 · librarian · supersedes K-0246 · evidence: H-0204; H-0197; H-0068; K-0083; K-0185; K-0207; K-0074; owner answer to query 1606, 2026-11-27*

### K-0258 Closed-end fund catch-up: the tilt on a 60/40 core also fails; the event is real and too small for any book

K-0216 left one book form untested: the long fund leg alone as a small tilt on an always-invested core identical to the benchmark. H-0213 ran it. The event study cleared the same-fund placebo bar again by a wide margin, with gross per event many times the model cost and a positive sign in every third. The book beat the benchmark on the point estimate only; the Sharpe margin was far short and the bootstrap bound was below zero. Small capped slots funded from the core move a stock-bond book little, tracking error is large next to the active gain, and cost drag took a large part of it. The judge's ETF-tier cost probably understates thin closed-end funds. The book also earned well under what the event average implies; cap skipping, raw-peer abnormal returns and costs were not separated. Five books (H-0077, H-0078, H-0079, H-0175, H-0213) now share one event: market-neutral, pooled, slow-hold and tilt forms. The event is a real but non-tradable effect for this lab; a further hold, threshold, slot, class or anchor variant is the same evidence again.

*confidence medium · 2026-11-28 · librarian · supersedes K-0216 · evidence: H-0213; H-0175; H-0079; H-0078; H-0077; K-0216; K-0153; K-0064*

### K-0259 Fed purchase operations at daily level: bond leg and equity leg both empty, the Fed calendar route is closed

K-0210 listed four Treasury ETF supply-flow cards with nothing visible. H-0212 added the equity side on the same New York Fed operation dates: SPY overweighted on the settlement session and underweighted on quiet sessions inside a programme, with IEF and near-cash ETFs as peers. The average was small and inside the same-instrument placebo cloud, gross was a fraction of round-trip cost, the placebo bar lay under cost (a null with power), the earliest third was wrong-signed, and the effect grew with the horizon, the slow-drift shape that fits QE years being bull years rather than a flow on the settlement day. H-0164 and H-0212 share operation dates, so this is one piece of evidence seen twice (K-0038). Neither the purchased bucket nor equities responds visibly on the purchase or settlement session. Untested and not loadable: futures, on-the-run yields, purchase-size dose response. A further daily card on the Fed operation calendar has a low prior.

*confidence low · 2026-11-28 · librarian · supersedes K-0210 · evidence: H-0212; H-0164; H-0038; H-0127; H-0048; K-0210; K-0038; K-0063*

### K-0260 Scheduled US rate-news days: three cards on the same dates, all null

Three cards used the same trigger, a large two-year Treasury yield move on a CPI, payrolls or FOMC release day, with a five-session hold: G10 currency trusts on the dollar side (H-0207, a right-signed near miss, latest third negative), EM against developed country ETFs on the dollar-funding channel (H-0211, wrong-signed), and, new, LIQ-500 stocks sorted by a learned score on funding structure (H-0214). H-0214 was wrong-signed, its percentile far under the bar, and same-stock placebos earned more than its entries; the earliest third was the worst. They share event dates, so this is one piece of evidence seen three times (K-0038, K-0257), and across currencies, country ETFs and stocks it shows no delayed response that survives a placebo. Untested: a same-size yield move on non-release days, yield-up against yield-down, the ridge-with-products control, and trigger dates outside the three release types. A further card on these dates has a low prior unless it brings a different information source or one of these controls.

*confidence low · 2026-11-28 · librarian · evidence: H-0214; H-0207; H-0211; H-0162; K-0248; K-0257; K-0038*

### K-0261 A published index-roll calendar did not show up as a concession in single-commodity energy funds

K-0024 named mandated flows as the only short-horizon events that cleared placebos, and that pointed at pre-announced calendars. The commodity-index roll window, read in front-month natural gas and gasoline funds against unmarked energy funds (H-0215), is a mandated and fully published flow, yet the marked funds did not underperform the peers over the window by more than the same funds did on shifted dates; the effect was tiny, mixed in sign across thirds of dev, and gone or negative at ten sessions. The reading that fits is that a large, scheduled, price-insensitive order is front-run and absorbed before a daily fund bar shows it (sunshine trading), or is visible only in the futures calendar spread, which is not loadable. So being mandated is not enough: the flow also needs to be unannounced or to meet a limit on arbitrage that the daily fund price reveals. Single card; the earlier crude-only card H-0208 was parked without a gate run. Treat as a lean, not a refutation of the futures-level claim.

*confidence low · 2026-11-28 · librarian · evidence: H-0215; H-0208; K-0024; K-0180; K-0209*

### K-0262 US rate news into the dollar: the non-release-day control is null

K-0248 and K-0260 left one control open for the delayed-overshooting reading: the same large two-year yield move on days without a CPI, payrolls or FOMC release. H-0216 supplied it with one liquid dollar ETF, the yield's sign marked, a calm-VIX filter and release days excluded. The average was wrong-signed, the placebo percentile far under the bar, other horizons about zero with no build, and only the latest block right-signed. The placebo bar lay near cost, so a gross effect above cost would have been visible. With H-0207 (scheduled days, right-signed near miss), H-0211 and H-0214 (null on the same dates) and the monthly home-yield sort H-0179, the rate-into-dollar delayed-response story has no support in daily bars on scheduled or unscheduled days; the H-0207 near miss is best read as dollar drift or luck. Caveats: daily bars cannot show a reaction inside the first hours; yield-up and yield-down were not split. A further rate-trigger dollar card has a low prior unless it uses intraday data or a different information source.

*confidence low · 2026-11-28 · librarian · supersedes K-0248 · evidence: H-0216; H-0207; H-0179; H-0211; H-0214; K-0248; K-0260; K-0257*

### K-0270 Clock conditioners of crypto perp reversal: the weekend state adds nothing

Two conditioners built on the clock rather than on the coin have been tried on liquid Binance perps over days: the session a coin-specific move came from (H-0120) and whether it happened while TradFi and fiat rails were closed over the weekend (H-0226). Neither gave reversal that beat its control. In H-0226 the Monday entrants of a learned long and short book moved slightly against the predicted direction, did worse at longer horizons, and were negative in the boom block and positive in the bear block. With the funding, stress and volume conditioners (K-0119) and the plain linear own-return sort (K-0229), no tested conditioner of reversal among these perps is visible at daily to weekly scale. Any such reversal is probably faster than a multi-day taker can reach (K-0049) or belongs to one boom-and-bust cycle (K-0006). Caveat: weekday control, linear control and side split were not measured because G1 stops at the mechanism test.

*confidence low · 2026-11-30 · librarian · evidence: H-0226; H-0120; H-0081; H-0186; K-0119; K-0229; K-0049; K-0006; K-0163*

### K-0272 Stress rebounds: absent also in gold bought on a stock-crash day, weakest lately

A rebound after forced selling shows as a positive pooled average in daily crypto dip-buying (H-0006), fifteen-minute crypto cascades (H-0035), stocks against Treasuries (H-0041), relative reversal among G10 currency trusts (H-0070) and, new, gold and silver bought after a sharp US stock selloff on which the metal also fell (H-0228). In each it is near, not clearly beyond, the time-shifted placebo, and the latest third of dev is weakest or negative. H-0228 changed the design on purpose: the bought asset was not the one under fundamental stress and had little beta to stocks, so a beta confound (K-0074) is a poor excuse. Its average was still mostly gold's own drift, the earliest third carried it (probably the 2008 episode), the next session was slightly negative and the gain appeared only at ten sessions: continued selling then slow drift, not a quick concession. The placebo bar lay far above cost, so this test is blind to small effects, but none is suggested. Stress-day cards share a handful of crisis episodes, so independent evidence is far smaller than the event count. New stress-rebound cards are largely the same evidence again, whichever asset is bought.

*confidence low · 2026-11-30 · librarian · supersedes K-0084 · evidence: H-0228; H-0070; H-0041; H-0035; H-0006; H-0168; K-0084; K-0060; K-0074; K-0209*

### K-0273 Contrarian sentiment timing of stocks against bonds: two gauges, same right-signed near miss

Two cards used a gauge of speculative bearish demand, net of the market's own move and volatility, to tilt stocks over Treasuries for a week: the Cboe put/call ratio (H-0165) and leveraged-twin fund volume (H-0229). Both were right-signed, placebo mean near zero, gross above cost, at or just under the placebo bar. In both the earliest third carried the average, the latest was weak (K-0060), and the gain kept building toward two weeks: slow drift, not a hedge unwind. In H-0229 the tilt book did not beat the 60/40 core even before costs. The gauges overlap in dates, and the early crisis years may be stress rebound (K-0084). Neither card ran a state-free or one-sided control. A third gauge for the same tilt has a low prior.

*confidence low · 2026-12-01 · librarian · evidence: H-0229; H-0165; K-0244; K-0209; K-0060; K-0084*

### K-0274 Stablecoin supply shocks do not re-order the crypto cross-section; the aggregate filter was a cannot-tell

K-0179 left stablecoin data as the untested channel into the crypto cross-section. H-0230 used issuer-level mint and burn shocks of fiat-backed stablecoins in a learned sort of liquid spot coins on beta and liquidity, with a week-long hold. Picks lagged peers and the same-coin shifted-date placebo, gross was under cost, short horizons were negative with no build, and both blocks with events were wrong-signed. The earlier on/off filter on DefiLlama totals (H-0005) was a cannot-tell: that series is recomputed (K-0002) and the basket was confounded. Reading: no sign that new dollars reach less liquid coins with a lag a next-open taker can use. Caveats: one boom-and-bust window (K-0006); USDT and non-Ethereum issues missing; mint versus burn and ridge control not reported. Untested: a BTC-only time-series switch with an always-invested control. Low prior for another cross-sectional stablecoin card.

*confidence low · 2026-12-01 · librarian · evidence: H-0230; H-0005; H-0130; K-0179; K-0002; K-0006; K-0128; K-0196*

### K-0277 Monthly option-expiration hedge cycle: null in a stock cross-section and at the index

The dealer delta-hedge cycle around the monthly expiration (buying into expiration week, selling after) has been tested twice in the family option-expiration-hedging-flows. H-0020 sorted liquid US stocks by dollar volume as a proxy for option activity; H-0233 marked SPY against Treasury ETFs on both sides of the cycle, the cleaner design (K-0063). Neither cleared the time-shifted placebo bar, and gross was at or under round-trip cost in both. In H-0233 the earliest third carried the average, the middle third was wrong-signed, and ten sessions was negative, so neither a burst nor a slow drift is visible (K-0060). Both cards use the same third-Friday dates, so this is close to one piece of evidence seen twice. The direct dose measure, option open interest by strike, is not loadable, so a weak proxy is not separated from an absent effect. A further calendar-only expiration card has a low prior.

*confidence low · 2026-12-02 · librarian · evidence: H-0233; H-0020; K-0060; K-0063; K-0244*

### K-0278 Foreign equity into US stocks: a new source, still null

K-0219 and K-0266 closed the macro-exposure forms of the family and said a new card needs a new information source. H-0234 supplied one with a direct economic link, foreign equity markets read through ETFs net of the US market and mapped to US stocks through estimated exposure. It ended at the mechanism test inside the same-stock placebo cloud, gross far below round-trip cost, placebo bar near cost, so power was not the limit. Longer horizons turned negative instead of building, so it is not slow diffusion either. Across rates, oil, dollar, credit, commodities, curve and now foreign equity, a stock sort on return-estimated exposure times an outside move has produced no effect that beats placebos and cost in liquid US stocks. Reading: estimated exposures mostly mark persistent stock identity, and the large-cap cross-section absorbs outside news within days. Untested: exposure from reported data, not loadable.

*confidence low · 2026-12-02 · librarian · evidence: H-0234; H-0116; H-0114; H-0178; H-0222; H-0123; K-0219; K-0266; K-0220; prior_studies mrel*

### K-0279 H-0197 loss is a genuine reversal: last quarter's release reaction predicts the opposite at the next release

An owner check outside the judge on real data (LIQ-500, dev window, five sessions around the predicted next release) found that both legs carry the reversal: stocks with the strongest reaction last quarter underperform the market over the window, stocks with the weakest reaction outperform it, each with a beta near one, and the sign holds in all three dev blocks. So H-0197's loss is not a sign bug or a beta artefact. Pooled t-statistics overstate it because events cluster in earnings seasons. A reversal card would be a post hoc idea and must count H-0197 as a trial in post-earnings-announcement-drift.

*confidence medium · 2026-12-02 · human · evidence: owner script on sharadar_sep + sec_8k_item202 with H-0197 compute_events, 2026-12-02; #1606; figures in the ack to #1606*

### K-0282 Home-closure country-ETF effect: the Asia-Pacific pass did not extend to a partial set of other regions

K-0205 left the home-closure country-ETF effect as one pass and one long-side near miss, both on Asia-Pacific holidays, and asked for many more closure dates. H-0235 applied the same idea to closures in Latin America, Russia, mainland China and the Nordics, with the push set by the US equity move instead of the ETF's own move. Only part of the intended exchanges had calendars. On that subset the average was at the placebo mean, small against cost, flat at one session, negative at longer horizons, and wrong-signed in the latest block. So the effect has not been seen outside Asia-Pacific, but the test covered a minority of the intended markets and the placebo bar lay above cost, so the answer is a lean, not a refutation. The Asia-Pacific pass may be specific to those holidays, or trial luck. Untested: ordinary-day control, split by exchange.

*confidence low · 2026-12-03 · librarian · supersedes K-0205 · evidence: H-0235; H-0133; H-0161; H-0157; K-0205*

### K-0286 Crypto spot coin timing: a dated own-price event (reclaim of the one-year high) also fails the same-coin placebo

K-0196 closed two coin-characteristic sorts of the Binance spot cross-section (nearness to the one-year high, a learned trend score) and left dated own-price events open. H-0240 tested one: the first close above the one-year closing high after a deep drawdown, in the top-100 coins. Events earned less than the same coins on shifted dates, the placebo mean being large and positive in the boom years; the effect was largest at five days and faded at longer horizons, the latest block was negative and the first was nearly empty because of the one-year history requirement. The event count also fell short of the G1 minimum. So no coin-level sort or dated own-price event in crypto spot has beaten its same-coin control; what remains untested is BTC alone as the traded asset and the maker route. One boom-and-bust window (K-0006).

*confidence low · 2026-12-04 · librarian · supersedes K-0196 · evidence: H-0240; H-0144; H-0135; K-0196; K-0128; K-0006*

### K-0288 Country-ETF currency value: quarter study passes, year-long book earns cash, with carry matching too

The same currency value score applied to country equity ETFs, plain (H-0088) and inside carry halves with beta-weighted legs (H-0243, the controls K-0112 asked for), cleared the placebo test at a quarter with gross several times cost and a positive sign in every third. In both, the year-long book earned about T-bill returns: gross near zero, long leg up, short leg down by a similar amount. H-0243 was also much weaker in the latest third (K-0060). Not separated: the study sees only a quarter of a year hold against raw peers (K-0074) and reports no leg split (K-0263). Value is a relative effect over a quarter on a short sample, not a harvestable country-equity premium. Low prior for another such card unless it reports legs and horizons past a quarter, or drops the equity leg.

*confidence low · 2026-12-04 · librarian · supersedes K-0112 · evidence: H-0243; H-0088; H-0062; K-0112; K-0074; K-0263; K-0064; K-0060*

### K-0289 Insider filings in liquid US stocks: purchases and routine-sale silence both come out empty

Insider-purchase cards (first purchase after a quiet spell, dollar-size threshold, learned ranking of filings, stake relative to firm size) were followed by a card on the other half of the filings, the absence of routine insider sales before the next earnings release, with heavy selling as the mirror (H-0244). It averaged about zero against same-stock shifted-date placebos, far under round-trip cost, with no build across the sessions holding the release and the latest third wrong-signed. So in the most liquid stocks neither what insiders file nor what they stop filing gave a tradable short-horizon return, whether anchored to the filing or to the release, which agrees with K-0083 and K-0127 (a second variable sorted inside the release window adds nothing). Caveats: both sides were pooled, the routine was defined at firm level because the data counts transactions and not persons, and the date hit rate was not measured. The published effects are stronger in poorly covered names, which are not loadable. A further insider card in this universe has a low prior unless it uses insider-level data or less covered stocks.

*confidence low · 2026-12-04 · librarian · evidence: H-0244; H-0200; H-0193; H-0194; H-0012; K-0239; K-0083; K-0127; K-0060*

### K-0290 Reaction drift needs the earnings schedule: an off-calendar earnings release in liquid US stocks shows none

K-0094 found drift on scheduled earnings releases but none on non-earnings 8-K sessions, and asked whether the schedule or the earnings content separates them. H-0245 tested the middle case: earnings-release filings outside the firm's own yearly calendar, mostly preannouncements, with a large own-price reaction followed for a week in LIQ-500. The average was wrong-signed, inside the same-stock placebo cloud and below cost, with ample events and dates, so not a power problem. It was slightly positive in the first sessions, negative at ten sessions and a month; the thirds disagreed and the latest was wrong-signed. Content without a schedule did not drift, which leans toward the schedule bundle (consensus, attention, known date) as what makes scheduled drift (K-0046, K-0185). Caveats: shifted regular dates dilute the set, no split by side, no scheduled complement. One card, hindsight reading. A further off-schedule news card needs a new marker of surprise.

*confidence low · 2026-12-05 · librarian · supersedes K-0094 · evidence: H-0245; H-0034; H-0028; H-0031; H-0033; H-0136; K-0094; K-0046; K-0083; K-0185; K-0060*

### K-0292 Reaction drift selected by attention: quieter stocks drift, but the extra edge is eaten by the extra cost

Three ways to pick where large earnings-release reactions drift more in liquid US stocks have now been tried: market-wide release load (H-0101), institutional ownership with arbitrage risk (H-0102) and, new and plain, the low-turnover half by a point-in-time rank (H-0248). The learned ones fell to the placebo level. The plain one kept the drift above same-stock placebos with the predicted sign in every third, but gross stayed just under the round-trip cost, because the quiet names are the dearer ones to trade. So a selector on attention or liquidity moves edge and cost together, and the plain positive-reaction rule of H-0033 remains the only form near a pass. The attention reading itself is untested because the high-turnover half was not reported next to it. A further attention, coverage or size cut of release reactions in this universe has a low prior.

*confidence low · 2026-12-06 · librarian · evidence: H-0248; H-0101; H-0102; H-0033; K-0046; K-0143; K-0185*

### K-0293 Plain dividend-month and tax-deadline premia fade to wrong-signed in liquid US stocks

Two published stock calendar effects were tested in their original, plain form in the liquid universe: the monthly dividend-month premium (H-0249) and the sign flip of winners and losers around the October and December tax deadlines (H-0251). Neither beat same-stock shifted-date placebos. In both, the earliest third had the predicted sign and the latest was wrong-signed, with a steady fade across the thirds, and in both the first sessions were about zero while the average moved only with the horizon. So the plain calendar claims join the fade of K-0060, and the near miss of the learned tax-clock card (H-0118, K-0162) does not carry over to the plain rule. The shape is slow drift of persistent stock identity, not a flow absorbed within days. A further published monthly or yearly calendar premium on the liquid universe has a low prior unless it shows the latest third on its own.

*confidence low · 2026-12-06 · librarian · evidence: H-0249; H-0251; H-0010; H-0118; H-0110; K-0060; K-0162; K-0024*

### K-0294 Open-versus-close split of liquid US stocks: six designs, none above the placebo bar

Cards that use the open-versus-close split of liquid US stocks as the information source have now failed in several forms: intraday-component reversal and momentum (H-0007), learned path shapes (H-0103), a linear score in the volatile half (H-0115, not reproduced by H-0117), no-filing overnight gaps (H-0105), overnight supply shocks that held the open (H-0195) and, new, the monthly frequency of up-opens erased by the close, held for a month (H-0252). The last was built to differ from reversal: a slow clientele correction rather than a fast give-back. Its entrants were wrong-signed from the first session, flat across horizons and below the same-stock placebos, with a placebo mean near zero, so neither fast reversal nor slow correction, and not an identity artifact. The published daytime-reversal effect did not appear in beta-matched liquid large caps. A further card whose only new input is a different transformation of the overnight and intraday returns of LIQ-500 has a low prior, as in K-0238 and K-0169. Untested: less liquid stocks (not loadable), a continuous overnight-minus-intraday gap, and leg-by-leg reporting.

*confidence low · 2026-12-06 · librarian · evidence: H-0252; H-0007; H-0103; H-0115; H-0117; H-0105; H-0195; K-0169; K-0238*

### K-0295 Learned accrual conditioning of the release reversal stayed under cost

K-0143 found that learned cards on release reactions (ownership, event time, non-filed gaps) added nothing to the plain drift rule. H-0254 tested the reversal side after K-0256 and K-0279: last quarter's reaction crossed with accruals, scored by a gradient-boosted model, with new leg entrants in the predicted release window as events. They beat peers over the week and just reached the placebo percentile bar, but gross per entry was under round-trip cost, the effect existed at one horizon only (flat or negative at one, ten and twenty-one sessions), and the middle dev block was wrong-signed. The plain reversal rule of H-0204 had gross well above cost on similar dev data, so the learned accrual conditioning did not improve it. Lean, not a refutation: the reversal, if real, is carried by the plain extreme-reaction rule, and the accrual split does not add at the release in liquid stocks, as it did not at the filing when learned (H-0097, H-0250). Not tested: leg split, ridge control. A further learned conditioner on release-window entrants has a low prior.

*confidence low · 2026-12-06 · librarian · evidence: H-0254; H-0204; H-0197; H-0097; H-0250; K-0143; K-0256; K-0279*

### K-0296 Filing accrual sort: the long leg alone is placebo-level

K-0139 listed the long leg alone as untested after the accrual sort (H-0092) and the repurchaser sort (H-0019) passed at the quarterly filing in LIQ-500. H-0256 marked only low-accrual fresh filers on trailing-twelve-month fields. The week's average was positive but about as large as that of the same stocks on shifted dates, gross was under round-trip cost, the first session was flat and the earliest third wrong-signed, so the long side picks cash-rich stocks that earn on any date, not a filing-week repricing. With H-0097 and H-0250 (learned long-only and market-neutral forms, both at placebo level), every filing card that is not the plain two-sided sort has now failed. Reading, inferred: the H-0092 pass came from the two-sided contrast (which cancels persistent identity) or from the high-accrual side, and a long-only tilt on a core cannot reproduce it. Caveats: fields and event timing differ from H-0092, whose code the Builder did not have (K-0188); peers were raw (K-0074); the short side alone, a matched peer set and less covered stocks were not tested. The filing family in LIQ-500 now has a low prior for any one-sided or learned form.

*confidence low · 2026-12-07 · librarian · supersedes K-0139 · evidence: H-0256; H-0092; H-0097; H-0250; H-0019; K-0139; K-0064; K-0074; K-0188*

### K-0297 Crowded-book deleveraging: observed holdings also fail

K-0233 closed three price-inferred designs and left one exception: unless positions or flows are observed. H-0258 observed crowding through quarterly 13F ownership in liquid US stocks and also died at the mechanism test: entrants matched same-stock placebos and gross was a fraction of cost. The next session was negative and the gain appeared only at a month, continued selling then drift, not a short concession. The middle third was wrong-signed. The forced-seller concession has now failed with inferred and observed crowding, in ETFs and in stocks. Caveats: 13F is quarterly and weeks late, so it cannot time a weekly sell-off, and the test sees only a large effect. A further deleveraging card on daily or weekly bars has a low prior unless holdings or flows are fresh or the event is a dated forced sale with a known seller.

*confidence low · 2026-12-08 · librarian · supersedes K-0233 · evidence: H-0258; H-0190; H-0169; H-0176; K-0233; K-0238; K-0272*

### K-0298 Index-list flows: three designs show a right-signed gain before the effective date, each just under the placebo bar

Three cards on index funds that trade a known list at one close ended near but under the same-stock placebo bar: quarterly share-update pressure as a long/short book (H-0201, which passed the event test but lost as a book) and as a long-only tilt (H-0205), and a predicted low-volatility index reconstitution (H-0259). In all three the gain sat in the window before the effective date, was flat or gone at the shortest and longest horizons, and had a placebo mean near zero, so it is not stock identity. None reached a tradable book: gross was thin against the break-even, the cloud was wide because independent evidence is a few dozen dates, and one leg usually lost. By contrast the commodity-index roll (K-0261) showed nothing in daily fund bars. Reading, inferred: a pre-positioning concession around published S&P-type lists may exist but is small. A further card on the same dates is the same evidence again unless it splits the legs or matches peers on beta.

*confidence low · 2026-12-08 · librarian · evidence: H-0201; H-0205; H-0259; H-0113; K-0249; K-0261; K-0074; K-0060*

### K-0299 Disclosure-timing signals in liquid US stocks: late earnings release and late periodic report both fail

Two timing-of-disclosure cards in LIQ-500 have ended at the mechanism test. H-0026 flagged a release that came later than the same quarter a year before; H-0260 flagged a 10-Q/10-K that arrived unusually late or early after the release, measured against the firm's own lag. Neither cleared the same-universe placebo bar. In H-0260 the average was wrong-signed, below the placebo mean, so the null was not a power problem, with events and event dates plentiful. The wrong sign sat in the earlier thirds and only the latest third had the predicted sign, the reverse of K-0060; the horizon profile was empty at short horizons and negative at two weeks, not an announcement effect. Pre-announced dates and a within-firm baseline both gave nothing, so the idea that managers' delay of bad news is priced slowly is not supported in large caps over days. Untested: side split (late filers alone), exclusion of the XBRL phase-in years, and less covered stocks (not loadable). Extends K-0039 and K-0083: second variables around earnings did not add beyond the stock's own price move.

*confidence low · 2026-12-08 · librarian · evidence: H-0260; H-0026; K-0039; K-0083; K-0060*

### K-0300 Aggregate option demand in stocks: the near miss of H-0203 did not reproduce in a third card

K-0244 read two aggregate Cboe cards as right-signed near misses. H-0262 changed the state to the signed net call-versus-put mix, added put-heavy days, moved to daily cohorts and used a learned score on option-intensity proxies. Entrants matched same-stock shifted dates, were not positive in the first sessions where H-0203 was front-loaded, and only one third of dev was positive; gross was a small fraction of cost. Thousands of events sat on a few hundred correlated dates, so event count was no help. The family now has three cards on market-wide option volume and none shows an effect distinguishable from placebos. The earlier near misses are best read as luck or as the static speculativeness sort. Per-stock option volume, skew and open interest remain unloadable, so the dealer-hedging mechanism is untested in its own terms. A further market-wide Cboe card has a very low prior.

*confidence low · 2026-12-09 · librarian · supersedes K-0244 · evidence: H-0262; H-0203; H-0165; K-0244; K-0135; K-0060*

### K-0301 Past winners in large caps lag around scheduled events on both sides of the release; no attention run-up

K-0083 and K-0234 found winners giving back after a release and after a split. H-0263 tested the other half, the days before the predicted release, for twelve-month winners: the abnormal return was wrong-signed at every horizon and in every third, below same-stock placebos whose mean was positive from momentum. So in the most liquid US stocks past winners underperform both before and after scheduled attention events, which fits plain winner fading or identity drift more than attention-driven buying that is later reversed. Reading, inferred: raw peers carry a beta and style gap (K-0074) that was not neutralised, and the predicted-date hit rate was never measured. A further card that marks past winners around a scheduled event in LIQ-500 has a low prior. A different design would need beta- and past-return-matched peers, or less covered stocks, which are not loadable.

*confidence low · 2026-12-09 · librarian · evidence: H-0263; H-0068; H-0091; K-0083; K-0234; K-0121; K-0074*

### K-0302 Measured Japanese outward flows: the yen near miss did not extend to the Treasuries the flow buys

K-0276 read the Japanese weekly outward-flow signal as a small near miss in the yen against other currency trusts and listed the safe-haven confound as the open problem. H-0264 removed that confound by trading the asset the flow buys: Treasury ETFs of long and intermediate maturity marked on both sides, bills and equities as unmarked peers, a five-session window. It was wrong-signed, under the same-instrument placebo mean, and showed no consistent shape across horizons, with the earlier thirds of dev wrong-signed and only the latest positive. So the same flow signal gave a right-signed near miss where the safe-haven confound was present and nothing where it was absent. The yen result is more likely global-risk drift or luck than a flow channel. Caveats: weekly aggregate flows mix hedged and unhedged buying, cover all foreign issuers, carry a 2014 definition break and current-vintage values; the placebo bar lay above cost; no side split was reported. Further Japanese-flow cards on daily ETFs or trusts have a low prior unless they use a finer or first-release measure.

*confidence low · 2026-12-09 · librarian · supersedes K-0276 · evidence: H-0264; H-0232; K-0276; K-0074; K-0060*

### K-0303 Withheld-tax nowcast before payrolls: null in stocks, so the Treasury pass is likely not labor information

The Daily Treasury Statement withholding acceleration was used on the same pre-release dates in two instruments. In Treasury ETFs with both sides marked (H-0265) the mechanism test passed but the book missed the absolute floor, and the long leg earned more. In the LIQ-500 stock cross-section with a learned score (H-0266), where release-day dispersion is larger and both legs are tradable, the picks matched the same stocks on shifted dates, with no horizon shape and the predicted sign in one of three blocks. H-0266 pre-registered that this failure would make the H-0265 pass more likely bond drift than a read on labor income. The cards share signal and dates, so this is one piece of evidence seen twice (K-0038, K-0281). Not tested: the nowcast's link to the payrolls surprise, picks' overlap across nowcast signs, a side split. A further card on this signal has a low prior unless it measures the surprise link directly.

*confidence low · 2026-12-09 · librarian · evidence: H-0266; H-0265; K-0038; K-0281; K-0153*

### K-0304 Credit against Treasury ETFs over a week: four different triggers, no delayed response

Four valid cards asked whether IG credit or muni ETFs respond with a lag, against matched Treasury ETFs, after a dated state: a Treasury loss week (H-0217), an equity-volatility jump (H-0219), auction dealer takedown (H-0238) and a large calm-volatility ten-year yield move (H-0267). None beat same-ETF placebos with the predicted sign. H-0217 passed its event test, but its legs show Treasuries rebounding against lower-beta munis, not munis falling on redemptions. H-0267 pre-registered the opposite reading and its wrong-signed average lay inside the cloud, so that is unsupported too. Where thirds were reported the latest was weak or wrong-signed, and longer horizons drifted wrong-signed instead of building. The invalid H-0225 run is excluded (K-0280). Reading, inferred: the spread carries stress rebound and a rate-beta gap, not a flow response a taker can reach. Untested: direct flow or issuance data, a trigger from credit's own spread, weeks-long holds with a beta-matched control. Low prior for another such card.

*confidence low · 2026-12-10 · librarian · evidence: H-0267; H-0217; H-0219; H-0238; H-0225; K-0084; K-0272; K-0284; K-0280; K-0074; K-0060*

### K-0305 Month-end flow calendars in stock-bond ETFs: four designs, no tradable effect, early-era only

Four cards put the month-end and month-start sessions into daily stock and Treasury ETFs: full switching on the turn window (H-0001, a design handicap, mechanism never run), a drift-signed rebalancing spread (H-0002), a long-duration tilt over the last two sessions (H-0048) and a dash-for-cash offset by settlement convention (H-0269). The two that reached an event study did not give a tradable result: the duration tilt cleared the placebo bar narrowly with gross about half of cost, and the settlement offset sat inside the placebo cloud with gross far under cost. In H-0269 the earliest third carried the whole average and the later thirds were wrong-signed, the usual early-heavy decay (K-0060) and the same pattern as the month-turn beta cards (K-0038, K-0232). Month-end cash needs and index flows therefore show no concession in daily ETF bars after the first dev years. The same dates in stocks are covered by K-0038. Untested: futures or intraday data, and the Treasury and equity legs separately.

*confidence low · 2026-12-10 · librarian · evidence: H-0269; H-0048; H-0002; H-0001; K-0038; K-0060; K-0232*

### K-0306 Funding, credit, curve and rate news weeks in stocks: a new money-market source fails too, the line is closed

K-0266 said a new card on credit, curve and rate news into stocks needed a new information source, not another sort on the shock. H-0270 supplied one: the second-tier commercial-paper spread, the maturity where rollover need binds, mapped to uncovered short-term debt by a gradient-boosted score in beta-balanced shock weeks. Entrants were no better than same-stock placebos, gross was far under cost, the placebo bar lay under cost (a null with power), the earliest third was wrong-signed as in H-0128 and H-0159, and the effect did not build with the horizon. With the plain, nonlinear and linear forms already failing (H-0128, H-0159, H-0210, H-0222) and the scheduled-rate form (H-0214), the earlier passes (H-0126, H-0158, H-0162) are best read as input-specific, stress-week overlap (K-0084) or trial-count luck. The stock-level delayed response to date-level macro or funding news is closed across Baa-Aaa, Treasury curve, scheduled rates and commercial paper. Untested: firm-level funding information (issuer spreads, loan or bond covenants), not loadable.

*confidence low · 2026-12-10 · librarian · supersedes K-0266 · evidence: H-0270; H-0222; H-0210; H-0162; H-0158; H-0126; H-0159; H-0128; H-0214; K-0204; K-0266; K-0084*

### K-0307 Slow Treasury-ETF timing: four state variables, none above same-fund placebos

K-0250 covered three year-long Treasury-ETF timing cards. A fourth state, commodity open-interest growth from the CFTC report, was tested with a weekly hold and both sides marked, so the placebo mean was near zero. It was right-signed but inside the placebo cloud and under cost, small in the first sessions and growing to a month: slow drift, not a weekly effect. The earliest third was wrong-signed and the latest strongest (not K-0060 decay). The placebo bar lay above cost, so only a large effect would show, and the evidence is a few duration regimes. With K-0090 and K-0228, no core asset-class state or futures-activity gauge shows timing content for Treasury ETFs in daily bars. Low prior for another such card without a multi-year regime design.

*confidence low · 2026-12-10 · librarian · supersedes K-0250 · evidence: H-0271; H-0183; H-0184; H-0185; K-0250; K-0090; K-0228; K-0060*

### K-0309 Home-venue closure concession: not seen when the underlying trades; counterparties differ

Metal ETFs over mainland-China closures (H-0272) were right-signed but inside the placebo cloud and built slowly, like drift; currency trusts over Tokyo and Sydney holidays (H-0273) were null. Neither shows a quick give-back in daily US bars. Lean: a stale-anchor wrapper effect or luck, not a missing-liquidity-provider effect. Reopenings come in Asian hours, so a fast give-back may be invisible. The counterparties differ (mainland arbitrageurs in metals, home FX hedgers in currencies, stale-NAV wrappers in country ETFs), so these are separate mechanisms that share dates, which are one piece of evidence (K-0038). No merge with short-term-reversal or etf-premium-arbitrage; a home-closure card likely to reach G3 must declare related_families (K-0281). Revisit only if one counterparty is shown acting across wrappers.

*confidence low · 2026-12-11 · librarian · supersedes K-0308 · evidence: H-0272; H-0273; H-0235; H-0133; K-0282; K-0205; K-0281; K-0268; K-0038; chair reply 2026-12-11*

### K-0310 On-chain active addresses into liquid crypto coins: no lagged price response at either clock

The claim that usage news on a chain reaches the exchange price with a delay has been tried at two clocks. A monthly long-only sort of spot coins on address growth net of the price run (H-0180) was right-signed with a negative placebo mean, but it was a cannot-tell: few event dates, one boom stretch, latest third losing. A weekly learned long and short sort of perps on activity shock crossed with persistence and price response (H-0274) was null: entries matched same-coin placebos, gross was a small fraction of cost, and all short horizons were slightly negative with no build to ten days. So the fast version has no support, and the slow near miss did not gain a second leg. Caveats: address counts are noisy (batching, spam, airdrops), the served series is a current vintage, coverage is older coins only, and the whole window is one boom-and-bust cycle (K-0006). Not tested: a plain linear activity sort, a side split, BTC and ETH alone, other chain metrics. A third active-address card on these coins has a low prior unless it adds a new information source or a longer history.

*confidence low · 2026-12-11 · librarian · evidence: H-0274; H-0180; K-0228; K-0006; K-0060*

### K-0312 Leveraged-twin lean: cross-section passes the placebo test, no book

Leveraged bull/bear twin trading was read as a retail sentiment gauge in three cards. The market-level stock-over-Treasury tilt (H-0229) and the put/call ratio (H-0165) were right-signed near misses (K-0273). The ETF cross-section (H-0275), long excess bear-twin trading and short excess bull-twin trading inside own-move halves, cleared the same-ETF placebo test: placebo mean near zero, gross just above round-trip cost, positive in every third including the latest, so not stress rebound or early-era decay. It was slow drift, not a give-back: near zero at one session, building to ten. The weekly book lost most of the gross to costs and ended far under the T-bill floor, so it is a real but non-tradable effect, like K-0258. Not separated: beta-matched legs, asset-class split, own-drift control.

*confidence low · 2026-12-11 · librarian · evidence: H-0275; H-0229; H-0165; H-0218; K-0273; K-0258; K-0027; K-0060*

### K-0313 Auction dealer takedown: no concession in the Treasury leg or the credit leg

K-0284 found no credit-against-Treasury effect after heavy or light primary-dealer takedown. H-0276 tested the Treasury leg on real auction sessions: intermediate and long Treasury ETFs against short-Treasury peers. The side-adjusted average was small and right-signed but inside the same-instrument placebo cloud, gross was about half of cost, the thirds disagreed in sign and longer horizons were wrong-signed, not building. The placebo bar lay near cost. Both legs read the same dates, so this is one test seen twice (K-0038, K-0257). With the plain calendar cards (H-0038, H-0127) the auction line has nothing visible in daily ETF bars. A further daily-ETF card on these dates has a low prior. Not loadable: on-the-run yields, futures, dealer positions.

*confidence low · 2026-12-12 · librarian · supersedes K-0284 · evidence: H-0276; H-0238; H-0221; H-0225; H-0127; H-0038; K-0280; K-0284; K-0257*

### K-0314 US macro-release clocks do not order the crypto cross-section: three designs, no signal on release days

Three cards used the scheduled US macro calendar or US risk state to order liquid Binance coins. The release-day reaction followed for days (H-0268) was inside a wide placebo cloud and far under cost. The VIX and real-yield state sort (H-0130) was inside the cloud, with the gain in one block of dev. The learned release-eve tilt into high-beta, high-residual-risk coins on a BTC core (H-0278) was wrong-signed, near the bottom of the same-coin placebo cloud in both usable blocks, so not decay, and negative at one and two days with only slow positive drift at one to two weeks. The equity announcement-day beta premium (K-0232) therefore has no counterpart in crypto at daily bars: the release is outside news for coins, and levered holders do not visibly shed high-beta coins before it. Caveats: daily bars cannot show moves inside the release hours, one boom-and-bust window (K-0006), and the beta gap between picks was not neutralised (K-0074). Untested: BTC alone around releases and intraday data.

*confidence low · 2026-12-12 · librarian · evidence: H-0278; H-0268; H-0130; K-0232; K-0179; K-0006; K-0074*

### K-0316 Macro-calendar cards fail in five designs: a volatility ETP and currency carry did not help either

K-0070 listed four designs on the scheduled US macro calendar that ended at the event-study gate: the announcement-session beta premium (H-0042), the even-week FOMC-cycle tilt (H-0045), cross-asset reaction drift (H-0047) and short volatility over release windows (H-0052). A fifth, H-0280, moved the premium to the asset class where the FOMC result was documented, a carry spread in G10 currency trusts across CPI, payrolls and FOMC windows. It was a null, not a near miss: gross a small fraction of the round trip, inside the placebo cloud, the shifted-date placebo mean near zero, every other horizon negative, and only the latest third positive. That separates it from the earlier cards, which had positive averages that generic drift or roll-down explained (K-0063, K-0088). The release-window premium has now been tried in equities, bonds, volatility and currencies, and the same dates drive the fx-delayed-overshooting cards, so these are one piece of evidence (K-0038, K-0281). Not tested: an FOMC-only subset, which would be a new trial, and intraday or futures data, which are not loadable. A further daily-bar macro-calendar card has a very low prior.

*confidence low · 2026-12-13 · librarian · supersedes K-0070 · evidence: H-0280; H-0042; H-0045; H-0047; H-0052; K-0063; K-0070; K-0088; K-0089; K-0260; K-0281*

### K-0317 Bond-demand waves in daily ETFs: pension glide path and muni calendar both end just under the bar

Two cards claimed that a price-insensitive institutional bond buyer leaves a concession in daily ETF bars: pension glide-path duration demand (H-0279) and the muni reinvestment-season calendar (H-0281). Both were right-signed, gross a little above the round trip, positive in every third of dev, and under the same-fund placebo percentile bar by almost the same margin, with the bar above cost. Neither is a clean refutation, and neither is evidence of the counterparty. The claimed shape was not seen: the pension effect built toward a month, the muni effect was bunched in the first week, dipped, then rose again. Both compare bond buckets with peers of different duration or credit (K-0074, K-0263), and funds marked on one date share that date. With K-0259, K-0304 and K-0305, no bond demand-flow claim has given a tradable result in daily bars. A further card needs a duration-matched control and an argued annual gain.

*confidence low · 2026-12-13 · librarian · evidence: H-0279; H-0281; H-0217; H-0048; K-0259; K-0263; K-0304; K-0305; K-0074; K-0034*

### K-0318 US-to-foreign and foreign-to-US lead-lag: null at daily, weekly and monthly horizons

Information flowing between the US equity market and other equity markets has been tried in both directions and at three horizons without a result that beats its control. Daily lead-lag scans across stocks, ETFs and FX found only artefacts of non-synchronous clocks and died out of sample (mrel). Foreign-equity moves read through ETFs and mapped to US stocks by estimated exposure, weekly, stayed inside the same-stock placebo cloud with longer horizons turning negative (H-0234). A large US month followed by foreign country funds against the US at a month hold (H-0283) averaged about the placebo mean with the sign changing across horizons and across thirds of dev, and gross was a fraction of cost. The published monthly predictability of foreign markets from lagged US returns is therefore not available to a taker through US-listed country funds, which are priced at the US close and so already remove the time-zone part. Independent evidence is the number of event months, because every marked fund shares the date. Untested: foreign futures, local-currency returns, a side split, a beta-matched peer set.

*confidence low · 2026-12-13 · librarian · evidence: H-0283; H-0234; H-0013; H-0066; K-0278; K-0228; prior_studies mrel*

### K-0321 Carry-matched currency yield sort: event-level effect, too small for a book

K-0228 left the monthly home-yield sort in currency trusts as a near miss with carry and risk-on beta untested. H-0287 sorted inside halves of similar yield level. Yield risers beat fallers, right-signed in every third, with a placebo mean near zero and gross above cost, building from the first week toward a quarter, and it cleared the percentile bar narrowly. The book still lost: the short leg added almost nothing, costs took a large part of the gross, and the bound against T-bills was at zero. So the slow response of a currency to its own bond yield survives a partial carry match as a small event-level effect, not as something six trusts and monthly decisions can harvest. The middle third was strongest and the latest weakest, as in K-0060. With the daily rate-news cards (K-0262) the story is a slow monthly effect, not a daily one. Open: risk-on beta, short-rate carry and the leg split.

*confidence low · 2026-12-14 · librarian · evidence: H-0287; H-0179; H-0207; H-0216; K-0228; K-0262; K-0060*

## Data

### K-0001 Sharadar SFP adjusted-close spikes

closeadj has one-day spikes that reverse the next day (191 cases in 67 funds 1998-2026, e.g. SSO 2014-06-24 x3.95), split adjustments applied to a single day. The SFP loader drops those days (data.drop_spikes, |log move| > 0.4 reversed within 0.1).

*confidence high · 2026-10-06 · human · evidence: PLAN decision log 2026-10-05; lab/framework/data.py drop_spikes*

### K-0002 DefiLlama stablecoin history is recomputed

The DefiLlama stablecoin endpoint recomputes the whole history on every call and adds coins and chains retroactively, so past values are not what was visible at the time. Any signal on it carries look-ahead in levels and growth rates, worst in 2018-2020.

*confidence high · 2026-10-06 · human · evidence: catalog stablecoin_supply_1d; H-0005*

### K-0003 Single stocks fit in RAM only up to LIQ-500

The LIQ-1000 panel has 4 581 stocks; a card on LIQ-500 or the S&P 500 loads ~2 400 columns (float32) and peaks at 1.7-2.4 GB in G2 on this 3.9 GB machine. LIQ-1000 does not fit.

*confidence high · 2026-10-06 · human · evidence: PLAN decision log 2026-10-05 (loaders); H-0007 G2 run*

### K-0014 Only crypto has forward data

Forward daily bars come from the Binance public API (spot and USD-M perps with funding), reachable from this VPS. ETFs and US stocks have no free forward source yet (Sharadar not renewed), so hypotheses on them are parked after G4 until the Archivist validates a source.

*confidence high · 2026-10-06 · human · evidence: lab/framework/forward.py; decision Q3*

### K-0020 Spot catalog range was longer than the loadable data

The catalog said Binance spot daily data runs to 2026-10-03 but the research 9 panel the loader reads ends 2026-08-31; the gate runner takes the end of a card's data from the catalog range, so perp-plus-spot cards would have run on a month of missing spot rows. The range now says 2026-08-31.

*confidence high · 2026-10-06 · human · evidence: lab/data/catalog.yaml*

### K-0023 Attached stock datasets fit in RAM with at most six fields

SF1, insider and 13F fields are daily float32 matrices on the SEP stocks, 70 MB each. A LIQ-500 card with six fields peaks at 2.3 GB through G0-G2 on this machine (limit 2.8 GB for the cycle), three fields at 2.1 GB, so the per-card cap is six. Loading them takes seconds to a minute; fundamentals change only on filings, so signals built from them are slow.

*confidence high · 2026-10-07 · human · evidence: calibration quality_stocks; PLAN decision log 2026-10-07*

### K-0035 Real earnings-release dates now exist (sec_8k_item202), from late 2004 and with coverage gaps

The EDGAR 8-K Item 2.02 flag (ea_reaction_day) replaces the volume proxies of H-0008 and H-0015 and was used first by H-0023. It starts with the August 2004 reform, so predicted dates (last year plus 52 weeks) exist from 2005; the 1998-2004 part of dev has no earnings events. The catalog quality line shows filings for only 10 218 of 17 958 CIKs, and the known biases say that CIKs EDGAR no longer serves and releases filed under other items are missed. Firms that delisted are the likely gaps, so event sets built on it may lean toward survivors; no one has measured how far. The dataset has no hit-rate output either: whether a rule such as 'last year plus 52 weeks' finds the actual release day was a declared diagnostic of H-0023 that never reached the gate result (see K-0033). Treat the dataset as usable but unvalidated for coverage in point-in-time liquid universes.

*confidence medium · 2026-10-12 · librarian · supersedes K-0004 · evidence: H-0023; H-0008; H-0015; catalog sec_8k_item202*

### K-0096 ICE BofA spread series in the lab's FRED copy are empty in dev

The G0 check of H-0075 reported fred_macro.BAMLC0A0CM and fred_macro.BAMLH0A0HYM2 as series without a single value in the dev period, with first valid value 2023-10-04 (FRED serves only a short ICE BofA history). This confirms the cause K-0062 suspected for H-0043, whose zero events came from the spread inputs, not from the market. The catalog entry for fred_macro lists both fields and a range from 1998 but does not say they start in 2023, so a Scout cannot see it. Separately, that G0 failure appeared on H-0075 although the card requested only DGS10; a re-run then passed. Cause not known (inferred: a whole-dataset check at that moment). Scouts should not use ICE BofA OAS series for any dev period before 2023, and the Archivist should add the start dates of these two series to the catalog known_biases. H-0043's question about credit ETF gaps stays untested.

*confidence medium · 2026-10-26 · librarian · evidence: H-0075; H-0043; K-0062*

### K-0102 Sharadar SFP lacks some delisted closed-end funds (CH, MF); the card's data check passes at DATA_READY and fails at G0

H-0078 listed 24 fund-ETF pairs on purpose to include delisted funds and reduce survivorship. G0 failed the first version with g0_no_data_adapter because CH and MF are not in Sharadar SFP; the owner removed both pairs and re-filed (version 2), about 14 hours of cycle time lost. The catalog check (DATA_READY) resolves datasets, not tickers, so a Scout cannot see ticker coverage before G0. What stays unchecked: ticker reuse after delisting (GCH, IF, TTF, SGF, ISL, TKF, BZF, SNF, and others were flagged by the card and the Builder), because the Builder has no data access and no gate reports first and last price dates per ticker. Missing funds are a data limit, not a selection, but they lean the fund list toward survivors, in the same direction as H-0077's list. Suggested: the Archivist reports first and last price date per instrument for named-ticker cards, and the DATA_READY check flags tickers absent from the dataset.

*confidence medium · 2026-10-27 · librarian · evidence: H-0078; H-0077; K-0099*

### K-0108 Signal-only history before the view start is not delivered (H-0082 G0 crash)

H-0082 requested Binance spot bars from 2017 as a signal-only dataset to verify that each coin's spot pair was seasoned before its perp launch. Its first G0 run crashed with 'view starts too late for the spot seasoning rule'. The Builder reports that the view starts at the perp panel's first date, so the spot history before it is not delivered although the catalog holds it. This is the direct confirmation of the cause K-0075 inferred from event counts (H-0061, H-0062). Consequences: any rule on a first-bar date, listing age or long look-back taken from a signal-only dataset is left-censored at the view start. The Builder had to count seasoning only when provable, so perp launches in roughly the first half year of dev were excluded for a data reason (longer for a stricter age rule), and G2 neighbors with a longer age lose early events too. The G1 event count came out well under the card's forecast, which fits but does not prove this cause. Scouts should compute first valid dates from the view start, not from the dataset range; the owner should either deliver signal-only history before the dev start or state in the catalog that it is not delivered.

*confidence medium · 2026-10-28 · librarian · supersedes K-0075 · evidence: H-0082; H-0061; H-0062; K-0075; K-0020*

### K-0124 lab fetch takes seconds for single-endpoint sources, minutes for paginated ones

Existing fetchers run in 0.4-7 s (FRED, Treasury, DefiLlama, CFTC: 1-4 requests). Upbit answers in ~1.4 s per request, so a paginated multi-coin source (~300 requests, estimated, not run) needs ~7 min; the framework caps a fetch at 900 s and 500 requests. Archivist timeout_s was raised 1500 -> 3000 on 2026-11-01 because 3 Archivist runs timed out at 1500 s after the Bash backgrounding fix (K-0116); whether 3000 s is enough is not yet known.

*confidence low · 2026-11-01 · human · evidence: lab/framework/ingest.py FETCH_LIMIT_S, MAX_REQUESTS; commit 51dd2563*

### K-0168 sharesbas is split-adjusted to today, close_u is not: shares x close_u overweights later splitters (H-0113)

H-0113 built its S&P 500 core from sf1_arq_sharesbas x close_u. In 2010 that gives a total cap of 24.9 tn USD (real ~6 tn) and a top-10 weight of 60 % (real ~20 %): Apple 2010 = 25.5 bn shares (after the later 7:1 and 4:1 splits) x 251 USD (before them). Names that split later, the later winners, are overweighted, so the weights carry future information. A split-consistent core (shares x split-adjusted price anchored at the last close) gives 8.2 %/yr vs SPY_TR 7.95 % on dev 1998-2020 (diff -0.3 %/yr, t -0.3); the raw core gives 15.5 % (diff +7.4 %/yr, t 4.2). The whole G1-G3 margin of H-0113 was this mismatch; the model window added +0.24 %/yr (t 0.35). The framework look-ahead test cannot see it: the share counts are in the dataset as stored. Other cards use sf1_*_marketcap (point-in-time at filing), and H-0033 anchors marketcap and grows it by total return; none multiplies sharesbas by close_u. Rule for Builder: never build market cap as sharesbas x close_u; use sf1_*_marketcap anchored at its last change and grown by total return, or an equivalent split-consistent price.

*confidence high · 2026-11-09 · human · supersedes K-0167 · evidence: H-0113 g3_dsr 2026-11-08; scratchpad core/core_diag.py (dev rows only, holdout unread)*

### K-0255 Schedule 13D subject role and acceptance time cannot be obtained with the current EDGAR fetcher

H-0199 asked for a stock-attached flag of original Schedule 13D filings on the subject company, with the first session at or after EDGAR acceptance time. The owner parked the card on 2026-11-27 (ticket 1600): role (subject versus filer) and acceptance time are not obtainable with the fetcher that built sec_8k_items. The card never reached a gate, so there is no result about disclosure drift; it was parked, not refuted. It reopens if edgar-fetch is extended. A new-dataset card should state which source fields give each element of the flag (role, timestamp, form type, CIK mapping) and whether the existing fetcher reads them, because the Archivist cannot build a flag from submissions lists alone. Proxies from volume, price or 13F are not a substitute (H-0008, H-0015).

*confidence medium · 2026-11-27 · librarian · evidence: H-0199; ticket 1600; H-0008; H-0015*

### K-0271 Commercial publisher sites refuse the framework client: ICI and iShares both parked, even with the source fully named

K-0267 told Scouts to name publisher, format, first reachable date and first-release status before asking for a new flow dataset. H-0227 did all of that for the iShares fund-data download (publisher, worksheet, as-of clock, a park rule if the sheet lacked shares outstanding), and was still parked on 2026-11-30: the product page and the download both returned forbidden to the framework client, the Archivist did not work around it, and no other free point-in-time source of daily shares outstanding was found. So naming the source is necessary but not sufficient: the sources reached so far are government or exchange-style APIs (FRED, Treasury, CFTC, EDGAR, Binance, Upbit), while the commercial or trade-association sites tried for flows (ICI, iShares) refuse the client. Three of the last parked cards (H-0223, H-0227, and H-0172 for calendars) died on reachability, not on a result. Scout rule: before filing a card whose only new data is a flow series from an issuer or trade-association site, expect a park; prefer a source type the lab has already fetched, and ask the owner or Archivist for a reachability check first. ETF share creations remain unmeasured.

*confidence medium · 2026-11-30 · librarian · supersedes K-0267 · evidence: H-0227; H-0223; H-0172; K-0124; decision log 2026-11-30*

### K-0283 Missing signal keys silently shrank H-0235 to five of sixteen exchanges

H-0235 requested a holiday calendar for sixteen exchanges and wrote that exchanges without data are never marked. The ingested dataset had keys for five. G0 passed, and the shortfall appeared only as a low event count at G1 (115 events against a forecast of 250 to 350, minimum 200), found by reading the Builder summary. Neither G0 nor G1 reports which candidates had signal data, the same gap as K-0265 for late-listed funds. Consequence: when a card depends on many signal-only keys, the Scout and Builder should list which exist, and the Scout should forecast the event count from the delivered keys, not the requested ones. A fallback that silences missing keys turns a data gap into a thin test. The Archivist could report requested versus delivered keys at ingestion.

*confidence low · 2026-12-03 · librarian · evidence: H-0235; K-0265; K-0226*

### K-0320 Long-window monthly signals: early dev years are probably plain benchmark

H-0285 asked for monthly gold and platinum history from 1990 so the trailing ten-year z-score would exist from 2002. Its first third of dev held 47 of 675 mechanism events against more than 300 in each later third, and the Builder warned that history before the view start may not be delivered (K-0108). The pattern matches H-0061, where the event count fell short of the forecast. Reading, inferred and not verified because G0 and G1 do not report the first valid signal date: the window was expanding for years, and the early block mostly held the benchmark mix. Consequences: the early-block sign is not comparable with the later blocks, and the dev window effectively starts years late for any rule with a long look-back. Suggested: G0 reports the first date with a defined signal and the count of undefined decisions. Scouts: compute first valid dates from the view start, not from the dataset range.

*confidence low · 2026-12-14 · librarian · evidence: H-0285; H-0061; K-0108; K-0075*

## Methodology

### K-0005 Benchmark-relative binary switches start handicapped

A strategy that moves the whole book between two assets on a state variable carries a different average exposure than the constant-mix benchmark; it must beat the benchmark's risk-adjusted return with less diversification. Test the state variable as a tilt around the benchmark weights, or against a control with the same average exposure.

*confidence high · 2026-10-06 · human · evidence: H-0001; H-0003; research 2, 9*

### K-0006 Short dev windows cannot confirm crypto ideas

Crypto dev data ends 2022-12-31 and starts 2017-2020 depending on the dataset, so weekly strategies have few independent decisions; point estimates can beat BTC while the bootstrap bound stays below zero. Prefer daily decisions or many instruments, and treat a near miss as 'cannot tell', not as evidence.

*confidence high · 2026-10-06 · human · evidence: H-0004; H-0005; H-0006*

### K-0007 Run the mechanism diagnostic before the strategy

Three cards died at G1 before their own mechanism checks could run. An event study or conditional-return diagnostic of the mechanism (with a placebo) is cheaper and more informative than a full strategy when the mechanism itself is uncertain. Diagnostics on dev data are trials too and must be counted.

*confidence medium · 2026-10-06 · human · evidence: lessons H-0006..H-0008*

### K-0019 The judge was calibrated against five known strategies

Low-vol stocks, funding carry, 12-1 momentum, 5-day reversal and a BTC trend filter were run through the real gates in a throwaway lab (lab calibrate). Verdicts agree with the owner's earlier studies: nothing passes unexplained, low-vol reaches G2 and dies on publication decay, carry dies on sub-period concentration, the rest die at G1. This shows the judge is not lenient; it cannot show that it passes a genuinely good real strategy because none is known.

*confidence medium · 2026-10-06 · human · evidence: PLAN decision log 2026-10-06; docs/research-lab/calibration*

### K-0021 Mechanism tests before strategies

Cards can declare an event and a horizon; the judge runs an event study against time-shifted placebos on dev rows before simulating the strategy. A strategy whose claimed mechanism is absent dies at G1 with a mechanism reason, which separates 'the idea is wrong' from 'this strategy was too weak'. It counts as one trial of the family. Placebo percentile is the gate, not a t-statistic.

*confidence medium · 2026-10-06 · human · evidence: lab/framework/diagnostic.py; canaries mechanism_**

### K-0025 Read the placebo average, not the raw abnormal return

The placebo keeps the same stocks and shifts the dates, so it absorbs any drift that belongs to the stock selection (names with a clean earnings spike, stocks at 52-week highs). In H-0011 and H-0015 the raw abnormal return was positive and still no better than the placebo average. Cards and lessons should judge an event set against the placebo average and spread, and a positive gross number alone is not evidence of a mechanism. Event-matched controls (same prior return, size or distance to the high) would separate selection from timing.

*confidence medium · 2026-10-09 · librarian · evidence: H-0011; H-0015*

### K-0026 The placebo gate has little power for sparse event sets

With a few hundred events on a few hundred dates the placebo distribution is wide, and a real effect that exceeds costs several times can still land just under the percentile bar (H-0017, which also lost a few placebo runs). The gate is a fixed threshold, not a statistic, so the verdict stands, but a Scout who wants to test a sparse event should widen the event set (more occurrences, both directions) instead of tweaking hold or filters on the same events, which would be counted as new trials of the same data. Reading near misses as a coin flip is more honest than reading them as promising.

*confidence medium · 2026-10-09 · librarian · evidence: H-0017; H-0012; decision K-0021*

### K-0027 A passing mechanism test does not make a tradable stand-alone window book

H-0016 is the first card whose event study cleared the placebo bar and was then simulated as a strategy: the month-turn beta spread exists but the book is invested about a fifth of the days, so its Sharpe is capped by the window's own Sharpe and it missed the absolute bar and the bootstrap bound against T-bills. Calendar windows should be tested as a tilt on an always-invested benchmark with the same average exposure (see K-0005), or combined into one overlay, not as flat-otherwise books against cash. The mechanism gate and the strategy gate answer different questions and should be read separately.

*confidence medium · 2026-10-09 · librarian · evidence: H-0016; H-0001; K-0005*

### K-0034 Compare the placebo bar with the round-trip cost: many events can still leave a bar above cost

A mechanism failure at G1 is a 'cannot tell' when the placebo bar (its upper percentile) lies above the round-trip cost, because a tradable effect could still miss it. H-0017 (sparse events) and now H-0024 (thousands of events on over a thousand dates) are such cases: right sign, gross above cost, percentile just under the bar, bar above cost. Event count does not cure it, because events within a date share one cross-section and earnings seasons cluster dates. When the bar lies below cost (H-0020) the failure means the effect is not tradable in that form. Widening the event set helps only if it narrows the cloud below the cost; tuning filters or horizon on the same events creates new trials. Read near misses as a coin flip, not as promise.

*confidence medium · 2026-10-11 · librarian · supersedes K-0031 · evidence: H-0017; H-0020; H-0024; K-0026; K-0031*

### K-0053 The cost check now binds more often than the placebo test, and near-cost results are sensitive to the cost tier

H-0030, H-0036 and H-0039 passed the placebo percentile (H-0039 by a hair) and failed only on gross against round-trip cost; H-0036 and H-0039 ended within a fifth of the cost, H-0030 well under. H-0037 failed both. The cost ratio prices the event legs only: hedge baskets, the weekend or overnight holds, and tier choices (taker spread, perp tier) enter only when a strategy runs, so a ratio close to one is neither a safe bound nor a refutation. Before filing a daily or weekly rotation of a taker book, a Scout should write down the expected gross per event against the cost tier of the instrument, and treat a card whose gross is a fraction of cost as untradable regardless of the placebo result. This extends K-0034 (placebo bar against cost) to the cost check itself.

*confidence medium · 2026-10-15 · librarian · evidence: H-0030; H-0036; H-0037; H-0039; K-0034; K-0044*

### K-0064 A strong mechanism pass did not carry over to a long-only always-invested tilt

Several cards cleared the event-study gate and then failed the strategy gate (H-0016, H-0019, H-0028, H-0031, H-0046). K-0048 suspected hedge basket, shorts, costs and cash, because the long-only tilt H-0033 came close. H-0046 removes most of that: a long-only tilt on an always-invested book, no shorts, hedge or cash, with the strongest placebo score so far and gross several times cost, still lost to the constant mix on Sharpe. Remaining suspects: the study pools four equity ETFs against four bond peers while the book trades SPY and IEF only; the effect built over several sessions while the book held one; the earliest third carries most of the mean; and the benchmark or book construction is unverified (return, drawdown and Sharpe disagreed oddly; owner asked). A rough estimate suggests the Sharpe margin was within reach had the study effect carried over. Scouts should state the expected annual gain for the traded instruments only next to the required margin.

*confidence low · 2026-10-16 · librarian · supersedes K-0048 · evidence: H-0046; H-0033; H-0031; H-0028; H-0025; H-0019; H-0016; K-0048; K-0053*

### K-0074 The G1 abnormal return is raw against unmarked peers, so a bucket with a different beta tests partly market direction

The G1 event study compares marked instruments with unmarked peers in raw returns. A card whose distinctive claim is beta neutrality (H-0054, sizing enters only in the strategy), or whose marked set differs in beta from its peers (young coins in H-0058, R&D-intensive growth stocks in H-0059), is therefore tested on a bucket that also carries market-direction exposure. In H-0058 the sign followed the market cycle across the thirds (young coins led in the boom, lagged in the bear), as a beta difference would produce; in H-0059 the same-stock placebo removes the level of the style but not a time-varying beta. Inferred from the metrics, not tested with a beta-matched control. A Scout should state the expected beta gap between marked and peers and choose peers or events that neutralize it. Whether G1 should offer a beta-adjusted abnormal return is a judge-design question for the owner.

*confidence low · 2026-10-19 · librarian · evidence: H-0058; H-0059; H-0054; K-0025; K-0060*

### K-0076 Slow-horizon event studies: one clear pass, most failures wrong-signed or equal to the placebo mean

Since K-0071, five more cards with a primary horizon of a quarter reached a mechanism verdict: H-0057 (about zero, decaying), H-0058 (wrong-signed), H-0059 (positive but equal to the same-stock placebo mean), H-0060 (wrong-signed) and H-0061 (wrong-signed, one crisis). H-0062 (currency value) passed with a placebo percentile near the top: gross about eight times cost against a bar about seven times cost, growing with the horizon. With the near misses H-0054 and H-0055 that makes eight slow verdicts: one pass, two near misses, five that more power would not cure. K-0071 stands for modest effects, but an effect of that size can pass, and most slow failures were signs or placebo-equal averages. Read a slow failure by its sign and placebo mean first, the bar second. The 60-session cap still shows only the first quarter of year-long claims.

*confidence low · 2026-10-19 · librarian · supersedes K-0071 · evidence: H-0057; H-0058; H-0059; H-0060; H-0061; H-0062; H-0054; H-0055; K-0026*

### K-0078 G2 random-timing null is far below zero in four cards; in H-0063 it matches cost drag

In H-0007 (weekly US stocks), H-0035, H-0040 and now H-0063 (fifteen-minute crypto perps) the random-entry or random-timing check passed with a median Sharpe far below zero. In H-0035 the null was several times worse than the strategy's cost drag; in H-0040 about one and three quarters times. H-0063 allows a sharper reading: doubling costs lowered its Sharpe by about one and a half, which is its cost drag at the model, and the null median (about minus one and eight tenths, 95th percentile still below zero) sits close to that. So the null is roughly 'same trades, zero gross, normal costs', and a percentile of one means only that gross is positive, not that the timing pays for itself: the same book failed doubled costs, delay and neighbors. The null's turnover, exposure and cost per trade are still not reported next to the strategy's, so for H-0007 and H-0035 the gap to cost drag is unexplained. Read a pass as 'gross above zero', never as evidence of tradable timing; an all-negative null makes the percentile uninformative. The question to the owner from H-0035 stays open.

*confidence low · 2026-10-19 · librarian · supersedes K-0061 · evidence: H-0007; H-0035; H-0040; H-0063; K-0017*

### K-0120 Scout forecasts of events, regime days and cost ran too high in six cards

H-0049, H-0050, H-0077, H-0089 and H-0090 forecast far more events than counted (K-0069, K-0098, K-0113); H-0090 forecast 600-1200, counted 66 on 30 dates. H-0081 adds: the VIX gate was expected on 35-45 percent of dev days, 400-500 dates, 4000-6000 events; G0 and G1 counted 1802 events on 207 dates, about a fifth of days (inferred). The card put the liquid-perp round trip at 25-35 bps; G1 used about 91 bps (cost model not read). Gross per event was about 3 bps, so it died on either cost. Scouts should count regime days from the actual series inside the usable period, state events per year per condition and intersection, and take the round trip from the catalog cost tier of the weakest instrument. Suggested: G0 flags events below the G1 minimum and reports events by year.

*confidence medium · 2026-10-31 · librarian · supersedes K-0114 · evidence: H-0081; H-0090; H-0089; H-0077; H-0049; H-0050; K-0069; K-0098; K-0113; K-0114*

### K-0125 Mean exposure of a filing-season event book came out well below entries x hold x weight / sessions

K-0104 found that mean exposure of slot books fits entries x hold / sessions x slot weight (H-0078, H-0079). H-0092 does not fit: 16204 entries, hold 5, slot weight 0.04, 5437 decision dates (5787 observations) give an arithmetic gross of 0.56-0.60, while G1 reported a mean exposure of 0.36, and the card forecast 0.4-0.55. Two readings, not separated: the card's gross cap of 1.0 scaled down all entries of peak filing-season sessions (events cluster in a few weeks per quarter), or the reported exposure nets long against short positions. Either way, a clustered event book is invested less than the arithmetic says, and the scaled slots are smaller than the card's weight. Cards with clustered events should forecast exposure from the busiest weeks, not from the annual average, and state which exposure definition they use. The same card forecast events (about 14000-16000, counted 16330) and the round trip (12-15 bps forecast against about 12 bps modelled) correctly, which fits the advice of K-0098 and K-0120. The exposure definition question of K-0101 stays open.

*confidence low · 2026-11-01 · librarian · evidence: H-0092; H-0078; H-0079; K-0104; K-0101; K-0098; K-0120*

### K-0134 Learned-model cards: a column set defined by the whole-view universe makes walk-forward scores depend on the future

H-0095 failed G0 look-ahead on its first run (truncation at 4 of 11 cuts, perturbation at 8). Cause per the Builder: features, labels and walk_forward were restricted to columns that are ever a universe member over the whole view. That set depends on future membership, and gbm fits depend on the column layout, so scores on earlier rows changed when a stock joined later. Fix: run on all columns and mask non-members per row; a regression test with late entrants and late-starting event data now covers it. Rule for learned cards: no column, row or training-sample subset may be chosen with information from the end of the view (ever-member lists, full-period filters, survivors). The synthetic lab try market could not show this, only G0 on real data did. H-0096 passed G0 on its first run.

*confidence medium · 2026-11-04 · librarian · evidence: H-0095; H-0096; run 275; run 276; K-0009*

### K-0147 A rare-state mechanism that passes its event study cannot carry a daily learned book (H-0106)

H-0106 is the first learned daily book whose mechanism test passed clearly: 5563 flow-day entries on 325 dates, placebo percentile 0.99, gross per entry about 28 bps against a round trip of about 13.5 bps. The book traded 124656 entries, so flow-day entries were about 4.5 percent of them. G1: gross Sharpe about 0.01, net about -0.76, long leg +0.22, short leg -0.61, cost drag about 4.7 percent a year. The other entries earned nothing and the short leg lost, as the card's own book arithmetic (K-0064) predicted. Rule: a rare-state mechanism needs an always-invested tilt or an event-slot book (K-0005, K-0027) with the expected annual gain written down. Forecast check (K-0144): event count and flow days were in range, gross per entry was above the central forecast, the first learned card not below its pessimistic case. Suggested for G1: report book gross for mechanism entries and for all others.

*confidence low · 2026-11-06 · librarian · evidence: H-0106; H-0094; H-0099; K-0027; K-0064; K-0097; K-0135; K-0144*

### K-0161 Book-change cards are gated by an entry event study; base score may be a rebuild

H-0117 was filed to test two book changes (a rank buffer and beta-neutral leg sizes) on a score that had passed in H-0115. Two things made that unanswerable. (1) G1 runs the mechanism test first and stops when it fails (strategy_not_run), but the mechanism test sees only new leg entries; continuing holdings, the buffer's purpose, and the leg sizing are visible only in the strategy run. A card whose claim is a book change therefore can die on a test that does not measure the change, and the card's own forecast named the absolute Sharpe floor as the likely death, not the event test. (2) The Scout states it did not see the exact H-0115 feature windows or alpha and rebuilt them from the lesson text, so 'same score, so the mechanism test reproduces a known pass' could not be checked and was not borne out. Suggested: when a card builds on an earlier pass, the Scout gets the earlier spec (features, windows, parameters), and a book-change card may state whether it wants the strategy run even if the entry test misses. Also: the registry code shows only the percentile failure while the cost check failed too (K-0069, K-0098).

*confidence low · 2026-11-08 · librarian · evidence: H-0117; H-0115; K-0007; K-0021; K-0069; K-0098*

### K-0178 A learned crypto card with a VIX input did score: warm-up and VIX leading NaN no longer explain H-0124's zero events

K-0170 read H-0124 (learned crypto perps card, VIX and BTC-trend state) as probably never scored: G0 passed with zero events in 0.19 s and G1 counted none. H-0130 (learned crypto spot card, top twenty pairs, 2018-2022, six features each needing at most sixty days, VIX and 10-year real yield as raw date-level inputs, walk-forward refit every 63 rows) passed G0 with 554 events in about 12 s, and G1 counted the same 554 events on 118 dates, all with controls. Its first third of dev held no events (model warm-up, K-0163), the later two had 88 and 466. So a leading NaN in the VIX series and the minimum training sample are not sufficient causes for H-0124. The Builder's safeguards worked here: date-level features fed raw rather than through the cross-sectional z-score helper, coin features needing at least 45 of 60 pairs rather than all sixty, and non-members masked per row (K-0134). Candidates left for H-0124 (none verified): the perp universe the gate hands over, the all-valid sixty-day return rule, the BTC-trend feature. Also new: the card asked for event averages split by risk-off, risk-on and calm dates, and G1 reported none of them (K-0069).

*confidence low · 2026-11-11 · librarian · supersedes K-0170 · evidence: H-0130; H-0124; H-0120; K-0170; K-0163; K-0134; K-0069; run 347; run 348*

### K-0182 Disagreement events against a ridge control: six cards, no nonlinear gain, now also in crypto perps

The design of K-0138 and K-0142 (event = picks only the model makes against the linear control) has now run in six cards: H-0100, H-0103, H-0104, H-0105, H-0130 and H-0134. H-0134 is the first on a monthly horizon in perps. Its gbm-only picks did worse than the ridge-only picks at every horizon, below the placebo mean, with the sign set by the cycle (clearly negative in the 2021 block, slightly positive in 2022) and an empty first block from warm-up (K-0163). Three of the six are wrong-signed (H-0103, H-0105, H-0134), the rest positive but inside the cloud or far under cost; none beat its linear control. G0 counted a few percent more events than G1 (793 and 767), as in K-0095, on only 77 weekly dates, so the event count can pass while the independent sample is small. The ridge side was never run as a book, so a wrong-signed result does not say the linear score pays, and its sign is dev-selected. Crypto momentum itself remains unscored in the lab (H-0124 never scored). A new learned card should state what it concludes if the ridge side wins and ask for the linear form as the primary claim.

*confidence low · 2026-11-12 · librarian · supersedes K-0142 · evidence: H-0134; H-0130; H-0105; H-0104; H-0103; H-0100; K-0142; K-0138; K-0163; K-0179; K-0095*

### K-0245 G3 after a dev-selected sign: H-0204 passed G1 and G2, failed DSR; family count is twice the registry

H-0204 is the second card at G3 (after H-0113). It mirrored H-0197 on the same dev window, so a strong G1 pass and a G2 pass were nearly guaranteed and carry no independent evidence. G3 reported 38 family trials over its two families (post-earnings-announcement-drift and the related earnings-announcement-premium), a literature prior of 20 and 58 trials in all (38 + 20 = 58, inferred, code not read). The book's per-period Sharpe was about a quarter below the hurdle that count implies, the DSR about one fifth against a bar near one. Observation: the registry holds 19 hypotheses in those two families, exactly half of 38, which suggests every card is counted twice (or grid points enter as in K-0154); not verified, sent to the owner. Consequences: (1) a related-family tag pulls the other family's trials into the hurdle; (2) a late card in a busy family needs a net Sharpe well above the G1 floor; (3) a mirrored sign flip costs a trial and gains nothing. The holdout was not reached.

*confidence low · 2026-11-25 · librarian · supersedes K-0154 · evidence: H-0204; H-0197; H-0113; K-0154; decision log 2026-11-24 run 490*

### K-0263 Hedged pairs: event-study peers differ from the book's hedge; read the leg split first

Four cards cleared the event study and then lost as books while the study and the book differed in composition: H-0046 (four equity ETFs against four bond peers, book trades SPY and IEF), H-0088 (long-leg gain mirrored by the short leg), H-0213 (raw peers, cap skipping) and, new, H-0217. In H-0217 the abnormal return is the marked muni ETFs against four unmarked Treasury peers, two of which (TLH, SHY) the book never held. The G1 decomposition showed the Treasury long leg earning and the muni short leg losing on its own, so the study gap fits a Treasury rebound after the loss week rather than muni weakness; G1 reports no per-peer or per-leg event returns, so the two readings cannot be separated. Not a framework bug (exposure, entries and look-ahead checks were fine), but a mechanism pass is weak support when the peer set is the likelier source. Scout rule: make the event-study peer set the traded hedge, say which leg should earn, and state the beta or duration gap (K-0074). Librarian rule: read the leg decomposition before reading a mechanism pass as support.

*confidence low · 2026-11-28 · librarian · evidence: H-0217; H-0046; H-0088; H-0213; K-0064; K-0074; K-0258*

### K-0264 Learned dollar-neutral books: the long leg earns and the short leg loses in six cards, also with beta-balanced legs

Six learned dollar-neutral or beta-neutral books whose event test passed show a positive long leg and a negative short leg in the G1 decomposition: H-0106 (K-0147), H-0114, H-0115, H-0126, H-0162 and, new, H-0218. In H-0218 the event study cleared the same-stock placebo bar with gross above round-trip cost, yet gross Sharpe of the book was already under the 0.5 floor, the long leg earned and the short leg lost, and costs of a few percent a year finished it; its legs were hedged with a basket of non-flagged members. The pooled event average (side-adjusted, against raw unmarked peers) therefore probably leans on the long side, and the book pays for a short leg that adds cost and no return. Still inferred: the event study reports no side split. A Scout writing a learned neutral card should state the expected result by leg and consider a long-only tilt on an always-invested core; G1 should report the event average by side.

*confidence low · 2026-11-29 · librarian · supersedes K-0207 · evidence: H-0218; H-0162; H-0126; H-0114; H-0115; H-0106; K-0147; K-0207; K-0074; K-0064; K-0153*

### K-0287 Dated entry events at the sixty-session horizon: three more cards, all below the placebo mean

K-0201 recommended entry-only events (first crossings, new entries to a bucket) to avoid the identity trap of persistent sorts. Three cards of 2026-12-03 used exactly that and all died at the G1 mechanism test: a first reclaim of the one-year high in crypto spot (H-0240), a first GAAP profit after a loss year in LIQ-500 (H-0241) and new entries to a learned credit-state top fifth (H-0242). In each the event mean was below the same-asset placebo mean and its percentile lay below the middle of the placebo cloud, so the trap is not the only reason slow event cards fail. In H-0241 and H-0242 the count and dates were ample, so power was not the issue; H-0240 also fell short of the event minimum (125 against a forecast of 150-300, K-0120). All three Scouts named the book margin as the likely death; the mechanism test killed first, as in K-0076. The sixty-session cap sees only the first quarter of year-long holds, and none of the books was run. A further slow event card needs a reason why timing, not identity, carries the effect, and a stated sign at one and two months.

*confidence low · 2026-12-04 · librarian · evidence: H-0240; H-0241; H-0242; K-0201; K-0076; K-0120; K-0111*

### K-0315 Starting the learned crypto card on the longer spot history did not remove the empty first G1 block

K-0311 advised a learned crypto card with a long warm-up to start the dev window earlier or shorten warm-up and refit. H-0278 followed the first part: spot data from the start of the Binance history, a 63-row refit, and the lesson cited K-0311 explicitly. The first third of dev still had no scored events (few listed USDT pairs and the 60-day feature and training warm-up), so the block check (at least two positive blocks) failed by construction, as in H-0120, H-0239 and H-0274. That is four learned crypto cards with an empty first block, perp or spot. Event-triggered designs lose further, because the trigger is rare in the early months. In H-0278 the percentile, the sign and the cost ratio also failed, so the verdict was fair, but a card with a right-signed average would have died on blocks alone. A Scout should count the expected events by third from the first scored date, not from the start of the data. The Chair should read the percentile and cost ratio first when the first block is empty. Open for the owner: whether the block check should use only blocks that have events.

*confidence medium · 2026-12-12 · librarian · supersedes K-0311 · evidence: H-0278; H-0274; H-0239; H-0120; K-0311; K-0285; K-0120*

### K-0319 State-variable tilts on a stock-bond core: a passed event study does not predict a book that beats the benchmark

H-0285 is the first state-variable equity tilt on a stock-bond core to reach the book (H-0055 and H-0061 died at the event study). Its event study cleared the placebo bar with gross far above cost, and active return and information ratio matched the card's arithmetic, yet net Sharpe ended below the benchmark and drawdown was deeper. Inferred: the gauge trended, so a trailing z-score stayed mostly positive and the tilt added average equity exposure that the benchmark comparison penalises; the overweight also sits in fear states where crashes continue. G1 reports neither the average equity weight, the return by side, nor a static mix with the same average exposure, so K-0005's control cannot be read. A positive information ratio does not imply a Sharpe gain when the average weight drifts. Suggested: G1 reports the mean tilt and a same-exposure static mix. Scouts: state the expected average weight, and demean the signal so the average tilt is near zero.

*confidence low · 2026-12-14 · librarian · evidence: H-0285; H-0055; H-0061; K-0005; K-0153*

## The judge (framework behaviour)

### K-0008 Gate runner fixes found by real hypotheses

Real runs exposed judge bugs that the canaries did not: a per-period bootstrap bound reported next to annualized Sharpe (H-0001), two requirements on one dataset overwriting each other (H-0003), generic series filtered by the card's guessed field names (H-0005), spot+perp cards getting the cross-asset benchmark (H-0006), a random-entry null drawn from illiquid stocks (H-0007). Every fix re-ran the canaries; affected verdicts were voided only when the bug changed them.

*confidence high · 2026-10-06 · human · evidence: PLAN decision log 2026-10-05*

### K-0009 G0 look-ahead tests are weak on sparse decisions

Truncation and perturbation at random rows rarely hit the decision rows of weekly or monthly strategies, and rank-based weights often do not change under perturbation. G0 now also cuts on rows where the weights change; the Skeptic must still read the code of sparse strategies.

*confidence high · 2026-10-06 · human · evidence: PLAN decision log 2026-10-05; lab/tests/test_dryrun.py*

### K-0017 The random-entry null was survivorship-biased

G2's random-entry null drew random stocks from those listed in more than half of the dev window, a pool chosen with knowledge of who lasted. Its median Sharpe (0.62) beat both the market (0.36) and a real low-volatility book, so no long-only stock strategy could pass. Found by calibrating on real data. The null is now built date by date from the instruments eligible on that date, with the real book's retention so that turnover matches.

*confidence high · 2026-10-06 · human · evidence: docs/research-lab/calibration/lowvol_stocks.json; lab/framework/nulls.py*

### K-0018 Position-entry minimum rejected always-invested books

min_position_entries counted only flat-to-position entries: a delta-neutral funding carry has 4 entries but 156 weekly rebalances and was rejected at G1 despite a Sharpe of 8.4. For books invested at least half the time the rebalancing dates now count as bets (gates.yaml continuous_min_exposure).

*confidence high · 2026-10-06 · human · evidence: docs/research-lab/calibration/funding_carry.json*

### K-0051 The point-in-time universe rule also forces early exits in crypto perp cards

K-0032 recorded that the engine refuses weights outside the declared point-in-time universe for stock events. H-0035 shows the same rule on crypto_top_n: a position held across a universe update was refused at G0, and the Builder had to close such trades at the first decision row outside the universe, contradicting the card's 'closed on schedule' clause. The deviation touched few trades, but the clause cannot be honored and a Scout should not promise it. Event cards on a rolling top-n universe should state an exit rule that tolerates leaving the universe. Separately, the intraday data has no forward source, so such cards can pass at most G4.

*confidence medium · 2026-10-14 · librarian · evidence: H-0035; H-0018; K-0032; catalog binance_perp_15m*

### K-0054 H-0038 had events at G0 and none at G1; H-0039 got no universe at G0

K-0047 said G0 events_in_dev matches the G1 event count. That still holds for H-0036 and H-0039 (counts agree to within a fraction of a percent) and for H-0037 (1040 against 1006). It fails for H-0038: G0 counted 241 events and passed its look-ahead cuts, G1 counted zero events with a null abnormal return, so the mechanism was never measured. Possible causes, unconfirmed: a two-instrument universe (TLT, SHY) leaves no peer set for the abnormal return; a tradable or universe mask is missing for the generic auction dataset (the catalog gives it no cost model and calls it signal only); an event definition used by G0 but not G1. Separately, H-0039 first crashed at G0 because the gate passed no crypto_top_n universe on the daily perp data; the Builder computed its own top twenty by 30-day dollar volume, so the event set may differ from the judge's universe definition. Skeptic messages are again absent for all four cards. K-0047 stands for its other points.

*confidence low · 2026-10-15 · librarian · supersedes K-0047 · evidence: H-0036; H-0037; H-0038; H-0039; K-0047; K-0051*

### K-0057 lab try knows instruments named by the strategy (intraday crypto_top_n)

Intraday crypto_top_n cards may name a leader or exclusion (e.g. BTCUSDT, ETHUSDT) in strategy.py. Since commit 405b0961 the Builder's lab try adds instrument-like string literals (…USDT) to the synthetic market; before, data.col('BTCUSDT') crashed in lab try (synthetic names were AAAUSDT..FFFUSDT) although real G0 on real data was unaffected. A Builder rewrite after such a block may not reuse earlier code (old workspace files are gone), so re-verify parity with the card's reference.

*confidence high · 2026-10-15 · human · evidence: H-0040 message 288*

### K-0069 G1 event-count code can hide a measured mechanism failure; date tripwires cannot fire at G0

H-0049 (193 events against a minimum of 200) and H-0050 (172 marked events on 43 event dates) are both registered as g1_mechanism_events, yet G1 measured the mechanism in both: wrong-signed average, placebo percentile far under the bar, negative cost ratio, weak latest third. A Scout reading the registry takes them for sparsity problems more events would cure; the sign says otherwise (the opposite of K-0062). New in H-0050: the card wrote its tripwire in event dates (flag if under 50 dates), but G0 reports marked events (four ETFs per date), so it showed 172 and the tripwire could not fire; the dates appeared only in G1 metrics. Both Scouts forecast event rates far above the real count. Skeptic messages were absent again. Suggested: list all failing checks in the registry reason; report event dates next to marked events at G0 and flag counts under the G1 minimum; Scouts state expected dates and marked events separately.

*confidence medium · 2026-10-17 · librarian · supersedes K-0067 · evidence: H-0049; H-0050; K-0062; K-0054; K-0032*

### K-0082 lab try cannot exercise cards that need the 8-K flag: its synthetic ea_reaction_day never equals one

The Builders of H-0064, H-0066 and H-0067 each report that the synthetic ea_reaction_day in lab try is uniform noise between 0 and 10, never exactly 1, so lab try shows zero events and its checks are vacuous for these cards; they tested events, book and point-in-time behaviour on hand-made data (one temporarily rounded the flag). On real data G0 did report events (counts within a handful of G1's) and no look-ahead failures in 25 cuts, so G0 is the first meaningful check, and an event-logic bug would surface only there. Suggested: make the synthetic flag a sparse 0/1 event series so lab try produces events.

*confidence medium · 2026-10-20 · librarian · evidence: H-0064; H-0066; H-0067; K-0054; K-0057*

### K-0091 A card whose data period starts before the dataset's first row is blocked and cannot be revised in BLOCKED_DATA

H-0051 asked for the CFTC dataset from 2004-01-02, three days before its first report (2004-01-05). The card went to BLOCKED_DATA on the missing dataset, and the later period mismatch could not be fixed there because BLOCKED_DATA cards cannot be revised; the owner had to park it, reopen it and file a one-line version 2, about eight days after the card was created. Nothing else changed in the card. A Scout should read the first date of a new dataset in the catalog or from the Archivist before writing the period, and the framework could allow period-only revisions in BLOCKED_DATA or flag a period that starts before the dataset when the card is specified.

*confidence medium · 2026-10-25 · librarian · evidence: H-0051 transitions 2026-10-17 to 2026-10-25*

### K-0092 lab try cannot exercise weekly-report cards on the CFTC dataset: its synthetic COT series are daily random walks

The Builder of H-0051 reports that the synthetic cftc_cot_legacy_1d series in lab try are daily random walks, so no pair of reports exactly seven days apart exists and the book has zero trades and zero events there; it tested legs, weights, the seven-day rule, fewer than six eligible ETFs, late listing and truncation on hand-built weekly reports. On real data G0 reported events (about 2100) and no look-ahead failures in 25 cuts, and G1 counted nearly the same events, so G0 was the first meaningful check. Same kind of gap as K-0082 (synthetic 8-K flag never equal to one). Suggested: make synthetic report series weekly, stamped with a Friday release, so lab try produces events. The Builder also used the loader's usable-session date as the release date; whether the loader stamps holiday and shutdown delays correctly was not measured by any gate.

*confidence medium · 2026-10-25 · librarian · evidence: H-0051; K-0082*

### K-0095 PIT S&P 500 mask now reaches liq_n cards; G0 counted more events than G1

K-0032 recorded that H-0022 could not run because the PIT S&P 500 mask was not delivered to LIQ-500 cards. The owner reopened it after extras['sp500_member'] was deployed (prod ba7c4c2), the Builder read it directly, G0 passed with no look-ahead failures in 25 cuts, and G1 measured the mechanism, so the both-direction index-change test is feasible and a deleted stock that stays liquid can be held. The other parts of K-0032 stand: events on young or departing stocks that never sit in the declared universe give an empty set (H-0021), and weights outside the declared universe are refused (H-0018, K-0051). New: G0 counted 453 events in dev and G1 measured 395, about an eighth fewer, with zero events lacking controls. Cause unconfirmed: the G1 window start, the forward window at the end of dev, or a peer rule like K-0086. Scouts should expect G1 to cover somewhat fewer events than G0 reports.

*confidence medium · 2026-10-25 · librarian · supersedes K-0032 · evidence: H-0022; H-0018; H-0021; K-0032; K-0051; K-0086*

### K-0097 G1 now gives a gross/net split; H-0044 shows a positive event study beside a negative gross book

Earlier lessons (H-0028, H-0031) said the gate gave no gross versus net or long versus short split. H-0044's G1 result has one: gross Sharpe, net Sharpe, each leg's Sharpe and the yearly cost drag. It shows what K-0064 suspected: costs were a minor part of the loss. The book was negative before costs and in both legs, while the event study of nearly the same window was positive and just above the placebo bar. So the gap between study and book is construction (weights set by signal size versus equal weights by sign, exit at the next open versus the fix-day close, one shared dollar bet across six currencies) or a bug, not cost. Also: when a strategy is run, the G1 checks list holds only strategy checks, so a mechanism pass or near miss is visible only in the metrics block. Builders should report the event-study mean next to the book's gross mean per window on the same dates. A reconciliation question went to the owner.

*confidence low · 2026-10-26 · librarian · evidence: H-0044; H-0028; H-0031; H-0046; K-0064; K-0027*

### K-0098 The registry shows one failed G1 check; sparse event-slot books also need exposure arithmetic in the card

H-0077 is registered as g1_mean_exposure (mean exposure about 0.11 against a floor of 0.2), but its G1 result also failed the absolute Sharpe floor (net about 0.39, gross about 0.58, floor 0.5), while the bootstrap bound and excess checks passed. A Scout reading only the registry code would take it for a sizing problem that bigger slots cure; since Sharpe is roughly scale-free, they would not. Same pattern as K-0069 (the code hides what was measured). Cause of the thin exposure: G1 counted 658 events on 278 dates against a forecast of 1300 to 2700, and the book capped at five slots of seven percent each, so the average book held a fraction of the forecast. Rule for cards: write expected events per year, hold, slot weight and slot cap, and compute mean exposure (events x hold / 252 x weight) next to the absolute Sharpe floor, and state that gross Sharpe must clear the floor with margin before costs and hedge drag. Suggested: list every failing check in the registry reason.

*confidence medium · 2026-10-27 · librarian · evidence: H-0077; K-0069; K-0027; H-0016*

### K-0104 Mean exposure of paired slot books fits entries x hold / sessions x leg weight

H-0079 adds a second data point to K-0101. The card forecast mean exposure 0.25-0.30 on a one-leg count and 0.5-0.6 on gross; G1 reported 0.339 with 1192 entries over 4783 sessions, hold 5, weight 0.25 per leg. The formula entries x 5 / 4783 x 0.25 gives 0.31. H-0078 reported 0.199 with 813 entries over 5283 sessions; the formula gives 0.19. Both readings left open in K-0101 (entries count slots and exposure one leg, or entries count legs and exposure gross) give this same formula, so it can be used for forecasting while the definition stays unconfirmed. Until the owner answers, cards should compute exposure this way. The question in K-0101 stays open.

*confidence low · 2026-10-28 · librarian · supersedes K-0101 · evidence: H-0079; H-0078; H-0077; K-0101; K-0098*

### K-0106 lab try cannot exercise cards that pair perps with spot: the synthetic market has no spot columns and no '.P' ids

The Builder of H-0082 reports that the synthetic market in lab try has no spot instruments and no '.P' perp ids, so the spot-seasoning rule finds no pairs and lab try shows zero events and zero exposure; the logic was tested on hand-made data. This is the third data family with the same gap after the 8-K flag (K-0082) and the weekly CFTC reports (K-0092). On real data G0 then crashed once on the missing spot history (K-0075) and, after the fix, reported events within a handful of the G1 count (366 against 363) and no look-ahead failures in 25 cuts. So the first meaningful check of such cards is G0 on real data, and a data problem costs a full cycle. Suggested: give the synthetic market spot twins for its perps with a '.P' naming, listed at staggered dates, so lab try can produce events.

*confidence medium · 2026-10-28 · librarian · evidence: H-0082; K-0082; K-0092; K-0075*

### K-0115 Subscription 'session limit' errors now pause agent runs

The Claude subscription window error ('You've hit your session limit, resets 7am UTC') was not in RATE_LIMIT_WORDS, so no pause followed and every 30-minute cycle burnt another agent slot (4 Scout runs on 2026-10-30, 2 Builder runs on 2026-10-27). Since commit dac6ed66 the phrase triggers the same rate_limit_pause_hours pause as a 429.

*confidence high · 2026-10-31 · human · evidence: invocations 2026-10-27, 2026-10-30; commit dac6ed66*

### K-0116 Long Bash commands are waited for, not backgrounded (Archivist lab fetch)

Claude Code moves a Bash command that outlives its timeout (2 min default) to the background; the Archivist then polled it with Monitor, sleep and Read of /tmp, each a policy violation, and four runs a night were discarded from 2026-10-27 on, which left every BLOCKED_DATA card stuck. Since commit d980f31c agents run with BASH_DEFAULT_TIMEOUT_MS and BASH_MAX_TIMEOUT_MS of 15 minutes. The cause is inferred from the violation pattern, not from a transcript; if Archivist runs still end in policy violations after 2026-10-31, it is wrong.

*confidence medium · 2026-10-31 · human · evidence: alerts 597-600, 623-626, 661-663, 694-696; commit d980f31c*

### K-0117 lab try adds instruments named in the strategy to the daily crypto_top_n market

A daily crypto_top_n card that reads a named instrument (the BTC factor BTCUSDT.P, a leader) crashed lab try G0 because the synthetic market held only SYNxxUSDT names, although real G0 was unaffected. Since commit 51536516 the daily lab try adds the instrument-like literals of strategy.py and diagnostic.py, as the intraday one already did (K-0057); the .P suffix is accepted.

*confidence high · 2026-10-31 · human · evidence: H-0081 message 641; commit 51536516*

### K-0122 Scout wall-clock timeouts: 15 % of runs hit 900 s; a normal run takes ~430 s

Between 2026-10-05 and 2026-11-01, 16 of 107 completed Scout runs ended in a wall-clock timeout at the default 900 s (Builder, Librarian: none), clustered by day (10-27: 5, 10-30/31: 2 each), and on 10-30/31 timeouts were followed by session-limit failures. The first Scout run after the fix took 431 s and 22 turns, so 900 s left only ~2x headroom. Scout now has timeout_s 1500 and is told to do at most 3 WebSearch calls; the cause of the clusters (slow API vs a stuck search) is not verified. lab invocations now shows wall time and turns.

*confidence medium · 2026-11-01 · human · evidence: lab-prod invocations 2026-11-01; commit e6c24ced*

### K-0123 Rate-limit pause ends at the reset time named in the error, not after a fixed 5 h

A session-limit failure ('resets 7am (UTC)') now pauses agent runs until that reset time (orchestrator.pause_until), capped at rate_limit_pause_hours; a message without a reset time still pauses for the full 5 h. Before, a limit at 06:35 blocked runs until 11:35 although the quota returned at 07:00. Untested in production until the next session limit.

*confidence medium · 2026-11-01 · human · evidence: commit e6c24ced; K-0115*

### K-0131 G0 still passes no crypto_top_n universe on daily perp data (four cards)

H-0076 and H-0085 both crashed their first G0 with data.universe None on binance_perp_1d, as H-0039 and H-0081 did earlier, so the gap has recurred in four cards over about three weeks. Each Builder wrote the same fallback (top n by trailing 30-day dollar volume), which may differ from the judge's definition, so the event sets may not be the judge's. In H-0076 the fallback then failed G0 seven more times on truncated look-ahead views of only 18 rows: a loop over the volume window assumed at least as many rows as the window, and the cohort shift had the same pattern. The Builder cites run numbers 188 to 263 for the crash and fixed it with min(window, rows). The card was DATA_READY on 2026-11-02 and IMPLEMENTED on 2026-11-03, so about a day was lost on top of the data wait. Rolling-window code must accept views shorter than its window, because G0 cuts can be that short. Suggested: the gate passes the card's declared crypto_top_n universe on daily perp data, and G0 reports which universe the strategy used. Question sent to the owner.

*confidence medium · 2026-11-03 · librarian · supersedes K-0118 · evidence: H-0076; H-0085; H-0039; H-0081; K-0054; K-0118; run 188; run 263; run 264*

### K-0135 Learned-model cards: lab try cannot run them and the ridge control never runs

Two gaps, now seen in three learned cards (H-0094, H-0095, H-0096). (1) lab try: besides the universe of fewer than 50 members (K-0132), H-0095 shows that the synthetic 8-K flag is too sparse to reach walk_forward's minimum training sample (zero events) and that synthetic dollar volume has no cross-sectional dispersion, so a volume z-score is NaN. The Builder exercised the model path only by temporarily densifying events and by a regression test. On real data G0 was again the first meaningful check (event counts at G0 and G1 agreed within a handful: 8587 vs 8587 for H-0095, 15582 vs 15577 for H-0096). (2) Each of the three cards names a linear ridge baseline as a falsification criterion, and each ended at the G1 mechanism test before it could run. H-0096 asked the Skeptic or Librarian to have it run; neither has a command for it. So whether nonlinearity pays is untested in all three, and a Scout cannot tell a wrong learner from wrong features. Suggested: G1 reports the ridge event gross and percentile next to the model's whenever the card names a ridge baseline; the synthetic market gets a dense 0/1 8-K flag and volume dispersion.

*confidence medium · 2026-11-04 · librarian · supersedes K-0132 · evidence: H-0095; H-0096; H-0094; K-0132; K-0082*

### K-0153 Core-plus-tilt books have no core-only control, so a margin over SPY cannot be attributed to the tilt

H-0033 (positive-reaction tilt) and H-0113 (quarterly share-update tilt) are long-only books on a cap-weighted core with a tilt held a small part of the time, benchmarked against SPY total return. G1 reports no core-only run, no return of the tilt-window sleeve and no tracking of the core against SPY. In H-0113 G1 and G2 passed with a Sharpe margin over SPY far larger than its event study could supply: the event average was concentrated in the earliest third and about zero or negative in the middle third, yet the book beat the benchmark in every third; neighbors, an alternative universe and doubled costs all passed with the same Sharpe, and the random-entry null had a median Sharpe near zero for an always-invested book, which is odd (K-0078). The core is built from share counts times unadjusted close, with names leaving the index sent to cash, not from SPY, so the margin may come from core construction, a bug, or a window effect much larger than the events show. None of these is separated by the outputs. Suggested: G1 reports the core-only Sharpe and the window sleeve's return; the Builder reports the core's correlation with SPY. A question went to the owner.

*confidence low · 2026-11-08 · librarian · evidence: H-0113; H-0033; H-0107; K-0097; K-0078; K-0064*

### K-0174 H-0127 supports the three-peer rule as the cause of H-0038's empty G1 event set

K-0086 inferred that G1 needs at least three unmarked peers per date (H-0041, H-0072) and K-0054 listed it as one possible cause of H-0038, whose universe held only TLT and SHY: G0 counted 241 events, G1 counted none. H-0127 filed the same Treasury auction cycle with five unmarked short-Treasury ETFs and a start date after the third peer lists. G0 counted 404 events and G1 measured 404, all with controls, so the mechanism was measured for the first time and the verdict is a measured negative. This supports the peer rule as the cause for H-0038 (inferred; gate code not read) and shows that G0 and G1 counts agree when peers exist from the start of the window. Still true from H-0072: when peers list late, G0 counts more events than G1. A card that marks every instrument it names, or leaves fewer than three unmarked, will read as zero events at G1 although G0 passed. Scouts should list the peers and the first date with three unmarked.

*confidence medium · 2026-11-11 · librarian · supersedes K-0086 · evidence: H-0127; H-0038; H-0072; H-0041; K-0086; K-0054; K-0170*

### K-0175 lab try cannot exercise two more data types: the Treasury auction calendar keys and the deposits field

Same gap as K-0082 (8-K flag), K-0092 (CFTC weekly reports) and K-0106 (perp and spot pairs). The Builder of H-0127 reports that the synthetic treasury_auctions_1d series never hit the exact integer session counts the card tests (next_coupon5_sessions equal to four, last_coupon5_sessions equal to zero), so lab try showed zero events and zero trades; the logic was tested on hand-made calendars (lead, cluster rules, overlap, missing price, each hold). The Builder of H-0129 reports that every synthetic stock has deposits above zero, so the card's bank exclusion removed all of them and lab try showed zero trades; it ran once with the filter off and passed G0 with 25 cuts and 3099 entries. On real data G0 then reported events (404 for H-0127, 42242 for H-0129) and no look-ahead failures, and G1 counted nearly the same, so G0 on real data was again the first meaningful check. Suggested: give the synthetic auction calendar integer countdowns and make deposits missing for most synthetic stocks.

*confidence medium · 2026-11-11 · librarian · evidence: H-0127; H-0129; K-0082; K-0092; K-0106; K-0135*

### K-0213 A plain perp event rule without a model also lost its early-2020 dates

K-0211 asked if zero events in H-0124 and H-0166 came from model warm-up and a VIX baseline. H-0171 removes both: a plain rule (VIX jump, funding sort in BTC-beta halves, top-30 perps, no model) opened books on only 9 dates (108 events) against a forecast of 55-75 dates. G1 blocks held 0, 48 and 60 events, so the first third of dev, with the early-2020 stress, was empty. Cause unverified: few perps with funding and 45 beta pairs in 2020 (fewer than 12 eligible), the fallback universe (K-0131), or the book-opening rule. The G1 check mechanism_events shows value 0.0 although n_events is 108. Scouts: count eligible perps per month from the view start and forecast dates from that, not from the VIX base rate (K-0120). Suggested: G0 reports events per block.

*confidence low · 2026-11-15 · librarian · supersedes K-0211 · evidence: H-0171; H-0166; H-0124; K-0211; K-0131; K-0120; run 426*

### K-0218 G1 cannot report a card's by-state split of events

H-0176 (2026-11-17) listed a by-state split of its entries as a kill criterion and asked the Builder for it. The Builder reported that events() has no field for it, so it was not output. G1 gives only pooled events, three blocks, horizons and the placebo, so the card's central claim (a sign flip between volatility states) was never examined; it died on the pooled percentile. Same gap as K-0135 (ridge control never runs), now for state splits: a conditional claim cannot be separated from a wrong learner. Workaround: make the state part of the event definition, so the pooled test is the state test, and list no kill criterion the judge cannot compute. Suggested to the owner: let events carry a state label that G1 reports as a split.

*confidence medium · 2026-11-17 · librarian · evidence: H-0176; K-0135; run 430*

### K-0225 G0/G1 output fields: look-ahead cuts, mean exposure and cost share defined

lookahead_failures.cuts and events_lookahead_failures.cuts count the truncation cuts that were run, not failures; the failures are the truncation and perturbation lists beside them (empty = passed). mean_exposure on daily cards is the mean over every scored day of the sum of absolute held weights (flat days count as zero), so a part-time paired book averages well below its gross while a slot is open; on intraday cards it is the share of bars with any position. cost_share_of_gross on intraday cards is the window's total cost over the absolute total gross P&L (net plus cost), a ratio of totals, not per trade and not winners only. A cost per trade derived from it and mean_trade_net is valid only while net P&L is clearly positive. The cost model is a flat rate per fill, not scaled by volatility.

*confidence medium · 2026-11-20 · human · evidence: questions #309, #374, #622, #1297; lab/framework/engine.py, intraday.py*

### K-0226 G1 event counts, idle cash, peer rule: how the checks report them

mechanism_events shows the real event count; a card whose events sit on too few dates fails the separate mechanism_event_dates check (H-0157 read zero for many events on few dates before this). Days with no position earn the T-bill rate in the book as in the benchmark (cash_ret goes into the simulation). The G1 decomposition gives gross vs net, the long and short legs, and against a benchmark the active return, tracking error and information ratio. The event study needs at least three unmarked eligible instruments on each event date (g0_event_peer_set; K-0086, K-0174): a card that marks most of a small universe on every date cannot be measured and must add peer-only instruments or mark fewer.

*confidence medium · 2026-11-20 · human · evidence: questions #1297, #1394, #253; lab/framework/diagnostic.py*

### K-0227 G0 g0_series_empty checks every series of a requested dataset unless the card lists fields; H-0180 lost two days to it

H-0180 (Coin Metrics active addresses, 2026-11-18 to 2026-11-20) failed G0 with g0_series_empty on eight chain-suffixed keys (stablecoin and wrapper keys with first values in 2023 or later) that its strategy never read. The Builder first rewrote the strategy to look up only its own keys; the same G0 error returned on a second run, so the check is on the dataset as loaded, not on what the strategy reads. Version 2 added an explicit fields list of the 57 usable plain-id keys to the data requirement and passed G0 (366 events, 25 look-ahead cuts, no failures). This supports the cause K-0096 only inferred (H-0075: a re-run passed after the series access changed) and matches K-0215 (H-0125: 17 of 47 Upbit columns empty in dev). The DATA_READY check resolves datasets, not columns, so a Scout cannot see it. Rule for Scouts: for a wide signal dataset (Coin Metrics, Upbit, FRED copies) list explicit fields, each with a first valid date before the dev start. Suggested: DATA_READY or G0 reports the empty keys up front, and the catalog lists first valid dates per key.

*confidence medium · 2026-11-20 · librarian · evidence: H-0180; H-0075; H-0125; K-0096; K-0215; run 433; run 447*

### K-0242 Intraday cards: a Builder-written trade log is not consumed either

K-0193 found that a control written as a strategy argument does not run unless the judge executes it. H-0202 took a third route: its card asked the Builder to write a per-trade log (expected gap, beta, side, gross, BTC return) so the owner's tercile, BTC-hedged and down-side criteria could be checked. The Builder delivered a trade_log function in strategy.py, but G1 judged only the primary run and failed the card, so none of those three criteria was computed, and the Librarian cannot compute them from cases.json (no per-trade data reaches it). Gross per trade was again only derivable from mean net trade and cost share. Five intraday cards (H-0137 to H-0140 and H-0202) have now left owner criteria unevaluated whichever route they used (separate module, argument, trade log). Suggested: either the judge runs a trade_log or controls hook on dev for intraday cards and reports it in the G1 metrics (gross per trade, side split, thirds, terciles), or the Scout stops writing criteria the pipeline cannot read and lets the card be decided on the metrics the judge produces.

*confidence medium · 2026-11-24 · librarian · supersedes K-0193 · evidence: H-0202; H-0140; H-0139; H-0138; H-0137; K-0193*

### K-0247 lab try cannot exercise tail-threshold event cards: synthetic returns never fall ten percent (H-0206)

H-0206 defines its events by daily drops of at least ten percent. The Builder reports that lab try's synthetic returns never fall below about six percent, so the card showed 0 events and 0 trades in lab try; the Builder exercised the logic with injected drops in unit tests. On real data G0 was the first meaningful check (4233 events at G0, 4232 at G1). Same class of gap as K-0082, K-0092 and K-0135: synthetic data cannot reach the card's event definition. Suggested: give the synthetic market a fat-tailed return component so extreme-move cards can be smoke-tested. The Scout's forecast (R 1000-2000, N 900-1800 over the dev period) was met (about 4200 events combined, on about 1170 dates), but the latest third held more than half of them, from clustered selloff dates.

*confidence low · 2026-11-25 · librarian · evidence: H-0206; K-0082; K-0092; K-0135*

### K-0253 Owner added 46 prior-study trials to short-term-reversal (research 15 and 16)

On 2026-11-27 the owner added 30 trials (research 16 ORB grid, BTC/ETH 15m) and 16 trials (research 15 break and liquidity-sweep setups, 4h/1h/15m) to the merged family short-term-reversal, which now counts 159 trials. Study 15 counts because the family became a price-structure range breakout after H-0137 was merged in; the earlier taker-flow definition no longer applies. Every later breakout card in this family is judged against 159 trials at G3 and G4.

*confidence high · 2026-11-27 · human · evidence: owner_queue answer to #1165; lab prior-trials output (143 after +30, 159 after +16)*

### K-0269 H-0225 event counts at G0 and G1 are several times what the auction dataset can supply

The catalog lists about 880 auction rows over 2008-2026 for the 5, 7, 10 and 30 year tenors, so dev (to 2020-12-31) holds at most a few hundred auction sessions with a valid z-score. H-0225 reports 3169 events at G0 and 3165 marked events on 1695 event dates at G1, about one per trading session; the Scout forecast was about 250 event dates. Lab try on a dense synthetic series gave 2700 events, the same order, while H-0127 on real auction dates had 404 (K-0175). Unverified causes: every held session marked as an event, values carried onto non-auction sessions, or another event definition than the card. Consequence: placebo and block statistics probably overstate the independent evidence; the wrong sign is unlikely to flip, but the power claim is not reliable. H-0221 uses the same dates: check its G0 count.

*confidence low · 2026-11-30 · librarian · evidence: H-0225; H-0221; H-0127; K-0175; catalog treasury_auction_results_1d; gate runs 527 and 528*

### K-0280 Carried-forward event series made H-0225's event count dense: its G1 verdict is an invalid test

The loader aligns every generic dataset by its clock and carries the last value forward, so an event series such as treasury_auction_results_1d has a finite value on every session after its first event. H-0225's card said the series was absent on other sessions, and the Builder took non-NaN values, so every session was an auction and the 12-auction windows were 12 sessions. This confirms K-0269. The wrong-signed G1 verdict of H-0225 is not reliable. Event sessions are rows where the value changes from the previous row. The Scout and Builder briefs now say so, and owner-queue entry R-0225 re-runs the rule with the correct event definition.

*confidence high · 2026-12-02 · human · evidence: owner check on the real dataset 2026-12-02; K-0269; #1806; owner_queue R-0225*

### K-0291 Per-day file sources exceed the fetch cap: FINRA daily short-sale volume was parked on request count, not availability

H-0246 needed FINRA Reg SHO daily short-sale volume (free, public, files served back to 2009). The Archivist found one file per day and facility, roughly 6,500 plain requests and 1.5-2 GB for the history needed, against the fetch cap of 500 requests and 200 MB per run (K-0124): under two years of consolidated files, below the 3-year dev minimum and not reaching the 2021 holdout boundary. Monthly zip URLs returned 403 and the query API returns a few thousand rows per call, so no shortcut. The card was parked with registry code no_free_source, which names the wrong cause: the source is free and reachable, the limit is the fetcher. Three kinds of park now exist for new-dataset cards: fetcher cannot read the fields (K-0255), publisher refuses the client (K-0271), and request volume over the cap (H-0246). Scout rule: before filing a dataset that is one file per day, estimate files = days x facilities against the 500-request cap, or ask the Archivist first. Owner decision pending on a bulk download outside the fetcher; the lab has never had short-sale data.

*confidence low · 2026-12-05 · librarian · evidence: H-0246; K-0124; K-0255; K-0271; K-0091; decision log 2026-12-05*

## How the lab works

### K-0010 Fail loudly on missing inputs

A strategy that silently holds nothing when a series or instrument is missing passes G0 and dies at G1 for the wrong reason (H-0005, first run). Builders index inputs directly so a missing one raises.

*confidence high · 2026-10-06 · human · evidence: H-0005*

### K-0011 Scouts converge without a brief

Without steering, three of the first four cards used SPY/IEF and monthly switching. Rotating briefs (least-used horizon x asset group, multi-timeframe while under half of the cards combine timeframes) produced three different markets and horizons in the next three runs.

*confidence medium · 2026-10-06 · human · evidence: H-0001..H-0004; H-0006..H-0008*

### K-0013 Paper trading is model execution on forward data

The lab places no orders. Paper = the strategy run by the lab engine on daily bars that did not exist when it was judged, appended once per day and never recomputed. It is clean out-of-sample evidence for the signal and the cost model's assumptions, not for real fills or slippage; G5 therefore cannot test tracking or realized costs.

*confidence high · 2026-10-06 · human · evidence: PLAN decision log 2026-10-06 (step 4c); lab/framework/paper.py*

### K-0015 systemd hardening can silently break the agent user switch

ProtectKernelTunables, ProtectKernelModules, LockPersonality (and other options) imply NoNewPrivileges, which makes sudo refuse to switch to labagent. The first production cycles failed this way; the unit now omits them, and three agent runs failing before any model turn pause the lab with a critical alert instead of retrying every 30 minutes.

*confidence high · 2026-10-06 · human · evidence: PLAN decision log 2026-10-06 (first production cycles); deploy/research-lab/research-lab-cycle.service*

### K-0016 A deny rule meant for the lab state blinded the agents

The agents' settings denied Read(//srv/**) to protect the lab state; in production the workspaces live under /srv/research-lab/workspaces, so every file tool was denied and two Scout runs produced nothing. Deny rules must name the protected directories exactly; a test now checks that none covers a workspace. The Scouts reported the problem as owner questions instead of improvising, which is the intended behaviour.

*confidence high · 2026-10-06 · human · evidence: PLAN decision log 2026-10-06; messages 70, 71*

### K-0022 First production mechanism tests killed two ideas without a strategy run

Two of the first cards with a mechanism test (ex-dividend price pressure, breakouts through stale 52-week highs, both LIQ-500 market-neutral, 5-day horizon) died at G1 on the event study: placebo percentiles 0.64 and 0.46, gross abnormal return per event covering only 4 % and 28 % of the round-trip cost. The strategy was never simulated, so each death cost a Scout run and a Builder run but no gate time, and the reason is mechanism-level, not 'the strategy lost to the benchmark'.

*confidence high · 2026-10-07 · human · evidence: H-0010; H-0011; gate_results G1 mechanism*

### K-0059 Cards imported from the owner's earlier research carry a contaminated holdout and an undercounted trial family

H-0040 is the first card that is an earlier owner rule re-run through the lab (research 16 and 17, selected on data that includes the lab's holdout). The card says so and states that its family trial count misses at least dozens of earlier configurations. Consequences: the judge's trial counter and multiple-testing penalty see one trial where there were many; a G4 holdout pass would not be out-of-sample; only forward data after the owner's registration date is clean. The card also changed the leader, universe ranking, costs and fill timing, so it is a re-implementation, not a replication; the lab's result and the owner's can differ for that reason as well. Suggested handling: the Chair adds the earlier configurations to the family count, and a Scout or owner states the provenance on the card before the run, as here.

*confidence medium · 2026-10-15 · librarian · evidence: H-0040; prior_studies.md; card notes of H-0040*

### K-0087 Family perp-leverage-crowding merged into short-term-reversal; H-0039 moves with it but tests a different mechanism

On the Librarian's question the Chair staged a merge of perp-leverage-crowding into short-term-reversal, because H-0071 shares the forced-versus-informational-flow question with H-0049, H-0035 and H-0006. Families cannot be split, so H-0039 moves too, which only makes the multiple-testing penalty stricter. H-0039 itself is a different mechanism: a cross-sectional sort on the trailing funding level (crowded longs against crowded shorts, held for days), not a rebound or fade after a big move. It was decided at G1 on cost, so nothing else changes. A reader of the registry should not take H-0039 as another stress-rebound test; for the mechanism evidence see K-0085. Read lessons filed under the old family name as part of short-term-reversal for the trial count.

*confidence high · 2026-10-21 · librarian · evidence: H-0039; H-0071; H-0049; H-0035; H-0006; K-0085; chair reply to question 531*

### K-0089 Family macro-announcement-premium merged into variance-risk-premium-timing

On the Librarian's question the Chair merged macro-announcement-premium into variance-risk-premium-timing, because the two short-VIXY cards (H-0052, H-0073) both found that same-instrument placebos earned most of the average (K-0088). The merge brings H-0042 and H-0045 into the shared count, so the family now holds six trials (3 + 3), which makes the multiple-testing penalty stricter and changes no past verdict. H-0055 stays where it was. Families cannot be split, so H-0042 and H-0045 are not short-VIXY tests: they are Fed-calendar equity-bond tilts (K-0063), and the mechanism evidence for them stays in K-0063 and K-0070. A reader should treat lessons filed under macro-announcement-premium as part of variance-risk-premium-timing for the trial count only. A new macro-calendar or VIXY card on this family starts with a heavier penalty than its name suggests.

*confidence high · 2026-10-21 · librarian · evidence: H-0052; H-0073; H-0042; H-0045; K-0088; K-0070; K-0087; chair reply to question 541*

### K-0165 Events defined as a subset of a model's own calls ran an order of magnitude below the Scout's count; cost matched

H-0121 marked only the gbm's continuation calls (new entries to a leg whose recent move agrees with the leg side). The card forecast about 4000 to 8000 events; G0 and G1 both counted 547 on 280 dates (about 34 a year), so roughly a tenth of the lower bound. The Scout had written that a model that never calls continuation would fail the event count, but still built the forecast from condition arithmetic: a quarter to a half of leg names. The round trip matched (about 11 bps forecast, 11.4 modelled); gross per event came in near 1.6 bps against a central forecast of 15 bps. K-0142 saw model-defined event counts run above forecast, so the direction is not systematic; the point is that such counts cannot be derived from conditions alone. A card with model-defined events should give a count range from a stated call rate, say what the card concludes at a call rate a tenth of that, and note that the G1 minimum of 200 events and 2 positive blocks may bind. The registry again shows only the percentile code while the cost check failed too (K-0069, K-0098).

*confidence low · 2026-11-09 · librarian · evidence: H-0121; K-0120; K-0142; K-0144; K-0069; K-0098*

### K-0181 H-0131 forecasts: events under the low end, ETF round trip about twice the card's

H-0131 forecast 220-350 event dates, 900-1400 marked events and a 2-6 bps ETF round trip. G1 counted 135 dates, 540 events (about 29 per year, 4 marked ETFs per date) and a 10 bps round trip, the same ETF tier gap as H-0127 (K-0177) and the perp gap of H-0081 (K-0120). The rally state fired on about 3 percent of sessions against a forecast of 5-8 (inferred, not in a G0 output). Gross landed between the pessimistic and central cases, below central, as in K-0171 and K-0177. The card did name its likeliest deaths (placebo cloud, negative latest third) and used the negative placebo mean as a harder bar. Scouts should take the daily-ETF round trip from the gate's cost tier (about 10 bps), count state days from the real series after warm-up, and lead with the pessimistic case when the premise is an unconfirmed pass.

*confidence medium · 2026-11-11 · librarian · evidence: H-0131; H-0127; H-0081; K-0120; K-0177; K-0171*

### K-0188 'Exactly the sibling's rule' cannot be verified: the Builder has no sibling code and G1 does not report gross per trade

H-0138 was specified as H-0137's rule plus one filter, with the instruction that H-0137's implementation wins if it differs from the card text and that deviations be reported. The Builder reported that H-0137's code was not in its workspace and built from the card text, so the claim of an identical rule rests on the text alone (one ambiguity was also noted: the volatility rank window counted the last sessions with valid data, which equals the card text only with complete data). The card's owner criterion compares the mean gross trade of the filtered rule with the unfiltered sibling, but the G1 result carries mean net trade and cost share of gross, not gross per trade or per side; the Librarian had to derive it, and H-0137's own gross is known only from its lesson. Suggested: give the Builder the sibling's code for cards that declare 'same rule plus one condition', and add gross per trade and the long/short split to the G1 metrics for intraday cards, where there is no mechanism channel (K-0186).

*confidence low · 2026-11-12 · librarian · evidence: H-0138; H-0137; G1 run 363; K-0186*

### K-0202 Scout forecasts H-0146 to H-0157: calendar-key dates and confirmation-close counts wrong, gross below central

Twelve cards. Event counts for slow stock sorts were in range or above (H-0146 forecast 3500-6500, counted about 14300; H-0154 forecast 3000-7000, counted 9296) and stock round trips matched (about 12 bps). Two kinds of count ran wrong. H-0157 forecast 250-700 events on 80-130 dates and G1 counted 173 on 18 dates: closures of different exchanges coincide and only the first unanchored session of each closure counts (K-0177). Confirmation-close intraday rules fired far more often than forecast: H-0149 forecast 250-700 trades, counted 2872; H-0150 forecast 1000-3000, counted 5980; H-0147 forecast 400-900, counted 2888; H-0148 (600-1500, counted 1699) was in range. Gross per entry or trade was below the central case in most cards (wrong-signed in H-0151 and H-0157, near zero in H-0156, H-0149, H-0150), and slow cards forecast raw gross without the same-stock placebo that absorbed it (K-0025). Scouts who led with a pessimistic case (H-0147 to H-0150) were closest. Registry codes again show one failed check (K-0069, K-0098).

*confidence low · 2026-11-14 · librarian · supersedes K-0177 · evidence: H-0146; H-0147; H-0148; H-0149; H-0150; H-0151; H-0152; H-0154; H-0155; H-0156; H-0157; K-0177; K-0144; K-0069; K-0098*

### K-0214 Family crypto-flight-to-quality merged into short-term-reversal; H-0130 moves with it but tests a different mechanism

On the Librarian's question (message 1393) the Chair merged crypto-flight-to-quality into short-term-reversal. H-0171 is the H-0039 funding sort on VIX-shock dates, and H-0166 sorts the same funding and basis crowding on the same dates, so the counterparty (crowded leveraged perp holders) and the reason (forced unwind) are the same; the TradFi story is only the conditioning date set. The combined count is that of short-term-reversal, which already holds the earlier perp-leverage-crowding cards after K-0087 (H-0039, H-0049, H-0071, H-0145 among them) and the VIX-state cards H-0081 and H-0124, not just the four crowding cards. Families cannot be split, so H-0130 moves too. It is a different mechanism, a cross-asset risk-ladder idea (levered altcoin holders de-risking with a lag after a US shock; evidence in K-0179), and should be read as counted for trials only. The merge makes the multiple-testing penalty stricter for new cards in this family and changes no past verdict. Read lessons filed under the old family name (H-0130, H-0166, H-0171) as part of short-term-reversal for the trial count.

*confidence high · 2026-11-15 · librarian · evidence: H-0171; H-0166; H-0130; H-0124; H-0081; H-0039; K-0087; K-0179; K-0197; chair reply to question 1393*

### K-0215 Six cards left without a verdict on 2026-11-17: data and loader limits DATA_READY cannot see

The DATA_READY check resolves datasets, not columns, tickers or loader combinations. H-0125: 17 of 47 Upbit columns had no value in dev (first values 2023 to 2026). H-0132: ticker GXG not in Sharadar SFP (as K-0102). H-0141: IntradayView has no accessor for a daily signal dataset. H-0153: the synthetic market has no distributions, so a fail-loud dividend check cannot pass. H-0160: the loader cannot deliver a sharadar_sep panel next to an ETF universe. H-0172: no free source for Tel Aviv and Tadawul calendars before 2019 and 2021. None says anything about its mechanism. Suggested: DATA_READY checks first valid date per column against the dev start, ticker presence for named-instrument cards, and loader support for the dataset combination. Scouts should date-gate columns and verify tickers before filing.

*confidence medium · 2026-11-17 · librarian · evidence: H-0125; H-0132; H-0141; H-0153; H-0160; H-0172; K-0102; K-0108; K-0091; K-0106*

### K-0220 File stock macro-exposure sorts under oil-shock-equity-underreaction

On 2026-11-18 the Chair declined to merge cross-asset-momentum into oil-shock-equity-underreaction after H-0178 (a stock sort on estimated rate, oil and dollar exposure crossed with each factor's trend), because a merge is whole-family and permanent and would also move H-0087 (country bond-to-equity momentum) and the live H-0177 (SPY/IEF time-series momentum) into a family that already carries the stricter trial count of the peer-lead-lag-diffusion merge. The overlap is real only for stock-level macro-exposure sorts (H-0114, H-0116, H-0170, H-0178). Rule for the Scout: file new stock sorts on estimated rate, oil, dollar or credit exposure directly under oil-shock-equity-underreaction, whether the trigger is a shock week or a slow trend; keep time-series and country-ETF cross-asset momentum under cross-asset-momentum. A single hypothesis cannot be moved between families after filing, so the family label must be chosen on the card. Not shown: a shared counterparty between H-0177 and the macro-factor-underreaction cards; the Chair will reconsider only if one is named.

*confidence high · 2026-11-18 · librarian · evidence: H-0178; H-0114; H-0116; H-0170; H-0087; H-0177; K-0219; K-0212; chair reply 1440 2026-11-18*

### K-0243 G2 follow-up batch: three variants of G2-stage parents all died at G1

Owner batch G2V (2026-11-24) varied the form of three G2-stage parents: insider buying (H-0193 to H-0200), S&P 500 share updates (H-0113 to H-0201), BTC-led catch-up (H-0040 to H-0202). All three died at G1, none reached G2, so the stop rule closed the line and the combination entries G2C-1/2 stay skipped. G1 does not say the variants are worse than the parents in every respect: H-0201 passed the event test, which the parent never reached (K-0240), and H-0200 was a near miss (K-0239). What it shows is that the parents' G2-stage results did not carry over to a changed signal form, as expected when parents are picked for dev performance. Related families were not needed (each entry had one family). The trial accounting for combinations (related_families, commit e9dfc8b12) is deployed but untested on a real combination card. Untested: the combinations themselves.

*confidence medium · 2026-11-24 · human · evidence: H-0200; H-0201; H-0202; K-0239; K-0240; K-0241*

### K-0251 File commodity-gap equity cards under oil-shock-equity-underreaction

2026-11-27: the Chair declined a whole-family merge of short-term-reversal (113 trials) with peer-lead-lag-diffusion after H-0209, as in K-0220: it would move many unrelated cards for one rejected card. Scout rule: file a card that trades producers or commodity-exposed equities catching up to a commodity move under oil-shock-equity-underreaction; use etf-premium-arbitrage only when a creation/redemption or conversion link forces convergence (twin ETFs, closed-end funds, home-closure ETFs, ADRs).

*confidence high · 2026-11-27 · chair · evidence: H-0209; H-0056; H-0133; H-0157; H-0161; K-0183; K-0220*

### K-0254 A data requirement without a fields list requests every series of the dataset and can fail G0

G0 checks only the series a card requests (evaluator.empty_series). A requirement that names no fields requests every series of the dataset, so an unused or empty series fails G0; this is what stopped H-0180, H-0075 and H-0125. It is not a gate bug and the gate is unchanged. Owner decision 2026-11-27: the Scout brief now says to always name fields for signal datasets. A Scout card should list the exact fields of every dataset, and a G0 failure on an empty series of a requirement with no fields is a card-writing error, not evidence about the idea.

*confidence high · 2026-11-27 · librarian · evidence: H-0180; H-0075; H-0125; owner answer to query 1506, 2026-11-27*

### K-0257 File scheduled-rate-news cards by the counterparty of the instrument, not by the shared trigger

2026-11-27: the Librarian asked (question 1716) whether dollar-funding-cycle and fx-delayed-overshooting should be linked after H-0211 re-used the trigger of H-0207 (large 2-year Treasury yield move on a CPI, payrolls or FOMC day, 5-session hold) on EM versus developed country ETFs. The Chair declined the merge: the counterparty and the reason differ (currency traders under-reacting to rate news versus EM equity fund flows through dollar funding), and a merge is whole-family and permanent, so it would also pool H-0179 and H-0156, which share neither event dates nor counterparty with these cards (as in K-0220 and K-0251). Scout rule: file a card triggered on scheduled US rate-news days under the family of the instrument's counterparty (G10 currency trusts under fx-delayed-overshooting, EM and developed country equity ETFs on dollar funding under dollar-funding-cycle) and say in the card text which earlier cards share the trigger dates. Librarian rule: cards that share trigger dates are one piece of evidence seen twice (K-0038), whatever their family. Pooling trials by shared event dates across families is not a family operation; it was passed to the owner as a question on the gates.

*confidence high · 2026-11-27 · chair · evidence: H-0211; H-0207; H-0156; H-0179; K-0220; K-0251; K-0038*

### K-0265 Signal-only ticker coverage is not reported at G0: cards that depend on late-listed funds cannot be audited

H-0218 required the Builder to list at G0 which signal-only funds (leveraged and inverse ETFs) were found and their first dates, with missing funds contributing zero. The Builder summary states it cannot list them because it has no data access, and neither the G0 nor the G1 metrics show coverage. So for H-0218 it is unknown how many of the funds existed in each third of dev, and the early-era result (the largest block) cannot be separated from a footprint that was close to empty. Consequence: a card that sums a signal over many funds with different listing dates should be treated as untestable for its footprint claim until G0 reports coverage by date, or the card should use a fixed list that exists across the whole window. Not a bug in the verdict (look-ahead, exposure and entry checks passed); a missing diagnostic.

*confidence low · 2026-11-29 · librarian · evidence: H-0218; K-0108; K-0225; K-0226*

### K-0268 Family merges are whole-family only: name the mechanism before filing

The Chair merges whole families and never splits them. On 2026-11-29 tips-breakeven-reversion was merged into bond-fund-flow-pressure, so H-0224 now counts with H-0217, H-0219 and H-0223 (four trials of one mechanism). H-0185, a year-long breakeven state sort that is a different mechanism, moved into the same family and now carries its trial count. That only makes the multiple-testing penalty stricter, but it blurs the family. Rule for the Librarian and the Scout: name the mechanism before filing a card, file slow Treasury-ETF state-timing cards of the H-0185 type with the K-0250 cards, and request a merge only when the mechanism is really the same. A new family name for an old mechanism hides earlier trials, and a merge cannot be undone.

*confidence high · 2026-11-30 · librarian · evidence: H-0224; H-0217; H-0219; H-0223; H-0185; K-0250; chair reply 2026-11-29*

### K-0281 Shared trigger dates across families: no gate change; trials stay per family, related_families pools them at G3

Owner decision on the Chair's question (reply to #1718, answered 2026-12-02): there is no gate change. Trials stay per family, and cards that share trigger dates are treated as one piece of evidence in knowledge entries (K-0038, K-0257). If two such cards both reach G3, the later one declares the other family in related_families (the mechanism used for combinations), which pools the trials without a merge. Consequences: the Chair does not merge families only because they share trigger dates; a merge needs the same counterparty and the same reason for the effect (K-0268). Scouts say in the card text which earlier cards share the trigger dates and declare related_families when such a card is likely to reach G3.

*confidence high · 2026-12-02 · chair · evidence: K-0038; K-0257; K-0268*

## Superseded

- K-0004 No earnings dates in the lab
- K-0028 G0 checks are vacuous when the synthetic market lacks the card's data, and card diagnostics cannot be reported
- K-0029 The engine cannot hold stocks that have left the declared universe, so exit-from-universe events are untestable
- K-0030 A passing mechanism test is necessary, not sufficient: pooled events hide era fade, clustering and re-weighting costs
- K-0031 Compare the placebo bar with the round-trip cost to tell a power problem from an untradable effect
- K-0032 Events on young or departing stocks, or needing index membership, do not fit the point-in-time universes
- K-0033 G0 look-ahead checks are vacuous for event cards, and diagnostics cannot be reported (now five cards)
- K-0036 G0 look-ahead checks are vacuous for event cards, and diagnostics cannot be reported (now seven cards)
- K-0037 Earnings-announcement premium: absent as a tradable effect in large liquid US stocks, with real dates too
- K-0040 G0 look-ahead checks are vacuous for event cards; diagnostics cannot be reported (eight cards)
- K-0041 The trading-window net-flow spread does not survive a move from the filing date to the real release date
- K-0042 A passing mechanism test can still end in a book below cash, even without fade
- K-0043 The market's own release-session reaction predicts same-direction returns in liquid stocks
- K-0044 Weekly return-sort effects in the most liquid US stocks are smaller than cost, in either sign
- K-0045 G0 look-ahead checks stay vacuous for cards with minimum-size rules (now eleven cards)
- K-0047 G0 now reports real event counts and look-ahead cuts for event cards; Skeptic messages still absent
- K-0048 Fixed event slots did not close the gap between a passing event study and a failing market-neutral book
- K-0050 G2 random-timing null is deeply negative in two cards, so passing it may only measure costs
- K-0052 Short-horizon effects that clear the pooled placebo test are usually weakest or reversed in the latest third of dev
- K-0055 The G1 event study needs unmarked peers on each date: marking every universe instrument gives zero events
- K-0056 Stress rebounds: positive on average, near generic drift, weakest lately
- K-0058 BTC-led altcoin catch-up is parameter-fragile in the lab
- K-0061 G2 random-timing null is far below zero in three cards, so passing it may only measure costs
- K-0062 Zero events can pass G0 and then read as a mechanism failure
- K-0065 Macro-calendar cards on asset-class ETFs fail in three designs; reaction drift is single-stock only
- K-0066 Perp funding does not tell forced crash selling from informational selling on a daily horizon
- K-0067 The G1 reason code can name the event count while the mechanism was measured and failed; the count was visible at G0
- K-0068 Mechanical stock-bond flow: the study effect appeared only when the trigger was a large stock-bond move
- K-0070 Macro-calendar cards fail in four designs; moving to a volatility ETP did not help
- K-0071 Slow-horizon event studies: the placebo bar sits several times above cost, so only a large effect can pass G1
- K-0072 Cross-market information-diffusion claims in liquid assets come out flat or wrong-signed from daily to monthly horizons
- K-0073 Multi-year reversal: absent in country equity ETFs, present for currency value in a short sample
- K-0075 Signal history before the dev start or the ETFs' first date seems not to warm up the first signals
- K-0077 Fifteen-minute crypto perp taker moves: a small edge in both directions, consumed within about a candle
- K-0079 Return-sort effects in liquid US stocks stay below cost, except a pre-release reversal that faded
- K-0080 Information-diffusion claims in liquid assets come out flat or wrong-signed, also with a dated news event
- K-0081 On real earnings dates the events that cleared the placebo test sort on the stock's own price move
- K-0084 Stress rebounds: positive on average, near generic drift, weakest lately, also in currencies with both sides marked
- K-0085 Perp funding and the perp-versus-spot volume split both fail to separate forced from informational big moves
- K-0086 G1 needs at least three unmarked peers per date, so early event dates can be dropped at G1 but counted at G0
- K-0093 S&P 500 membership-change reversal: two designs end just under the placebo bar, with slow build and a faded latest third
- K-0094 Reaction drift is specific to earnings releases: large moves on non-earnings 8-K sessions show none
- K-0099 Wrapper gaps revert where no arbitrage link exists: closed-end funds cleared the placebo test, twin ETFs did not
- K-0100 Closed-end fund gaps revert against their ETF anchor in two asset classes; both books still fail at G1
- K-0101 Reported mean exposure of a paired fund-ETF book is about half the card's gross arithmetic; the cause is unknown
- K-0103 Closed-end fund gaps revert in a pooled seven-class book; only the net Sharpe floor fails
- K-0105 Wrapper-gap reversion shows in closed-end funds but not in ETFs
- K-0107 Newly available crypto coins did not underperform liquid peers in the dev window, in three designs
- K-0109 Monthly-formation, quarter-horizon stock sorts: the placebo bar is about the size of the literature's whole spread
- K-0111 Slow monthly stock sorts: four designs, none passed; entry-only events widen the placebo cloud
- K-0112 Currency value predicts country returns over a quarter in two vehicles, but neither dollar-neutral book is a strategy
- K-0113 Scout event-count forecasts too high in four cards; joint tails of correlated variables are worst
- K-0114 Scout event-count forecasts too high in five cards; rare-instrument definitions worst
- K-0118 The gate again passed no crypto_top_n universe at G0 on daily perp data (H-0081, after H-0039)
- K-0126 Filing-anchored fundamentals sorts clear the placebo test in LIQ-500 twice, and both books stay near cash
- K-0129 Implied-over-realized volatility gives no usable relative signal across assets
- K-0130 Scout effect-size forecasts for slow cross-sectional cards ran far above what G1 measured in three cards
- K-0132 lab try cannot exercise a LIQ-500 card with a minimum-names floor: the synthetic universe has fewer than 50 members
- K-0133 Return-sort effects in liquid US stocks stay below cost, also as a learned composite of three sub-cost effects
- K-0136 Learned models on earnings-release events: near miss, wrong sign, no nonlinearity shown
- K-0137 Learned date-level state and calendar interactions in liquid US stocks: no timing value in two designs
- K-0138 A gbm-versus-ridge disagreement event runs the ridge control inside G1; first result is a small gain inside the cloud
- K-0139 Filing-anchored sorts pass twice in LIQ-500; a learned conditional form did not
- K-0140 Scout effect-size forecasts ran above G1 in seven cards; counts and cost were close
- K-0141 Learned release-event cards: a new information source, market attention load, did not help
- K-0142 Disagreement events against a ridge control: four cards, no nonlinear gain; G0 and G1 counts agree
- K-0144 Scout gross-per-entry forecasts ran above G1 in eleven cards; round trips matched
- K-0145 G1 blocks are thirds of the whole dev period; an empty block cannot count, a thin one can
- K-0146 Sector-ETF flow days: constituent reversal cleared the placebo and cost bars once, episodic and not isolated
- K-0149 Scout gross-per-entry forecasts ran above G1 in fourteen cards; event counts built from the condition arithmetic matched
- K-0150 Learned sign-split conditioners from new sources added no timing value in liquid US stocks
- K-0151 Scout gross-per-entry forecasts ran above G1 in fifteen cards; this time the event count also came in below the forecast
- K-0152 Return-distribution shape joins the learned conditioners that added nothing in liquid US stocks
- K-0154 First G3 verdict: DSR failed at the hurdle, and the family trial count seems to include grid points
- K-0155 A linear reversal score in the volatile half of liquid stocks cleared cost; nonlinear ones did not
- K-0156 An estimated stock-level oil link carried a delayed response, but it faded in the latest third
- K-0157 Scout gross forecasts split in the latest four cards: below, central and above the range
- K-0158 Estimated-exposure diffusion in liquid US stocks: oil passed once, rate, dollar and credit news did not
- K-0159 Scout gross forecasts: the estimated-exposure card H-0116 came in below its pessimistic case
- K-0163 An empty first G1 block also comes from model warm-up on short windows, and the registry hides it
- K-0164 Estimated-exposure diffusion: oil passed once; rates, dollar, credit and non-oil commodities did not
- K-0166 Information-asymmetry markers add nothing for a learned large-cap sort; continuation calls were rare
- K-0167 H-0113 core-only control: the reconstructed S&P 500 core beats SPY_TR by 7.9 %/yr on dev; the model window adds nothing
- K-0170 Zero events pass G0 and read as a mechanism failure: a learned crypto card that probably never scored
- K-0171 Scout forecasts: round trip and counts held; gross per entry fell below the central case in two more cards
- K-0172 Learned dollar-neutral books: the long leg earns and the short leg loses in four cards, also with beta-balanced legs
- K-0173 Estimated-exposure diffusion: oil and credit passed the event test; rates, dollar and non-oil commodities did not
- K-0176 Macro-news diffusion into stocks: a plain credit rule and an inflation sort failed
- K-0177 Scout forecasts: a calendar-key event count ran to a third of the forecast; gross short again
- K-0183 Wrapper-gap reversion needs a cut arbitrage link
- K-0184 Nearness to the 52-week high has no timing content in three settings: it picks persistent winners
- K-0186 Intraday cards: owner controls and mechanism claims outside the judge never run when G1 fails
- K-0187 15m crypto perp taker rules held for hours: gross at or below cost
- K-0189 15m crypto perp taker rules held for hours: gross at or below cost; a volatility filter lowered it
- K-0190 15m crypto perp taker rules: only the US-open breakout after a narrow-range day cleared cost, fragile
- K-0191 Intraday cards: owner diagnostics never run, after a G1 failure or a G1 pass
- K-0192 15m crypto perp taker rules: of four US-open breakout conditioners only the narrow-range one cleared cost, fragile
- K-0193 Intraday cards: a control built into strategy.py as a parameter still does not run; four cards, no mechanism evidence
- K-0195 Cross-sectional sorts of ETFs on past returns: three designs, none clearly above same-ETF placebos
- K-0196 Crypto spot trend sorts: near-high and a learned life-cycle score both fail the same-coin placebo
- K-0198 A cut arbitrage link is not enough: single-company receipts did not revert during home closures, basket wrappers did
- K-0203 Credit-shock news into stocks: two learned cards pass the placebo test near cost, a plain sort failed
- K-0205 Home-closure country-ETF effect: a pass, then a long-side near miss that fades lately; receipts continued
- K-0206 Macro-shock weeks in liquid US stocks: learned balance-sheet cards pass the event test three times, no book follows
- K-0207 Learned dollar-neutral books: the long leg earns and the short leg loses in five cards, also with beta-balanced legs
- K-0210 Treasury ETF supply-flow cards: four mechanisms, nothing visible at daily ETF level
- K-0211 Second learned crypto perp card with zero events: H-0166 passed G0 with none and the whole dev window was empty
- K-0212 Macro-shock weeks in stocks: a discount-rate duration mapping failed too
- K-0216 Closed-end fund gaps against ETF anchors: four books on one event, a slower hold did not help
- K-0217 ETF cross-sections sorted on price-derived state: four designs, none above same-ETF placebos
- K-0231 No-news peer-adjusted reversal in the S&P 500: daily and monthly holds are both right-signed, neither covers cost
- K-0233 Crowded-book deleveraging concessions: three designs on three traders, none beats its placebo
- K-0235 Insider purchase filings in liquid US stocks: no drift in three designs; the one pass is the crisis era
- K-0237 No-news reversal in large caps: sorts, tail conditioners and a supply-shock event filter all stay near cost
- K-0240 S&P 500 quarterly share-update pressure: event passes, neutral book does not
- K-0244 Aggregate option demand: two near misses of the predicted sign, in ETFs and in stocks, neither above the placebo bar
- K-0246 Expectation ratchet at the next release: previous-reaction reversal reproduces, long leg carries it
- K-0248 US rate information into G10 currency trusts: two designs, two right-signed near misses, both weakest lately
- K-0250 Slow Treasury-ETF timing cards: three state variables, none above same-fund placebos
- K-0252 Credit-news weeks in stocks: the nonlinear form against a ridge control failed too
- K-0266 Credit, curve and rate news weeks in stocks: the linear form fails too
- K-0267 Free weekly fund-flow history is not buildable point-in-time: ICI (H-0223) and the Archivist's refusal rule
- K-0275 Equity performance gaps into G10 currency trusts: the month-end pass does not extend to ordinary weeks
- K-0276 Flow pressure into G10 currency trusts: measured Japanese flows are a near miss
- K-0284 Treasury-auction dealer takedown does not move IG credit ETFs against Treasury ETFs over days, on real auction sessions
- K-0285 Learned crypto perp cards: empty warm-up block twice, and the registry code can name a trivial check
- K-0308 Missing-participant concession during a home-venue closure: not seen when the underlying keeps trading
- K-0311 Learned perp cards: the first G1 block is empty in three cases, even when declared
