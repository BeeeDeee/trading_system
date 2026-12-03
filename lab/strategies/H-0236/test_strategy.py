import numpy as np
import pytest

from strategy import target_weights, PARAMS, cohorts, BTC

FEAT = "binance_1h_features"


class View:
    """Minimal stand-in for DataView with the fields the strategy reads."""

    def __init__(self, dates, instruments, series, listed, tradable, universe=None, dollar_volume=None):
        self.dates = dates
        self.instruments = tuple(instruments)
        self.series = series
        self.listed = listed
        self.tradable = tradable
        self.universe = universe
        self.dollar_volume = dollar_volume

    def col(self, name):
        return self.instruments.index(name)


def make(T=260, n_alt=20, seed=1, vshare_us=None, betas=None, drop_key=(), universe=True):
    rng = np.random.default_rng(seed)
    dates = np.arange(T).astype("datetime64[D]")          # day 0 = 1970-01-01, a Thursday
    alts = ["A%02dUSDT.P" % i for i in range(n_alt)]
    inst = [BTC] + alts
    N = len(inst)
    series = {}
    b = {f: rng.normal(0, 0.02, T) for f in ("ret_asia", "ret_europe", "ret_us")}
    for f in b:
        series[FEAT + ".BTCUSDT." + f] = b[f]
    series[FEAT + ".BTCUSDT.vshare_us"] = np.full(T, 0.3)
    if betas is None:
        betas = np.linspace(0.5, 1.5, n_alt)
    if vshare_us is None:
        vshare_us = np.where(np.arange(n_alt) % 2 == 0, 0.45, 0.2)
    for i, a in enumerate(alts):
        if a in drop_key:
            continue
        p = a[:-2]
        for f in b:
            series[FEAT + "." + p + "." + f] = betas[i] * b[f] + rng.normal(0, 0.01, T)
        series[FEAT + "." + p + ".vshare_us"] = np.full(T, vshare_us[i]) + rng.normal(0, 0.01, T)
    listed = np.ones((T, N), bool)
    tradable = np.ones((T, N), bool)
    uni = np.ones((T, N), bool) if universe else None
    dv = np.tile(np.arange(N, 0, -1, dtype=float), (T, 1)) * 1e6
    return View(dates, inst, series, listed, tradable, uni, dv)


def sundays(v):
    d = v.dates.astype(np.int64)
    return np.flatnonzero((d + 3) % 7 == 6)


def reference(v, params, t):
    """Brute-force loop implementation of the card for one formation row t."""
    L = int(params["lookback_days"])
    bk = FEAT + ".BTCUSDT."
    ba, be, bu = (v.series[bk + f] for f in ("ret_asia", "ret_europe", "ret_us"))
    scoresD, scoresT, cols, betas = [], [], [], []
    for j, name in enumerate(v.instruments):
        if name == BTC:
            continue
        p = name[:-2]
        if FEAT + "." + p + ".ret_asia" not in v.series:
            continue
        ra, re, ru, vs = (v.series[FEAT + "." + p + "." + f] for f in ("ret_asia", "ret_europe", "ret_us", "vshare_us"))
        lo = max(0, t - 89)
        x = (ba + be + bu)[lo:t + 1]
        y = (ra + re + ru)[lo:t + 1]
        if len(x) < 60:
            continue
        beta = np.clip(np.polyfit(x, y, 1)[0], 0, 3)
        h = vs[lo:t + 1].mean()
        lo2 = max(0, t - L + 1)
        non = sum((ra[d] + re[d]) - beta * (ba[d] + be[d]) for d in range(lo2, t + 1))
        us = sum(ru[d] - beta * bu[d] for d in range(lo2, t + 1))
        Dv, Tv = (us, non) if h >= 1 / 3 else (non, us)
        scoresD.append(Dv)
        scoresT.append(Tv)
        cols.append(j)
        betas.append(beta)
    D, Tt = np.array(scoresD), np.array(scoresT)
    z = lambda a: np.clip((a - a.mean()) / a.std(), -3, 3)
    s = z(D) - z(Tt)
    k = max(3, int(np.floor(params["leg_frac"] * len(cols) + 1e-9)))
    order = np.argsort(-s, kind="stable")
    cols = np.array(cols)
    return set(cols[order[:k]]), set(cols[order[::-1][:k]]), dict(zip(cols, betas))


def test_formation_only_on_sundays_after_warmup():
    v = make()
    rows = [c[0] for c in cohorts(v, PARAMS)]
    su = sundays(v)
    assert set(rows) <= set(su)
    # 60 valid days needed for beta: first cohort is the first Sunday at row >= 59
    assert rows[0] == su[su >= 59][0]
    assert rows == list(su[su >= 59])


def test_matches_reference_legs_and_beta():
    v = make()
    for params in (PARAMS, {"leg_frac": 0.1, "lookback_days": 14}, {"leg_frac": 0.3, "lookback_days": 56}):
        for t, longs, shorts, beta in cohorts(v, params)[:6]:
            rl, rs, rb = reference(v, params, t)
            assert set(longs) == rl
            assert set(shorts) == rs
            for j, bj in rb.items():
                assert beta[j] == pytest.approx(bj, rel=1e-6, abs=1e-9)


def test_leg_sizes():
    v = make(n_alt=20)
    for lf, k in ((0.1, 3), (0.2, 4), (0.3, 6)):
        c = cohorts(v, {"leg_frac": lf, "lookback_days": 28})
        assert all(len(l) == k and len(s) == k for _, l, s, _ in c)
        assert all(not (set(l) & set(s)) for _, l, s, _ in c)


def test_beta_clipped():
    betas = np.linspace(0.5, 1.5, 20)
    betas[0] = 4.0
    v = make(betas=betas)
    t, _, _, beta = cohorts(v, PARAMS)[0]
    assert beta[v.col("A00USDT.P")] == pytest.approx(3.0)
    assert beta[v.col("A01USDT.P")] == pytest.approx(betas[1], abs=0.05)


def test_cohort_weights_hedged_gross_and_hold():
    v = make()
    W = target_weights(v, PARAMS)
    c = cohorts(v, PARAMS)
    jb = v.col(BTC)
    t0 = c[0][0]
    assert np.all(W[:t0] == 0)
    # first cohort alone on rows t0 .. t0+6
    w = W[t0]
    assert np.abs(w).sum() == pytest.approx(0.25)
    beta = c[0][3]
    alts = np.arange(len(v.instruments)) != jb
    assert np.sum(w[alts] * beta[alts]) + w[jb] == pytest.approx(0.0, abs=1e-12)
    assert w[w > 0][np.arange(len(w))[w > 0] != jb].sum() == pytest.approx(-w[alts][w[alts] < 0].sum())
    assert np.all(w[list(c[0][1])] > 0) and np.all(w[list(c[0][2])] < 0)
    # 4 overlapping cohorts at most, gross <= 1
    g = np.abs(W).sum(axis=1)
    assert np.all(g <= 1 + 1e-12)
    # held 28 days: rebuild W from cohorts and compare
    R = np.zeros_like(W)
    for t, longs, shorts, b in c:
        x = np.zeros(len(v.instruments))
        x[longs] = 1 / len(longs)
        x[shorts] = -1 / len(shorts)
        x[jb] = -(x * np.where(np.isfinite(b), b, 0)).sum()
        x *= 0.25 / np.abs(x).sum()
        R[t:t + 28] += x
    assert np.allclose(W, R)
    # cohort t0 expires at row t0+28 (28 days held)
    assert np.allclose(W[t0 + 28], R[t0 + 28]) and len([x for x in c if t0 <= x[0] <= t0 + 21]) == 4


def test_delisted_coin_closed_for_rest_of_hold():
    v = make()
    t, longs, _, _ = cohorts(v, PARAMS)[0]
    j = longs[0]
    v.listed[t + 5:t + 8, j] = False      # off for three days (incl. the next Sunday t+7), then back
    v.tradable[t + 5:t + 8, j] = False
    W = target_weights(v, PARAMS)
    base = target_weights(make(), PARAMS)
    assert W[t + 4, j] == pytest.approx(base[t + 4, j]) and W[t + 4, j] > 0
    # closed from t+5; cohort t stays closed after relisting, cohort t+7 cannot pick it (not traded on t+7)
    assert np.all(W[t + 5:t + 14, j] == 0)
    # the rest of the cohort is unchanged (no replacement, no re-hedge)
    others = np.arange(len(v.instruments)) != j
    assert np.allclose(W[t + 5:t + 7][:, others], base[t + 5:t + 7][:, others])


def test_universe_exit_closes_position():
    v = make()
    t, longs, _, _ = cohorts(v, PARAMS)[0]
    j = longs[0]
    v.universe[t + 3:, j] = False
    W = target_weights(v, PARAMS)
    assert np.all(W[t + 3:, j] == 0)
    assert W[t, j] > 0


def test_missing_key_ineligible_and_btc_never_in_leg():
    v = make(drop_key=("A05USDT.P",))
    jb = v.col(BTC)
    j5 = v.col("A05USDT.P")
    for _, l, s, _ in cohorts(v, PARAMS):
        assert jb not in l and jb not in s
        assert j5 not in l and j5 not in s


def test_too_few_eligible_no_cohort():
    v = make(n_alt=14)
    assert cohorts(v, PARAMS) == []
    assert np.all(target_weights(v, PARAMS) == 0)
    v = make(n_alt=15)
    assert len(cohorts(v, PARAMS)) > 0


def test_missing_btc_series_raises():
    v = make()
    del v.series[FEAT + ".BTCUSDT.ret_us"]
    with pytest.raises(KeyError):
        target_weights(v, PARAMS)


def test_lookback_coverage():
    # 20 eligible alts at leg_frac 0.2 -> 4 per leg; 19 eligible -> floor(3.8) = 3 per leg
    key = FEAT + ".A03USDT.ret_us"
    t = cohorts(make(), PARAMS)[3][0]
    v = make()
    s = v.series[key].copy()
    s[t - 5:t + 1] = np.nan          # 6 of 28 missing -> 22 < ceil(22.4) = 23 required: ineligible
    v.series[key] = s
    leg = {r: len(l) for r, l, _, _ in cohorts(v, PARAMS)}
    assert leg[t] == 3
    v2 = make()
    s = v2.series[key].copy()
    s[t - 4:t + 1] = np.nan          # 5 missing -> 23 valid: still eligible
    v2.series[key] = s
    leg2 = {r: len(l) for r, l, _, _ in cohorts(v2, PARAMS)}
    assert leg2[t] == 4


def test_deep_thin_assignment():
    # one coin whose residual is all in the US session; deep if h >= 1/3 -> high score, thin otherwise -> low score
    for vs, expect in ((0.5, "long"), (0.2, "short")):
        v = make(vshare_us=np.full(20, 0.4))
        p = FEAT + ".A07USDT."
        bta = v.series[FEAT + ".BTCUSDT.ret_us"]
        v.series[p + "vshare_us"] = np.full(len(v.dates), vs)
        v.series[p + "ret_us"] = 1.0 * bta + 0.03
        v.series[p + "ret_asia"] = 1.0 * v.series[FEAT + ".BTCUSDT.ret_asia"]
        v.series[p + "ret_europe"] = 1.0 * v.series[FEAT + ".BTCUSDT.ret_europe"]
        j = v.col("A07USDT.P")
        t, l, s, _ = cohorts(v, PARAMS)[2]
        assert (j in l) if expect == "long" else (j in s)


def test_params_change_output():
    v = make()
    base = target_weights(v, PARAMS)
    assert not np.allclose(base, target_weights(v, dict(PARAMS, leg_frac=0.3)))
    assert not np.allclose(base, target_weights(v, dict(PARAMS, lookback_days=14)))


def test_point_in_time_truncation():
    v = make()
    W = target_weights(v, PARAMS)
    for cut in (70, 120, 200):
        s = {k: x[:cut] for k, x in v.series.items()}
        u = View(v.dates[:cut], v.instruments, s, v.listed[:cut], v.tradable[:cut], v.universe[:cut],
                 v.dollar_volume[:cut])
        assert np.array_equal(target_weights(u, PARAMS), W[:cut])


def test_fallback_universe_top30():
    v = make(n_alt=40, universe=False)
    jb = v.col(BTC)
    # dollar volume decreasing in column order: top 30 = BTC + A00..A28
    for _, l, s, _ in cohorts(v, PARAMS):
        assert max(np.r_[l, s]) <= 29
    W = target_weights(v, PARAMS)
    assert np.all(W[:, 30:] == 0)
    assert np.any(W[:, jb] != 0)

