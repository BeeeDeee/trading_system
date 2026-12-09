from dataclasses import dataclass, field

import numpy as np
import pytest

from strategy import target_weights, PARAMS, pinned_fires

PIN = (0.001, -0.001, 0.0005)


@dataclass
class View:
    dates: np.ndarray
    instruments: tuple
    ret_co: np.ndarray
    ret_oc: np.ndarray
    close: np.ndarray
    listed: np.ndarray
    tradable: np.ndarray
    delisting: np.ndarray
    universe: np.ndarray
    extras: dict = field(default_factory=dict)

    def col(self, name):
        return self.instruments.index(name)


def make_view(T=200, N=3):
    base = np.where(np.arange(T) % 2 == 0, 0.01, -0.01)
    ret_oc = np.repeat(base[:, None], N, axis=1).astype(np.float64)
    return View(
        dates=np.arange(T).astype("datetime64[D]"),
        instruments=tuple("E%d" % (i + 1) for i in range(N)),
        ret_co=np.zeros((T, N)),
        ret_oc=ret_oc,
        close=np.full((T, N), 10.0),
        listed=np.ones((T, N), dtype=bool),
        tradable=np.ones((T, N), dtype=bool),
        delisting=np.zeros((T, N), dtype=bool),
        universe=np.ones((T, N), dtype=bool),
        extras={"ea_reaction_day": np.full((T, N), np.nan, dtype=np.float32)},
    )


def jump(v, j, t, size=0.20, post=PIN):
    v.ret_oc[t, j] = size
    for k, x in enumerate(post):
        v.ret_oc[t + 1 + k, j] = x


def p(**kw):
    out = dict(PARAMS)
    out.update(kw)
    return out


def test_basic_entry_and_max_hold_exit():
    v = make_view()
    jump(v, 0, 80)
    W = target_weights(v, p(max_hold_days=10))
    assert np.isnan(W[:83]).all()
    assert W[83].tolist() == [0.10, 0.0, 0.0]
    assert np.isnan(W[84:93]).all()
    assert W[93].tolist() == [0.0, 0.0, 0.0]
    assert np.isnan(W[94:]).all()


def test_max_hold_param_moves_exit():
    v = make_view()
    jump(v, 0, 80)
    W = target_weights(v, p(max_hold_days=20))
    assert np.isnan(W[93]).all()
    assert W[103].tolist() == [0.0, 0.0, 0.0]


def test_jump_min_param():
    v = make_view()
    jump(v, 0, 80, size=0.12)
    assert not pinned_fires(v, p(jump_min=0.15)).any()
    f = pinned_fires(v, p(jump_min=0.10))
    assert f[83, 0] and f.sum() == 1


def test_compounded_jump_uses_overnight_and_intraday():
    v = make_view()
    jump(v, 0, 80, size=0.08)
    v.ret_co[80, 0] = 0.08           # (1.08 * 1.08) - 1 = 0.1664 >= 0.15
    assert pinned_fires(v, PARAMS)[83, 0]


def test_earnings_flag_excludes_only_inside_window():
    v = make_view()
    jump(v, 0, 80)
    jump(v, 1, 80)
    jump(v, 2, 80)
    v.extras["ea_reaction_day"][82, 0] = 1.0   # inside t-1..t+3: excluded
    v.extras["ea_reaction_day"][79, 1] = 1.0   # t-1: excluded
    v.extras["ea_reaction_day"][78, 2] = 1.0   # t-2: outside, fires
    v.extras["ea_reaction_day"][80:84, 2] = 0.0
    f = pinned_fires(v, PARAMS)
    assert f.sum() == 1 and f[83, 2]


def test_not_pinned_or_outside_band():
    v = make_view()
    jump(v, 0, 80, post=(0.01, -0.01, 0.01))      # s_post too high
    jump(v, 1, 80, post=(0.007, 0.007, 0.007))    # flat vol but cum 2.1 % > 2 %
    jump(v, 2, 80, post=(0.006, 0.006, 0.006))    # cum 1.8 %, zero vol: fires
    f = pinned_fires(v, PARAMS)
    assert f.sum() == 1 and f[83, 2]


def test_universe_and_tradable_conditions():
    v = make_view()
    jump(v, 0, 80)
    jump(v, 1, 80)
    jump(v, 2, 80)
    v.universe[80, 0] = False      # not a member on the jump day
    v.tradable[83, 1] = False      # not tradable on t+3
    v.universe[81, 2] = False      # membership on t+1 is not required
    f = pinned_fires(v, PARAMS)
    assert f.sum() == 1 and f[83, 2]


def test_missing_returns():
    v = make_view()
    jump(v, 0, 80)
    jump(v, 1, 80)
    jump(v, 2, 80)
    v.listed[20:40, 0] = False     # 63 - 20 = 43 valid pre values < 50
    v.close[82, 1] = np.nan        # missing return on t+2
    v.listed[20:30, 2] = False     # 53 valid pre values: fires
    f = pinned_fires(v, PARAMS)
    assert f.sum() == 1 and f[83, 2]


def test_short_history_and_end_of_view():
    v = make_view()
    jump(v, 0, 50)                 # pre window incomplete
    f = pinned_fires(v, PARAMS)
    assert not f.any()
    v = make_view(T=83)
    jump(v, 0, 80, post=(0.001, -0.001))
    assert not pinned_fires(v, PARAMS).any()      # t+3 not yet seen


def test_refractory():
    v = make_view(T=400)
    jump(v, 0, 80)
    jump(v, 0, 150)                # fire at 153, 70 sessions after 83: ignored
    jump(v, 0, 340)                # fire at 343, 260 sessions after 83: fires
    f = pinned_fires(v, PARAMS)
    assert f[:, 0].nonzero()[0].tolist() == [83, 343]


def test_break_move_exit():
    v = make_view()
    jump(v, 0, 80)
    v.ret_oc[90, 0] = -0.12
    W = target_weights(v, PARAMS)
    assert W[83, 0] == 0.10
    assert np.isnan(W[84:90]).all()
    assert W[90].tolist() == [0.0, 0.0, 0.0]


def test_universe_exit_and_delisting_exit():
    v = make_view()
    jump(v, 0, 80)
    jump(v, 1, 80)
    v.universe[88, 0] = False
    v.delisting[95, 1] = True
    v.listed[96:, 1] = False
    W = target_weights(v, PARAMS)
    assert W[83].tolist() == [0.10, 0.10, 0.0]
    assert W[88].tolist() == [0.0, 0.10, 0.0]
    assert W[95].tolist() == [0.0, 0.0, 0.0]
    assert np.isnan(W[96:]).all()


def test_equal_weights_above_ten_positions():
    v = make_view(N=12)
    for j in range(12):
        jump(v, j, 80)
    v.ret_oc[90, 5] = 0.15         # one breaks
    W = target_weights(v, PARAMS)
    assert np.allclose(W[83], 1.0 / 12)
    assert abs(W[83].sum() - 1.0) < 1e-12
    assert W[90, 5] == 0.0
    assert np.allclose(np.delete(W[90], 5), 1.0 / 11)
    assert np.nansum(np.abs(W), axis=1).max() <= 1.0 + 1e-12
    assert np.nanmin(W) >= 0.0


def test_reweight_on_staggered_entry():
    v = make_view()
    jump(v, 0, 80)
    jump(v, 1, 100)
    W = target_weights(v, PARAMS)
    assert W[103].tolist() == [0.10, 0.10, 0.0]
    assert np.isnan(W[84:103]).all()


def test_point_in_time_truncation():
    v = make_view(N=3)
    jump(v, 0, 80)
    jump(v, 1, 100)
    v.ret_oc[110, 0] = 0.2
    W = target_weights(v, p(max_hold_days=30))
    for cut in (82, 83, 90, 105, 111, 150):
        n = cut + 1
        tv = View(
            dates=v.dates[:n].copy(), instruments=v.instruments, ret_co=v.ret_co[:n].copy(),
            ret_oc=v.ret_oc[:n].copy(), close=v.close[:n].copy(), listed=v.listed[:n].copy(),
            tradable=v.tradable[:n].copy(), delisting=v.delisting[:n].copy(),
            universe=v.universe[:n].copy(),
            extras={"ea_reaction_day": v.extras["ea_reaction_day"][:n].copy()},
        )
        Wt = target_weights(tv, p(max_hold_days=30))
        assert np.array_equal(Wt, W[:cut + 1], equal_nan=True)


def test_missing_inputs_raise():
    v = make_view()
    v.universe = None
    with pytest.raises(ValueError):
        target_weights(v, PARAMS)
    v = make_view()
    v.extras = {}
    with pytest.raises(KeyError):
        target_weights(v, PARAMS)
