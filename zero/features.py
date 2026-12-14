"""Each row is issued at t and targets d, with t < d <= t+16."""

import numpy as np
import pandas as pd
from pathlib import Path
from reference import EXTRA

DEV = ["2016-08-15", "2017-04-15", "2017-06-14", "2017-07-14"]
R = "2017-07-30"
TEST = "2017-08-15"
ALL = DEV + [R] + EXTRA + [TEST]
C = Path("zero/cache")
C.mkdir(exist_ok=True)
D = Path("data")


def load():
    dates = pd.date_range("2013-01-01", "2017-08-31")
    tr = pd.read_csv(
        D / "train.csv",
        dtype={
            "family": "category",
            "sales": "float32",
            "store_nbr": "int16",
            "onpromotion": "int16",
        },
        parse_dates=["date"],
    )
    te = pd.read_csv(D / "test.csv", parse_dates=["date"])
    panel = pd.concat([tr, te], ignore_index=True).set_index(
        ["date", "store_nbr", "family"]
    )

    def cube(col):
        return (
            panel[col]
            .unstack([1, 2])
            .reindex(index=dates, columns=pd.MultiIndex.from_product([range(1, 55), f]))
            .to_numpy(dtype="f")
            .reshape(-1, 54, 33)
        )

    f = np.sort(te.family.unique())
    stores = pd.read_csv(D / "stores.csv").sort_values("store_nbr")
    tx = (
        pd.read_csv(D / "transactions.csv", parse_dates=["date"])
        .pivot(index="date", columns="store_nbr", values="transactions")
        .reindex(dates)
    )
    holiday = np.zeros((len(dates), 54, 1), "f")
    for r in pd.read_csv(D / "holidays_events.csv").itertuples():
        if (
            r.transferred
            or r.type in ["Event", "Work Day"]
            or pd.Timestamp(r.date) not in dates
        ):
            continue
        use = (
            (r.locale == "National")
            | (stores.city == r.locale_name)
            | (stores.state == r.locale_name)
        )
        holiday[dates.get_loc(r.date), use, 0] = 1
    y = cube("sales")
    p = np.nan_to_num(cube("onpromotion"))
    assert np.isnan(y[-16:]).all() and np.isfinite(y).sum() == 3000888
    np.savez(
        C / "panel.npz",
        z=np.log1p(y),
        p=p,
        tx=np.log1p(tx.to_numpy(dtype="f")),
        hol=holiday,
        fam=np.asarray(f, dtype=str),
        dates=dates.values,
        cluster=stores.cluster.values,
        kind=pd.Categorical(stores.type).codes,
        city=pd.Categorical(stores.city).codes,
        ids=cube("id")[-16:].astype(int),
    )


def init():
    global Z, P, A, T, H, DATES, K, G, CITY, FAM, IDS
    if not (C / "panel.npz").exists():
        load()
    v = np.load(C / "panel.npz")
    Z, P, T, H, K, G, CITY, FAM, IDS = (
        v[k] for k in ("z", "p", "tx", "hol", "kind", "cluster", "city", "fam", "ids")
    )
    DATES = pd.DatetimeIndex(v["dates"])
    A = P.sum(axis=2, keepdims=True)


def ix(day):
    return DATES.get_loc(day)


def actual(day):
    t = ix(day)
    return Z[t + 1 : t + 17]


def state(t, d):
    # Rule uses store-wide promotion counts only, with neighborhood clipped to the public plan.
    none = A[d] == 0

    consecutive = (A[d - 1] == 0) | ((A[min(d + 1, t + 16)] == 0) & (d < t + 16))
    rest = (A[d] > 0).mean()
    return np.where(none & consecutive & (rest > 0.5), 0.0, 1.0)


def graph(t, d):
    # Dynamic peer graph for each family, using historical log-level, city and annual response.
    r = Z[t - 6 : t + 1]
    l = Z[t - 55 : t - 6]
    base = np.nanmean(l, axis=0)
    recent = np.nanmean(r, axis=0) - base
    seas = np.nanmean(Z[d - 378 : d - 349], axis=0) - np.nanmean(
        Z[d - 434 : d - 378], axis=0
    )

    def diff(x):
        return np.abs(x[:, None, :] - x[None, :, :])

    dist = (
        0.9 * diff(base)
        + 1.25 * diff(seas)
        + 0.9 * (K[:, None] != K[None, :])[:, :, None]
        + 0.65 * (CITY[:, None] != CITY[None, :])[:, :, None]
    )
    w = np.exp(-dist)
    w[np.arange(54), np.arange(54)] = 0
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-10)

    def agg(x):
        return (w * x[None, :, :]).sum(1)

    return (
        seas,
        recent,
        agg(recent),
        agg((recent > 0.7).astype("f")),
        agg(np.log1p(P[d])),
    )


def build(t, d):
    assert 0 < d - t <= 16 and t >= 450
    day = DATES[d]
    dow = day.day_of_week
    q = d - 7 * ((d - t + 6) // 7)
    assert q <= t
    wk = q - 7 * np.arange(12)
    raw = Z[t - 83 : t + 1]
    # Ignore full missing days and store-wide zero days for open-store level.
    valid = np.nansum(raw, axis=2, keepdims=True) > 0
    y = np.where(valid, raw, np.nan)

    def mean(a):
        return np.nan_to_num(np.nanmean(a, axis=0))

    def sd(a):
        return np.nan_to_num(np.nanstd(a, axis=0))

    def avg(n):
        return mean(y[-n:])

    m3, m7, m14, m28, m56, m84 = [avg(n) for n in (3, 7, 14, 28, 56, 84)]
    sam = y[wk - t - 1]
    a4 = mean(sam[:4])
    a8 = mean(sam[:8])
    a12 = mean(sam)
    anchor = 0.4 * m14 + 0.3 * m56 + 0.3 * a8
    promo = np.log1p(P[d])
    lp = np.log1p(P[t - 55 : t + 1])
    avgp = lp.mean(0)
    pastpromo = np.log1p(P[wk[:8]])
    same = (lp > 0) == (promo > 0)
    high = mean(np.where(lp > 0, y[-56:], np.nan))
    low = mean(np.where(lp == 0, y[-56:], np.nan))
    matched = mean(np.where(same, y[-56:], np.nan))
    recent_tx = T[t - 55 : t + 1, :, None]
    shared = mean(y[-7:] - m56).mean(1, keepdims=True)
    tot = np.log1p(A[d])
    st = np.arange(54)[:, None]
    fam = np.arange(33)[None, :]
    active = A[t + 1 : t + 17] > 0
    x = dict(
        store=st,
        family=fam,
        kind=K[:, None],
        cluster=G[:, None],
        anchor=anchor,
        m3=m3,
        m7=m7,
        m14=m14,
        m28=m28,
        m56=m56,
        m84=m84,
        s7=sd(y[-7:]),
        s28=sd(y[-28:]),
        s84=sd(y),
        zero28=(raw[-28:] == 0).mean(0),
        zero84=(raw == 0).mean(0),
        latest=np.nan_to_num(raw[-1]),
        positive=mean(np.where(y[-28:] > 0, y[-28:], np.nan)),
        open7=valid[-7:].mean(0),
        open56=valid[-56:].mean(0),
        a4=a4,
        a8=a8,
        a12=a12,
        sd8=sd(sam[:8]),
        lastdow=np.nan_to_num(sam[0]),
        weekly=a8 - m56,
        dow=dow,
        month=day.month,
        dom=day.day,
        end=day.days_in_month - day.day,
        pay=min(abs(day.day - 15), day.days_in_month - day.day, day.day),
        holiday=H[d],
        h=d - t,
        promo=promo,
        avgpromo=avgp,
        delta=promo - avgp,
        wdpromo=promo - pastpromo.mean(0),
        rate=(lp > 0).mean(0),
        matched=matched,
        high=high,
        low=low,
        change=matched - m56,
        year=mean(Z[d - 371 : d - 356]),
        yearweekday=mean(Z[d - 378 : d - 349 : 7]),
        yearexact=np.nan_to_num(Z[d - 364]),
        txweekday=mean(T[wk[:8], :, None]) - mean(recent_tx),
        traffic=mean(recent_tx[-7:]) - mean(recent_tx),
        storetrend=shared,
        totalpromo=tot,
        store_rel=tot - np.log1p(A[t - 55 : t + 1]).mean(0),
        coverage=(P[d] > 0).mean(0),
        national=promo.mean(0),
        national_total=tot.mean(),
        plan=active.mean(0),
        preceding=np.log1p(A[d - 1]),
        following=np.log1p(A[min(t + 16, d + 1)]),
        during=np.log1p(P[t + 1 : t + 17]).mean(0),
        localpromo=np.log1p(P[max(t + 1, d - 2) : min(t + 17, d + 3)]).mean(0),
    )
    seas, recent, peer, freq, peerpromo = graph(t, d)
    x.update(
        season=seas,
        localshock=recent,
        peers=peer,
        peerpercent=freq,
        peerpromo=peerpromo,
        interaction=peer * seas,
    )
    return np.stack(np.broadcast_arrays(*x.values()), -1).astype("f"), list(x)


def prepare():
    import warnings

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    init()
    rng = np.random.default_rng(121)
    days = np.arange(ix("2015-04-01"), ix(TEST) + 1, 2)
    days = days[np.isfinite(Z[days, 0, 0])]
    data = []
    for i, d in enumerate(days):
        t = d - rng.integers(1, 17)
        x, cols = build(t, d)
        assert np.isfinite(x).all()
        data.append(x)
    np.save(C / "train.npy", np.array(data))
    np.save(C / "days.npy", days)
    (C / "columns.txt").write_text("\n".join(cols))
    print(len(days), len(cols), flush=True)
    for day in ALL:
        t = ix(day)
        x = np.array([build(t, d)[0] for d in range(t + 1, t + 17)])
        assert np.isfinite(x).all()
        np.save(C / f"{day}_X.npy", x)
        np.save(
            C / f"{day}_state.npy",
            np.array([state(t, d) for d in range(t + 1, t + 17)]),
        )


if __name__ == "__main__":
    prepare()
