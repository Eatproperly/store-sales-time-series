"""As-of-date statistics for a sixteen-day retail forecast."""

import numpy as np
import warnings
import features as f
from protocol import C, ALL, TEST


def avg(z, axis=0):
    return np.nan_to_num(np.nanmean(z, axis=axis))


def sd(z, axis=0):
    return np.nan_to_num(np.nanstd(z, axis=axis))


def prep():
    global Y, V, L, A, W
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    f.init()
    # Zero-total store-days are omitted from the conditional demand history.
    V = np.nansum(f.Z, 2, keepdims=True) > 0
    Y = np.where(V, f.Z, np.nan)
    L = np.log1p(f.P)
    A = np.where(V, L, np.nan)
    W = np.zeros_like(f.H)
    import pandas as pd

    for r in pd.read_csv("data/holidays_events.csv").itertuples():
        if (
            r.type == "Work Day"
            and r.locale == "National"
            and pd.Timestamp(r.date) in f.DATES
        ):
            W[f.ix(r.date)] = 1


def clean(t, plan):
    # Find isolated jumps in the cross-store minima compared with history.
    plan = plan.copy()
    hist = f.P[t - 111 : t + 1]
    intensity = hist.min(1).sum(1)
    extreme = (plan.min(1).sum(1) > 1.5 * max(90, intensity.max())) & (
        np.sum(plan.min(1) > 0, axis=1) >= 12
    )
    for h in np.where(extreme)[0]:
        other = np.arange(16)
        same = other[((other - h) % 7 == 0) & ~extreme]
        lag = t + 1 + h - 7 * ((h // 7) + 1)
        ref = np.concatenate((plan[same], f.P[lag - 7 * np.arange(2)]), 0)
        # Replace the part common across stores only for exceptionally inflated categories.
        suspect = plan[h].min(0) > np.median(ref, axis=(0, 1)) * 1.35 + 0.3
        plan[h] = np.where(suspect[None, :], np.median(ref, 0), plan[h])
    return plan, extreme


def make(t, d, plan):
    assert 1 <= d - t <= 16 and t >= 450 and plan.shape == (16, 54, 33)
    h = d - t - 1
    date = f.DATES[d]
    q = d - 7 * ((h // 7) + 1)
    assert q <= t
    wk = q - 7 * np.arange(16)
    y = Y[t - 111 : t + 1]
    l = A[t - 111 : t + 1]
    daily = np.arange(111, -1, -1)
    m3, m7, m14, m28, m56, m112 = [avg(y[-n:]) for n in [3, 7, 14, 28, 56, 112]]
    s14, s56 = sd(y[-14:]), sd(y[-56:])
    same = Y[wk]
    wd4, wd8, wd16 = avg(same[:4]), avg(same[:8]), avg(same)
    ps = np.log1p(plan)
    promo = ps[h]
    mP = avg(l[-56:])
    p7 = avg(l[-7:])
    pW = avg(A[wk[:8]])
    # Local demand level plus a shrunk weekly effect. New stores use recent levels.
    active = V[t - 111 : t + 1].mean(0)
    level = 0.20 * m7 + 0.25 * m14 + 0.32 * m28 + 0.23 * m56
    weekly = 0.72 * (wd8 - m56) + 0.28 * (wd16 - m112)
    anchor = level + 0.65 * weekly
    tx = f.T[t - 111 : t + 1, :, None]
    location = avg(f.T[wk[:8], :, None]) - avg(tx[-56:])
    storewd = (wd8 - m56).mean(1, keepdims=True)
    yr = avg(Y[d - 371 : d - 356])
    yr0 = avg(Y[t - 391 : t - 363])
    yeartrend = yr - yr0
    yr2 = avg(Y[d - 735 : d - 720]) - avg(Y[t - 755 : t - 727])

    def cov(u, v):
        return avg((u - avg(u)) * (v - avg(v)))

    slope = cov(l[-56:], y[-56:]) / (sd(l[-56:]) ** 2 + 0.04)
    positive = avg(np.where(y[-56:] > 0, y[-56:], np.nan))

    def gap(events):
        return np.log1p(np.min(np.where(events, daily[:, None, None], 112), 0))

    def rate(k):
        return avg(np.where(np.isfinite(y[-k:]), (y[-k:] > 0).astype("f"), np.nan))

    # Family-day and store-day deviations, with peer effects removed.
    pbar = promo.mean(0)
    surprise = promo - mP
    rel = surprise - surprise.mean(0)
    delta = promo - pW
    innovations = delta - delta.mean(0)
    # Weekday-adjusted promo variation is a traffic proxy available in the future plan.
    market = np.clip(innovations, -0.7, 0.7).mean(1, keepdims=True)
    histL = l[-56:] - mP
    histS = y[-56:] - m56
    residL = histL - avg(histL, 1)[:, None]
    residS = histS - avg(histS, 1)[:, None]
    el = avg(residL * residS) / (0.04 + avg(residL**2))
    localmean = ps.mean(0)
    short = ps[max(h - 2, 0) : min(h + 3, 16)].mean(0)
    dh = promo - localmean
    isolated = dh - dh.mean(0)

    # Similarity kernel over stores using only historical measurements.
    def dist(a):
        return abs(a[:, None] - a[None, :])

    weights = np.exp(
        -1.3 * dist(m56)
        - 1.3 * dist(mP)
        - 0.6 * dist(yeartrend)
        - 0.6 * (f.K[:, None] != f.K[None, :])[:, :, None]
    )
    weights[np.arange(54), np.arange(54)] = 0
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-9)

    def peer(a):
        return (weights * a[None]).sum(1)

    localdev = surprise - peer(surprise)
    # Matched-history kernel for a given local promo quantity and common exposure.
    lp = l[-56:]
    weight = np.nan_to_num(np.exp(-2.2 * abs(lp - promo) - 0.55 * abs(residL - rel)))
    weighted = np.nansum(y[-56:] * weight, 0)
    shift = (weighted - m56 * weight.sum(0)) / (weight.sum(0) + 2.0)
    prev = f.H[d - 1]
    nxt = f.H[d + 1] if d + 1 < len(Y) else 0
    day = date.day
    cols = dict(
        family=np.arange(33)[None, :],
        kind=f.K[:, None],
        dow=date.day_of_week,
        anchor=anchor,
        level=level,
        d7=m7 - m28,
        d3=m3 - m14,
        d14=m14 - m56,
        d28=m28 - m112,
        last=np.nan_to_num(y[-1] - m28),
        s14=s14,
        s56=s56,
        positive=positive,
        rate=rate(56),
        r7=rate(7),
        gap=gap(y > 0),
        dry=gap(y == 0),
        active=active,
        weekly=weekly,
        wd4=wd4 - m28,
        wd16=wd16 - m112,
        week_sd=sd(same[:8]),
        lastweek=np.nan_to_num(same[0] - wd8),
        txweek=location,
        storeweek=storewd,
        storetrend=(m7 - m56).mean(1, keepdims=True),
        traffic=avg(tx[-7:]) - avg(tx[-56:]),
        holiday=f.H[d],
        before=nxt,
        after=prev,
        workday=W[d],
        sat=date.day_of_week == 5,
        sun=date.day_of_week == 6,
        dom=day,
        monthend=date.days_in_month - day,
        fortnight=min(abs(day - 15), day - 1, date.days_in_month - day),
        month=date.month,
        horizon=h,
        year=yr,
        yeartrend=yeartrend,
        twoyears=yr2,
        nationaltrend=(m7 - m56).mean(0),
        neighbortrend=peer(m7 - m56),
        promo=promo,
        ratep=avg((lp > 0).astype("f")),
        pweek=pW,
        p7=p7,
        mP=mP,
        plan=localmean,
        short=short,
        surprise=surprise,
        delta=delta,
        dh=dh,
        planboost=localmean - mP,
        shortboost=promo - short,
        adjusted=promo - level,
        lagelasticity=slope,
        shift=shift,
        linear=slope * surprise,
        scatter=sd(lp),
        coverage=(promo > 0).mean(0),
        national=pbar,
        spread=promo.std(0),
        common=promo.min(0),
        centered=promo - pbar,
        rel=rel,
        innov=innovations,
        iso=isolated,
        localdev=localdev,
        el=el,
        interaction=el * localdev,
        common_change=surprise.mean(0),
        traffic_proxy=market,
        zero_p=(promo == 0).mean(1, keepdims=True),
        regional=(plan[h].sum(1, keepdims=True) > 0).mean(),
        storenbr=np.arange(54)[:, None],
    )
    return np.stack(np.broadcast_arrays(*cols.values()), axis=-1).astype("f"), list(
        cols
    )


def generate():
    import time

    start = time.time()
    prep()
    rng = np.random.default_rng(314)
    # One random lead for every observed target day; all leads are produced at inference.
    days = np.arange(f.ix("2015-03-01"), f.ix(TEST) + 1)
    days = days[np.isfinite(f.Z[days, 0, 0])]
    leads = rng.integers(1, 17, len(days))
    for i, (d, k) in enumerate(zip(days, leads)):
        t = d - k
        x, names = make(t, d, f.P[t + 1 : t + 17])
        if not i:
            mat = np.lib.format.open_memmap(
                C / "train.npy", mode="w+", dtype="f", shape=(len(days), *x.shape)
            )
            (C / "cols.txt").write_text("\n".join(names))
        assert np.isfinite(x).all()
        mat[i] = x
        if i % 200 == 0:
            print(i, len(names), round(time.time() - start, 1), flush=True)
    mat.flush()
    np.savez(C / "index.npz", days=days, leads=leads)
    for day in ALL:
        t = f.ix(day)

        def design(plan):
            return np.stack([make(t, t + i, plan)[0] for i in range(1, 17)])

        raw = f.P[t + 1 : t + 17]
        adjusted, flag = clean(t, raw)
        np.save(C / f"{day}_x.npy", design(raw))
        if flag.any():
            print("plan anomaly", day, np.where(flag)[0])
            np.save(C / f"{day}_adjusted.npy", design(adjusted))
        print("built", day, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    generate()
