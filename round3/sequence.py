"""A continuous 42-day observation block followed by a 16-day known calendar."""

import features as f
import numpy as np
import panel
from design import ALL, CACHE, TEST
from panel import avg, sd

PAST = 42
H = 16


def float_stack(fields):
    return np.stack([x.astype("f") for x in np.broadcast_arrays(*fields)], -1)


def window(t):
    # The only future inputs are store metadata, calendar and the published promotion counts.
    assert t + 16 < len(f.DATES)
    plan, _ = panel.clean(t, f.P[t + 1 : t + 17])
    p = np.concatenate([f.P[t - PAST + 1 : t + 1], plan])
    bad = (p.sum(2, keepdims=True) < 5) & (
        np.median(p.sum(2, keepdims=True), axis=1, keepdims=True) > 45
    )
    lp = np.log1p(p)
    lo = t - 111
    y = panel.Y[lo : t + 1]
    l = panel.A[lo : t + 1]
    days = np.arange(t - PAST + 1, t + 17)
    dates = f.DATES[days]
    dow = dates.day_of_week.to_numpy()
    # Conditional history, personal weekday averages, shrink to store-wide traffic effect.
    m3, m7, m14, m28, m56, m112 = [avg(y[-k:]) for k in [3, 7, 14, 28, 56, 112]]
    pp7, pp28, pp56 = [avg(l[-k:]) for k in [7, 28, 56]]
    mw = avg(y[-56:].reshape(8, 7, 54, 33)) - m56
    mw16 = avg(y.reshape(16, 7, 54, 33)) - m112
    pw = avg(l[-56:].reshape(8, 7, 54, 33)) - pp56
    tw = f.T[t - 55 : t + 1, :, None]
    weekday = (days - t - 1) % 7
    week = (mw * 0.72 + mw16 * 0.28)[weekday]
    txweek = (avg(tw.reshape(8, 7, 54, 1)) - avg(tw))[weekday]
    level = 0.2 * m7 + 0.25 * m14 + 0.32 * m28 + 0.23 * m56
    anchor = level + 0.65 * week
    relative = lp - pp28
    relative = relative - relative.mean(1, keepdims=True)
    deviation = lp - pp56 - pw[weekday]
    dev = deviation - deviation.mean(1, keepdims=True)

    # Relative to peers and to this store's own campaign, omitting isolated missing records.
    def rolling(a, k):
        ar = np.pad(a, [(k, k), (0, 0), (0, 0)], mode="edge")
        return avg(
            np.lib.stride_tricks.sliding_window_view(ar, 2 * k + 1, axis=0), axis=-1
        )

    short = rolling(np.where(bad, np.nan, lp), 2)
    surprise = lp - short
    iso = surprise - surprise.mean(1, keepdims=True)
    base = avg(np.where(bad[-H:], np.nan, lp[-H:]))
    ratio = (lp - base) - (lp - base).mean(1, keepdims=True)
    local = lp - lp.mean(1, keepdims=True)
    # Changes in coverage and campaign composition over stores.
    cov = (p > 0).mean(1, keepdims=True)
    strength = lp.mean(1, keepdims=True)
    # Local variation after subtracting the common change and a store-specific weekly cycle.
    market = np.clip(dev, -0.6, 0.6).mean(2, keepdims=True)
    market2 = np.clip(iso, -0.6, 0.6).mean(2, keepdims=True)
    traffic = np.clip(ratio, -0.55, 0.55).mean(2, keepdims=True)
    di = dates.day.to_numpy()
    # Same weekday, last year's local seasonal changes. All slices end before t.
    trend = avg(panel.Y[t - 367 : t - 351]) - avg(panel.Y[t - 390 : t - 362])

    def scalar(x):
        return np.asarray(x)[:, None, None]

    recent = y[-56:]
    ydev = recent - m56
    pdev = l[-56:] - pp56
    ys = ydev - avg(ydev, 1)[:, None]
    ps = pdev - avg(pdev, 1)[:, None]
    slope = avg(ys * ps) / (avg(ps**2) + 0.035)
    personal = avg(ydev * pdev) / (avg(pdev**2) + 0.035)

    def rate(k):
        return avg(np.where(np.isfinite(y[-k:]), y[-k:] > 0, np.nan))

    general = [
        np.arange(33)[None, :],
        f.K[:, None],
        scalar(dow),
        anchor,
        level,
        week,
        week.mean(2, keepdims=True),
        txweek,
        pw[weekday],
        f.H[days],
        f.H[days - 1],
        panel.W[days],
        scalar(di / 31),
        scalar(dates.is_month_end),
        scalar((di == 15) | (di == 1)),
        lp,
        p > 0,
        lp - pp56,
        lp - pp7,
        lp - base,
        local,
        relative,
        dev,
        cov,
        strength,
        short,
        surprise,
        iso,
        ratio,
        market,
        market2,
        traffic,
        bad,
        lp - np.log1p(p.max(1, keepdims=True)),
        (lp - strength).mean(2, keepdims=True),
    ]
    future = [
        m3 - m14,
        m7 - m28,
        m14 - m56,
        m28 - m112,
        sd(y[-14:]),
        sd(recent),
        rate(7),
        rate(56),
        np.nan_to_num(y[-1] - level),
        avg(np.where(recent > 0, recent, np.nan)) - level,
        pp7,
        pp56,
        base,
        sd(l[-56:]),
        slope,
        personal,
        trend,
        trend.mean(0),
        (m7 - m56).mean(1, keepdims=True),
        (m7 - m56).mean(0),
        scalar(np.arange(H) / 16),
        (avg(recent) - level),
        avg(l[-14:]) - pp56,
        sd(lp[-16:]),
        (lp[-16:] > 0).mean(0),
    ]
    grid = float_stack(general)
    hist = y[-PAST:]
    seen = np.isfinite(hist)
    past = float_stack(
        [
            hist - level,
            hist - anchor[:PAST],
            hist > 0,
            seen,
            (hist - level).mean(2, keepdims=True),
            (f.T[t - PAST + 1 : t + 1, :, None] - avg(tw)),
            scalar(np.arange(PAST) / PAST),
        ]
    )
    a = np.concatenate([grid[:PAST], past], -1)
    b = np.concatenate([grid[PAST:], float_stack(future)], -1)

    def pack(x):
        return np.ascontiguousarray(
            np.nan_to_num(x).reshape(len(x), 54 * 33, -1).transpose(1, 0, 2)
        )

    return pack(a), pack(b)


def path(t):
    return CACHE / f"block_{t}.npy"


def training_days():
    return list(range(f.ix("2015-05-01"), f.ix(TEST) - 15, 5))


def build():
    panel.prep()
    for t in sorted(set(training_days() + [f.ix(d) for d in ALL])):
        if path(t).exists():
            continue
        a, b = window(t)
        np.save(
            path(t),
            np.concatenate([a.reshape(1782, -1), b.reshape(1782, -1)], 1).astype(
                np.float16
            ),
        )
    a, b = window(f.ix(TEST))
    print(a.shape, b.shape)
    np.save(CACHE / "dims.npy", [a.shape[2], b.shape[2]])


if __name__ == "__main__":
    build()
