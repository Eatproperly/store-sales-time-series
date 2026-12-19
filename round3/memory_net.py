"""Direct multi-horizon forecasting by retrieving comparable observations in each series."""

import sys
import time
from functools import lru_cache

import features as f
import numpy as np
import panel
import torch
from design import ALL, CACHE, OUT, TEST
from sequence import PAST, H, path, training_days
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
ORIGINS = [
    min(ALL),
    "2016-09-03",
    "2017-01-15",
    "2017-04-15",
    "2017-06-14",
    "2017-07-30",
    TEST,
]


def anchor(day):
    return max(x for x in ORIGINS if x <= day)


@lru_cache(maxsize=1)
def dims():
    return np.load(CACHE / "dims.npy")


def unpack(x):
    a, b = dims()
    m = len(x)
    return x[:, : PAST * a].reshape(m, PAST, a), x[:, PAST * a :].reshape(m, H, b)


def read(t):
    return np.load(path(t), mmap_mode="r")


def stats(x):
    mu = x.mean((0, 1))
    scale = x.std((0, 1)).clamp_min(0.055)
    mu[:3] = 0
    scale[:3] = 1
    return mu, scale


class MemoryNet(nn.Module):
    def __init__(self, pr, fu):
        super().__init__()
        self.fam = nn.Embedding(33, 8)
        self.kind = nn.Embedding(5, 3)
        self.day = nn.Embedding(7, 3)
        self.history = nn.Sequential(
            nn.Linear(pr + 11, 32), nn.SiLU(), nn.Linear(32, 32)
        )
        self.future = nn.Sequential(
            nn.Linear(fu + 11, 64),
            nn.SiLU(),
            nn.Dropout(0.065),
            nn.Linear(64, 48),
            nn.SiLU(),
        )
        self.query = nn.Linear(48, 16)
        self.seq = nn.Linear(48, 24)
        self.out = nn.Sequential(
            nn.Linear(48 + 20 + 8, 48), nn.SiLU(), nn.Linear(48, 2)
        )

    def encode(self, x):
        return torch.cat(
            [
                x[..., 3:],
                self.fam(x[..., 0].long()),
                self.kind(x[..., 1].long()),
                self.day(x[..., 2].long()),
            ],
            -1,
        )

    def forward(self, a, b):
        n = a.size(0)
        hist = self.history(self.encode(a))
        fut = self.future(self.encode(b))
        key, val = hist.chunk(2, -1)

        def split(x, h):
            return x.reshape(n, -1, h, x.size(-1) // h).transpose(1, 2)

        q = split(self.query(fut), 4)
        k = split(key, 4)
        score = q @ k.transpose(-1, -2) / 2
        # Four heads retrieve dates. The first is given a soft weekday preference.
        score[:, 0] = score[:, 0] + (b[:, :, 2, None] == a[:, None, :, 2]).float() * 1.6
        score = score.masked_fill((a[:, None, None, :, 38] < 0), -1e3)
        obs = a[:, None, :, 35:36].expand(-1, 4, -1, -1)
        context = (
            (score.softmax(-1) @ torch.cat([split(val, 4), obs], -1))
            .transpose(1, 2)
            .reshape(n, H, 20)
        )
        # Bidirectional attention uses only calendar and planned promotions in the forecast block.
        u, v, w = self.seq(fut).chunk(3, -1)
        campaign = (u @ v.transpose(-1, -2) / 2.83).softmax(-1) @ w
        return self.out(torch.cat([fut, context, campaign], -1)).unbind(-1)


def fit(day, seed, steps=1150):
    start = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t = f.ix(day)
    dates = np.array([i for i in training_days() if i + H <= t])
    assert dates.max() + H <= t
    x = torch.from_numpy(np.concatenate([read(i) for i in dates], 0))
    y = (
        panel.Y[dates[:, None] + np.arange(1, H + 1)]
        .transpose(0, 2, 3, 1)
        .reshape(-1, H)
    )
    enough = panel.V[dates[:, None] - np.arange(28)].sum(1)[:, :, 0] >= 20
    ok = np.isfinite(y).all(1) & np.repeat(enough.ravel(), 33)
    yy = torch.from_numpy(y)
    valid = np.flatnonzero(ok)
    recent = valid[valid >= max(0, len(dates) - 24) * 1782]
    a, b = unpack(x[rng.choice(valid, 3072)].float())
    ma, sa = stats(a)
    mb, sb = stats(b)
    model = MemoryNet(len(ma), len(mb))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.012)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.003, total_steps=steps, pct_start=0.12
    )

    def norm(a, b):
        a, b = (a - ma) / sa, (b - mb) / sb
        a[..., 3:].clamp_(-6, 6)
        b[..., 3:].clamp_(-6, 6)
        return a, b

    for step in range(steps):
        ix = np.concatenate([rng.choice(valid, 80), rng.choice(recent, 16)])
        a, b = unpack(x[ix].float())
        delta, prob = model(*norm(a, b))
        target = yy[ix]
        err = delta + b[:, :, 3] - target
        loss = (
            2 * (torch.sqrt(1 + err.square()) - 1)
        ).mean() + 0.05 * F.binary_cross_entropy_with_logits(prob, (target > 0).float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        for d in ALL:
            if anchor(d) != day:
                continue
            a, b = unpack(torch.tensor(read(f.ix(d)), dtype=torch.float32))
            delta, prob = model(*norm(a, b))
            forecast = (b[:, :, 3] + delta).clamp_min(0).numpy().T.reshape(H, 54, 33)
            assert np.isfinite(forecast).all()
            np.save(CACHE / f"{d}_memory{seed}.npy", forecast)
    if day == TEST:
        torch.save(
            {
                "params": model.state_dict(),
                "normalization": (ma, sa, mb, sb),
                "seed": seed,
                "cutoff": day,
            },
            OUT / f"memory_{seed}.pt",
        )
    print("memory", day, seed, len(valid), round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    panel.prep()
    for seed in map(int, sys.argv[1:] or [73]):
        for day in ORIGINS:
            fit(day, seed)
