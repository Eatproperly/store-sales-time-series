"""Predict nonzero probability, conditional quantity and direct log demand for each store-day."""

import time

import demand
import features as f
import numpy as np
import torch
from demand import ANCHORS, snapshot
from design import CACHE as C3
from protocol import C
from study import ALL, CACHE, OUT, TEST
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)


def augment(x, days):
    k = np.concatenate([demand.calendar[days], demand.flag[days]], -1)
    return np.concatenate(
        [x, np.broadcast_to(k[:, None, :], (*x.shape[:-1], k.shape[-1]))], -1
    ).astype("f")


class Hurdle(nn.Module):
    """A common basket representation with separate occurrence and quantity heads."""

    def __init__(self, n):
        super().__init__()
        self.fam = nn.Embedding(33, 12)
        self.wk = nn.Embedding(7, 4)
        self.typecode = nn.Embedding(5, 4)
        self.body = nn.Sequential(
            nn.Linear(n - 3 + 20, 96),
            nn.SiLU(),
            nn.Dropout(0.065),
            nn.Linear(96, 56),
            nn.SiLU(),
        )
        self.store = nn.Sequential(nn.Linear(56, 24), nn.SiLU(), nn.Linear(24, 12))
        self.out = nn.Sequential(nn.Linear(56 + 12, 36), nn.SiLU(), nn.Linear(36, 3))

    def forward(self, raw, mu, scale):
        cat = [
            self.fam(raw[..., 0].long()),
            self.typecode(raw[..., 1].long()),
            self.wk(raw[..., 2].long()),
        ]
        x = ((raw[..., 3:] - mu) / scale).clamp(-5, 5)
        h = self.body(torch.cat([x, *cat], -1))
        g = self.store(h.mean(1, keepdim=True))
        loc, shift, logit = self.out(torch.cat([h, g.expand(-1, 33, -1)], -1)).unbind(
            -1
        )
        prior = raw[..., 13].clamp(0.025, 0.975)
        logit = logit + torch.logit(prior)
        prob = torch.where(raw[..., 43] > 0, 1.0, torch.sigmoid(logit))
        conditional = raw[..., 12] + shift
        joint = prob * conditional
        direct = raw[..., 3] + loc
        return direct, joint, logit, conditional


def estimate(pack, mat, dates):
    model = Hurdle(pack["dim"])
    model.load_state_dict(pack["params"])
    model.eval()
    x = augment(mat.reshape(-1, 33, mat.shape[-1]), np.repeat(dates, 54))
    with torch.no_grad():
        direct, joint, _, _ = model(torch.from_numpy(x), pack["mu"], pack["scale"])
        return np.stack(
            [v.numpy().reshape(16, 54, 33) for v in (direct, joint)], -1
        ).clip(0)


def matrix(day):
    kind = "adjusted" if day == TEST else "x"
    return np.concatenate(
        [
            np.load(i)
            for i in [
                C / f"{day}_{kind}.npy",
                C3 / f"{day}_extra.npy",
                CACHE / f"{day}_occasion.npy",
            ]
        ],
        -1,
    )


def train(day, steps=1450, seed=46):
    start = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    days = np.load(C / "index.npz")["days"]
    days = days[days <= f.ix(day)]
    sets = [
        np.load(name, mmap_mode="r")
        for name in (C / "train.npy", C3 / "extra.npy", CACHE / "occasion.npy")
    ]
    y = f.Z[days].reshape(-1, 33)
    valid = np.flatnonzero(y.sum(1) > 0)
    recent = valid[valid >= (len(days) - 140) * 54]

    def take(rows):
        i, j = rows // 54, rows % 54
        return torch.from_numpy(
            augment(np.concatenate([a[i, j] for a in sets], -1), days[i])
        )

    sample = take(rng.choice(valid, 2000))
    mu = sample[..., 3:].mean((0, 1))
    scale = sample[..., 3:].std((0, 1)).clamp_min(0.06)
    model = Hurdle(sample.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.016)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.0028, total_steps=steps, pct_start=0.11
    )

    def rho(x):
        return 2.0 * ((1.0 + x.square()).sqrt() - 1.0)

    for i in range(steps):
        idx = np.r_[rng.choice(valid, 40), rng.choice(recent, 10)]
        batch = take(idx)
        target = torch.from_numpy(y[idx])
        direct, joint, p, positive = model(batch, mu, scale)
        hit = (target > 0).float()
        loss = (
            0.47 * rho(direct - target)
            + 0.53 * rho(joint - target)
            + 0.18 * hit * rho(positive - target)
        )
        obj = loss.mean() + 0.095 * F.binary_cross_entropy_with_logits(p, hit)
        opt.zero_grad(set_to_none=True)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    pack = {
        "params": model.state_dict(),
        "dim": sample.shape[-1],
        "mu": mu,
        "scale": scale,
        "seed": seed,
        "cutoff": day,
    }
    if day == TEST:
        torch.save(pack, OUT / f"hurdle{seed}.pt")
    for d in ALL:
        if snapshot(d) != day:
            continue
        pred = estimate(pack, matrix(d), f.ix(d) + np.arange(1, 17))
        np.save(CACHE / f"{d}_hurdle{seed}.npy", pred)
    print("hurdle", day, len(days), round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    demand.init()
    for d in ANCHORS:
        train(d)
    for d in ANCHORS:
        train(d, steps=1720, seed=105)
