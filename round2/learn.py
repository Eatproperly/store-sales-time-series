"""Learn residual log-sales and latent traffic together using observations strictly before each window."""

import sys, time
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from protocol import ALL, C, OUT, TEST
import features as f

torch.set_num_threads(1)


class Market(nn.Module):
    """One sample is a store-day, with 33 item families and a shared traffic state."""

    def __init__(self, dim):
        super().__init__()
        self.fam = nn.Embedding(33, 8)
        self.kind = nn.Embedding(5, 3)
        self.dow = nn.Embedding(7, 3)
        self.first = nn.Sequential(
            nn.Linear(dim - 4 + 14, 64),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(64, 32),
            nn.SiLU(),
        )
        self.pool = nn.Sequential(nn.Linear(32, 20), nn.SiLU(), nn.Linear(20, 9))
        self.out = nn.Sequential(nn.Linear(41, 32), nn.SiLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x):
        features = torch.cat(
            [
                x[..., 3:-1],
                self.fam(x[..., 0].long()),
                self.kind(x[..., 1].long()),
                self.dow(x[..., 2].long()),
            ],
            -1,
        )
        h = self.first(features)
        m = self.pool(h.mean(1, keepdim=True))
        delta, p = self.out(torch.cat([h, m.expand(-1, 33, -1)], -1)).unbind(-1)
        return delta, p, m[:, 0, 0]


def dataset(day):
    days = np.load(C / "index.npz")["days"]
    n = (days <= f.ix(day)).sum()
    d = days[:n]
    assert d[-1] <= f.ix(day)
    z = f.Z[d].reshape(-1, 33)
    mask = z.sum(1) > 0
    x = np.load(C / "train.npy", mmap_mode="r")[:n].reshape(len(mask), 33, -1)
    return d, x, z, mask


def normalize(b, mu, std):
    out = (b - mu) / std
    out[..., 3:-1].clamp_(-5, 5)
    return out


def fit(day, seed, steps=850):
    torch.manual_seed(seed)
    rng = np.random.default_rng(141)
    d, x, y, valid = dataset(day)
    ids = np.flatnonzero(valid)
    # Extra sampling of the most recent four months.
    recent = ids[ids >= (len(d) - 120) * 54]
    slice_ = torch.from_numpy(x[rng.choice(ids, 4096, replace=False)].copy())
    mu = slice_.mean((0, 1))
    sd = slice_.std((0, 1)).clamp_min(0.065)
    mu[:3] = 0
    sd[:3] = 1
    mu[-1] = 0
    sd[-1] = 1
    model = Market(x.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.012)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.003, epochs=1, steps_per_epoch=steps, pct_start=0.12
    )
    tx = f.T[d] - np.nanmean(f.T[d[:, None] - np.arange(1, 57)], axis=1)
    tx = torch.from_numpy(tx.ravel())
    truth = torch.from_numpy(y)
    for step in range(steps):
        j = np.concatenate([rng.choice(ids, 52), rng.choice(recent, 12)])
        raw = torch.from_numpy(x[j])
        a = raw[:, :, 3]
        target = truth[j]
        delta, prob, activity = model(normalize(raw, mu, sd))
        err = a + delta - target
        # Pseudo-Huber moderates unpredictable one-day closures.
        obj = 2 * (
            torch.sqrt(1 + err.square()) - 1
        ) + 0.06 * F.binary_cross_entropy_with_logits(
            prob, (target > 0).float(), reduction="none"
        )
        loss = obj.mean() + 0.12 * F.smooth_l1_loss(
            activity, torch.nan_to_num(tx[j]).clamp(-1, 1)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
    return dict(
        model=model.state_dict(), mu=mu, sd=sd, origin=day, steps=steps, seed=seed
    )


def predict(net, x):
    m = Market(x.shape[-1])
    m.load_state_dict(net["model"])
    m.eval()
    with torch.no_grad():
        raw = torch.from_numpy(x.reshape(-1, 33, x.shape[-1]))
        delta, _, _ = m(normalize(raw, net["mu"], net["sd"]))
        return np.maximum(0, (raw[:, :, 3] + delta).numpy().reshape(x.shape[:-1]))


def run(day, seed):
    start = time.time()
    model = fit(day, seed)
    for suffix in ("x", "adjusted"):
        path = C / f"{day}_{suffix}.npy"
        if path.exists():
            np.save(C / f"{day}_{suffix}_net{seed}.npy", predict(model, np.load(path)))
    if day == TEST:
        torch.save(model, OUT / f"market_{seed}.pt")
    print(day, seed, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    f.init()
    import warnings

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    for seed in map(int, sys.argv[1:] or [71]):
        for day in ALL:
            if not (C / f"{day}_x_net{seed}.npy").exists():
                run(day, seed)
