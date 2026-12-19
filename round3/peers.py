"""Distribution-aware forecasts across stores. Train on complete family-days at a time."""

import time

import features as f
import numpy as np
import panel
import torch
from analogs import SNAPSHOTS, targetx
from design import ALL, CACHE, OUT, TEST
from protocol import C
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)


class PeerNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.item = nn.Embedding(33, 10)
        self.kind = nn.Embedding(5, 4)
        self.dow = nn.Embedding(7, 4)
        self.body = nn.Sequential(
            nn.Linear(width - 3 + 18, 72),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(72, 48),
            nn.SiLU(),
        )
        self.embed = nn.Linear(48, 24)
        self.head = nn.Sequential(nn.Linear(56, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, x):
        h = self.body(
            torch.cat(
                [
                    self.item(x[..., 0].long()),
                    self.kind(x[..., 1].long()),
                    self.dow(x[..., 2].long()),
                    x[..., 3:],
                ],
                -1,
            )
        )
        q, k, v = self.embed(h).chunk(3, -1)
        weight = (q @ k.transpose(1, 2) / 2.83).softmax(-1)
        return self.head(torch.cat([h, weight @ v], -1)).unbind(-1)


def norm(x, mu, sd):
    out = (x - mu) / sd
    out[..., 3:].clamp_(-5, 5)
    return out


def predict(pack, x):
    model = PeerNet(x.shape[-1])
    model.load_state_dict(pack["params"])
    model.eval()
    with torch.no_grad():
        raw = torch.from_numpy(x.transpose(0, 2, 1, 3).reshape(-1, 54, x.shape[-1]))
        delta, _, _ = model(norm(raw, pack["mu"], pack["sd"]))
        return (
            (raw[..., 3] + delta)
            .clamp_min(0)
            .numpy()
            .reshape(16, 33, 54)
            .transpose(0, 2, 1)
        )


def fit(day, steps=1350):
    start = time.time()
    rng = np.random.default_rng(52)
    torch.manual_seed(52)
    days = np.load(C / "index.npz")["days"]
    d = days[days <= f.ix(day)]
    n = len(d)
    a = np.load(C / "train.npy", mmap_mode="r")
    b = np.load(CACHE / "extra.npy", mmap_mode="r")

    def take(i):
        t, family = i // 33, i % 33
        return torch.from_numpy(np.concatenate([a[t, :, family], b[t, :, family]], -1))

    tiny = take(rng.integers(n * 33, size=2500))
    mu = tiny.mean((0, 1))
    sd = tiny.std((0, 1)).clamp_min(0.06)
    mu[:3] = 0.0
    sd[:3] = 1.0
    model = PeerNet(tiny.shape[-1])
    truth = torch.from_numpy(
        np.nan_to_num(panel.Y[d]).transpose(0, 2, 1).reshape(-1, 54)
    )
    good = torch.from_numpy(panel.V[d, :, 0])
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.017)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.003, total_steps=steps, pct_start=0.1
    )
    for it in range(steps):
        i = np.r_[
            rng.integers(n * 33, size=32), rng.integers((n - 125) * 33, n * 33, size=8)
        ]
        x = take(i)
        y = truth[i]
        keep = good[i // 33]
        h, positive, scale = model(norm(x, mu, sd))
        err = h + x[..., 3] - y
        # A bounded scale term learns conditional dispersion, with a small auxiliary loss.
        sigma = scale.sigmoid() + 0.12
        nll = err.detach().abs() / sigma + sigma.log()
        loss = (
            2 * ((1 + err**2).sqrt() - 1)
            + 0.03 * nll
            + 0.04
            * F.binary_cross_entropy_with_logits(
                positive, (y > 0).float(), reduction="none"
            )
        )
        obj = (loss * keep).sum() / keep.sum()
        opt.zero_grad(set_to_none=True)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    pack = {"params": model.state_dict(), "mu": mu, "sd": sd, "cutoff": day}
    if day == TEST:
        torch.save(pack, OUT / "peers.pt")
    for target in ALL:
        if max(i for i in SNAPSHOTS if i <= target) == day:
            np.save(CACHE / f"{target}_peer.npy", predict(pack, targetx(target)))
    print("peer", day, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    panel.prep()
    for day in SNAPSHOTS:
        fit(day)
