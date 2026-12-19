"""Compact graph message passing and hurdle regression, with a direct auxiliary head."""

import sys, time
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
import features as f
from features import C, ALL, TEST

torch.set_num_threads(1)


class Peer(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.store = nn.Embedding(54, 4)
        self.family = nn.Embedding(33, 6)
        self.local = nn.Sequential(
            nn.Linear(n - 2 + 10, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU()
        )
        self.qk = nn.Linear(32, 16)
        self.val = nn.Linear(32, 12)
        self.finish = nn.Sequential(nn.Linear(44, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, x, anchor):
        h = self.local(
            torch.cat(
                (
                    x[..., 2:],
                    self.store(x[..., 0].long()),
                    self.family(x[..., 1].long()),
                ),
                dim=-1,
            )
        )
        q, k = self.qk(h).chunk(2, -1)
        w = (q @ k.transpose(-1, -2) / 8**0.5).softmax(-1)
        logit, shift, raw = self.finish(torch.cat((h, w @ self.val(h)), dim=-1)).unbind(
            -1
        )
        positive = F.softplus(anchor + shift)
        return logit, positive, logit.sigmoid() * positive, anchor + raw


def groups(x):
    # Forecast date × family forms one graph with the 54 stores as vertices.
    return torch.from_numpy(x.swapaxes(1, 2).reshape(-1, 54, x.shape[-1]).copy())


def restore(x):
    return x.numpy().reshape(16, 33, 54).transpose(0, 2, 1).clip(0)


def run(day):
    start = time.time()
    torch.manual_seed(820)
    days = np.load(C / "days.npy")
    dates = days[days <= f.ix(day)]
    values = np.load(C / "train.npy", mmap_mode="r")[: len(dates)]
    x = groups(values)
    y = groups(f.Z[dates, ..., None]).squeeze(-1)
    active = groups(
        np.broadcast_to(f.Z[dates].sum(-1, keepdims=True) > 0, f.Z[dates].shape)[
            ..., None
        ]
    ).squeeze(-1)
    vx = groups(np.load(C / f"{day}_X.npy"))
    a = x[:, :, 4].clone()
    va = vx[:, :, 4].clone()
    mu = x.mean((0, 1))
    sd = x.std((0, 1)).clamp_min(0.04)
    mu[:2] = 0
    sd[:2] = 1
    for z in [x, vx]:
        z.sub_(mu).div_(sd)
        z[..., 2:].clamp_(-6, 6)
    model = Peer(x.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.005)
    for epoch in range(7):
        if epoch == 5:
            opt.param_groups[0]["lr"] = 0.001
        # Each step samples whole date-family graphs, never future labels.
        for i in torch.randperm(len(x))[:4096].split(64):
            logits, pos, mean, raw = model(x[i], a[i])
            truth = y[i]
            mask = active[i]
            on = truth > 0
            obj = (
                (mean - truth).square()
                + 0.6 * (raw - truth).square()
                + 0.25
                * F.binary_cross_entropy_with_logits(
                    logits, on.float(), reduction="none"
                )
                + 0.2 * on * (pos - truth).square()
            )
            loss = (obj * mask).sum() / mask.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
    model.eval()
    with torch.no_grad():
        logits, pos, mean, raw = model(vx, va)
        for key, p in [
            ("nn", mean),
            ("direct", raw),
            ("pos", pos),
            ("prob", logits.sigmoid()),
        ]:
            np.save(C / f"{day}_{key}.npy", restore(p))
    if day == TEST:
        torch.save(dict(state=model.state_dict(), mu=mu, sd=sd), C / "network.pt")
    print("NN", day, len(dates), round(time.time() - start, 2), flush=True)


if __name__ == "__main__":
    f.init()
    for d in sys.argv[1:] or ALL:
        run(d)
