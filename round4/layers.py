"""Corrections in natural log space. Day one, new stores and isolated low-coverage dates inherit V3."""

import demand
import numpy as np
from patterns import eligible
from study import CACHE, v3


def components(day, z, store, hurdle, cycle):
    k = len(z)
    active = eligible(day, k)
    # An aggregate sales surprise matters less for almost-inactive families.
    beta = np.clip(z * 0.6, 0, 1)
    beta[:, :, 20] = 0
    beta[:, :, 22] *= 0.5
    beta[:, :, 31] *= 0.3
    core = store[:k, :, 0] - z[:, :, demand.CORE].mean(2)
    broad = store[:k, :, 1] - z[:, :, demand.SECOND].mean(2)
    common = (
        np.stack([core, broad], -1)[:, :, None, :].clip(-0.28, 0.28) * beta[..., None]
    )
    direct = (hurdle[:k] - z[..., None]).clip(-0.85, 0.85)
    return np.concatenate([common, direct, cycle], -1) * active[..., None]


def load(day, seeds=(46, 105)):
    z = v3(day)

    def get(name):
        return np.load(CACHE / f"{day}_{name}.npy")

    return z, components(
        day,
        z,
        get("store"),
        np.mean([get(f"hurdle{i}") for i in seeds], 0),
        get("cycle"),
    )
