"""Small 2-D mechanism check for DDPM, DDIM and classifier-free guidance.

This is *not* a reproduction of the CIFAR-10 / ImageNet results in the three
papers.  It is a deliberately small experiment on an 8-Gaussian mixture that
makes the three mechanisms visible and verifiable on a CPU:

* DDPM vs. DDIM at the same number of sampling steps (MMD, sample plots);
* DDIM consistency when the initial x_T is fixed;
* classifier-free guidance sweep (w) for a class-conditional model.

Run from this directory:
    python toy_diffusion.py --steps 2000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
SEED = 42
T = 400
N_CLASSES = 8
RADIUS = 1.2
DATA_STD = 0.25


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_gaussians(n_per_class: int = 2500):
    angles = torch.arange(N_CLASSES, dtype=torch.float32) * (2 * math.pi / N_CLASSES)
    centers = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1) * RADIUS
    y = torch.repeat_interleave(torch.arange(N_CLASSES), n_per_class)
    x = centers[y] + DATA_STD * torch.randn(y.shape[0], 2)
    return x.float(), y.long(), centers


def build_schedule():
    betas = torch.linspace(1e-4, 0.02, T)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return betas, alphas, alphas_cumprod


BETAS, ALPHAS, ABAR = build_schedule()


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class NoiseMLP(nn.Module):
    def __init__(self, conditional: bool, hidden: int = 128, t_dim: int = 64, c_dim: int = 16):
        super().__init__()
        self.conditional = conditional
        self.t_dim = t_dim
        self.c_dim = c_dim
        self.time = SinusoidalEmbedding(t_dim)
        in_dim = 2 + t_dim + (c_dim if conditional else 0)
        if conditional:
            self.class_embedding = nn.Embedding(N_CLASSES + 1, c_dim)
            self.null_class = N_CLASSES
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        parts = [x, self.time(t)]
        if self.conditional:
            if c is None:
                c = torch.full((x.shape[0],), self.null_class, device=x.device, dtype=torch.long)
            parts.append(self.class_embedding(c))
        return self.net(torch.cat(parts, dim=1))


def train(model: NoiseMLP, x: torch.Tensor, y: torch.Tensor | None, steps: int, batch: int = 256,
          lr: float = 1e-3, p_uncond: float = 0.1, log_every: int = 500) -> list[float]:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    losses: list[float] = []
    model.train()
    for step in range(steps):
        idx = torch.randint(0, x.shape[0], (batch,))
        x0 = x[idx]
        c = None
        if model.conditional and y is not None:
            c = y[idx].clone()
            if p_uncond > 0:
                drop = torch.rand(batch) < p_uncond
                c[drop] = model.null_class
        tb = torch.randint(0, T, (batch,))
        eps = torch.randn_like(x0)
        ab = ABAR[tb][:, None]
        xt = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * eps
        pred = model(xt, tb, c)
        loss = F.mse_loss(pred, eps)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        if log_every and step % log_every == 0:
            print(f"  step {step:5d}  loss={loss.item():.5f}", flush=True)
    return losses


@torch.no_grad()
def sample(model: NoiseMLP, n: int, steps: int, eta: float, classes: torch.Tensor | None = None,
           guidance: float = 0.0, seed: int = 0, fixed_xT: torch.Tensor | None = None) -> torch.Tensor:
    """Generalized DDPM / DDIM sampler.

    eta=0 gives DDIM, eta=1 gives the DDPM posterior variance.  ``steps`` selects
    a subsequence of the 400 training timesteps; the model is not retrained.
    """
    gen = torch.Generator().manual_seed(seed)
    if fixed_xT is None:
        x = torch.randn(n, 2, generator=gen)
    else:
        x = fixed_xT.clone()
    ts = torch.unique(torch.linspace(T - 1, 0, steps).long(), sorted=True).flip(0)
    if steps <= 0:
        raise ValueError("steps must be positive")
    if classes is None and model.conditional:
        c = torch.randint(0, N_CLASSES, (n,), generator=gen)
    else:
        c = classes
    for i, t in enumerate(ts):
        tb = torch.full((n,), int(t), dtype=torch.long)
        eps = model(x, tb, c)
        if model.conditional and guidance != 0.0:
            null = torch.full((n,), model.null_class, dtype=torch.long)
            eps_u = model(x, tb, null)
            eps = (1.0 + guidance) * eps - guidance * eps_u
        ab_t = ABAR[int(t)]
        t_prev = int(ts[i + 1]) if i + 1 < len(ts) else -1
        ab_prev = ABAR[t_prev] if t_prev >= 0 else torch.tensor(1.0)
        x0 = (x - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t)
        sigma2 = (
            (1.0 - ab_prev)
            / (1.0 - ab_t)
            * (1.0 - ab_t / ab_prev)
        ) * (eta ** 2)
        sigma2 = torch.clamp(sigma2, min=0.0)
        direction = torch.sqrt(torch.clamp(1.0 - ab_prev - sigma2, min=0.0))
        x = torch.sqrt(ab_prev) * x0 + direction * eps
        if sigma2 > 0:
            x = x + torch.sqrt(sigma2) * torch.randn(n, 2, generator=gen)
    return x


def mmd2(x: torch.Tensor, y: torch.Tensor, sigma2: float) -> float:
    x = x.double()
    y = y.double()
    kxx = torch.exp(-((x[:, None, :] - x[None, :, :]) ** 2).sum(-1) / (2.0 * sigma2))
    kyy = torch.exp(-((y[:, None, :] - y[None, :, :]) ** 2).sum(-1) / (2.0 * sigma2))
    kxy = torch.exp(-((x[:, None, :] - y[None, :, :]) ** 2).sum(-1) / (2.0 * sigma2))
    return float(kxx.mean() + kyy.mean() - 2.0 * kxy.mean())


def median_bandwidth(x: torch.Tensor, max_n: int = 2000) -> float:
    x = x[:max_n].double()
    d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
    tri = d2[torch.triu(torch.ones_like(d2, dtype=torch.bool), diagonal=1)]
    return float(torch.median(tri).clamp(min=1e-6))


def nearest_center(points: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    return torch.cdist(points, centers).argmin(dim=1)


def scatter(ax, real: torch.Tensor, gen: torch.Tensor, centers: torch.Tensor, title: str, alpha: float = 0.45):
    ax.scatter(real[:3000, 0].numpy(), real[:3000, 1].numpy(), s=2, c="#d0d0d0", alpha=0.5, linewidths=0)
    labels = nearest_center(gen, centers).numpy()
    ax.scatter(gen[:, 0].numpy(), gen[:, 1].numpy(), s=2, c=labels, cmap="tab10", alpha=alpha, linewidths=0)
    ax.set_title(title, fontsize=9)
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-2.6, 2.6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent / "results"))
    parser.add_argument("--n-eval", type=int, default=1500)
    parser.add_argument("--reuse", action="store_true", help="reuse existing checkpoints, only redo evaluation/figures")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    set_seed(SEED)

    x_data, y_data, centers = make_gaussians()
    # make_gaussians returns samples ordered by class; shuffle so that any
    # prefix is representative of the full 8-class mixture.
    perm = torch.randperm(x_data.shape[0])
    x_data = x_data[perm]
    y_data = y_data[perm]
    sigma2 = median_bandwidth(x_data)
    print(f"data: {x_data.shape}, bandwidth sigma2={sigma2:.6f}, T={T}", flush=True)

    # ---------------- unconditional model: DDPM vs DDIM ----------------
    uncond = NoiseMLP(conditional=False)
    if args.reuse and (out / "uncond.pt").exists():
        print("reusing unconditional checkpoint...", flush=True)
        uncond.load_state_dict(torch.load(out / "uncond.pt", weights_only=True))
        uncond_loss = []
    else:
        print("training unconditional model...", flush=True)
        torch.manual_seed(SEED)
        uncond_loss = train(uncond, x_data, None, args.steps)
        torch.save(uncond.state_dict(), out / "uncond.pt")

    real_eval = x_data[: args.n_eval]
    gen_seed = 1234
    fixed_xT = torch.randn(args.n_eval, 2, generator=torch.Generator().manual_seed(99))
    results = {"ddpm_vs_ddim": [], "eta_sweep": [], "consistency": []}
    for method, eta in [("DDPM", 1.0), ("DDIM", 0.0)]:
        for steps in [10, 20, 50, 100, 200, 400]:
            vals = []
            for rep in range(2):
                g = sample(uncond, args.n_eval, steps, eta=eta, seed=gen_seed + rep)
                vals.append(mmd2(g, real_eval, sigma2))
            results["ddpm_vs_ddim"].append(
                {"method": method, "steps": steps, "mmd2_mean": float(np.mean(vals)), "mmd2_std": float(np.std(vals))}
            )
            print(f"{method} steps={steps:3d} mmd2={np.mean(vals):.6f}", flush=True)

    for eta in [0.0, 0.2, 0.5, 1.0]:
        for steps in [10, 20, 50, 100, 200]:
            vals = []
            for rep in range(2):
                g = sample(uncond, args.n_eval, steps, eta=eta, seed=gen_seed + rep)
                vals.append(mmd2(g, real_eval, sigma2))
            results["eta_sweep"].append(
                {"eta": eta, "steps": steps, "mmd2_mean": float(np.mean(vals)), "mmd2_std": float(np.std(vals))}
            )

    # fixed-xT consistency across DDIM step counts
    for steps in [10, 20, 50, 400]:
        g = sample(uncond, args.n_eval, steps, eta=0.0, fixed_xT=fixed_xT, seed=0)
        results["consistency"].append({"steps": steps, "labels": nearest_center(g, centers).tolist()})
        torch.save(g, out / f"ddim_fixed_{steps}.pt")

    # ---------------- conditional model: CFG sweep ----------------
    cond = NoiseMLP(conditional=True)
    if args.reuse and (out / "cond.pt").exists():
        print("reusing conditional checkpoint...", flush=True)
        cond.load_state_dict(torch.load(out / "cond.pt", weights_only=True))
        cond_loss = []
    else:
        print("training conditional model...", flush=True)
        torch.manual_seed(SEED + 1)
        cond_loss = train(cond, x_data, y_data, args.steps, p_uncond=0.1)
        torch.save(cond.state_dict(), out / "cond.pt")

    # DDIM sample quality for the conditional model without guidance.
    cond_quality = []
    for steps in [10, 20, 50, 100, 200]:
        vals = []
        for rep in range(2):
            c = torch.arange(N_CLASSES).repeat_interleave(args.n_eval // N_CLASSES)
            g = sample(cond, c.numel(), steps, eta=0.0, classes=c, guidance=0.0, seed=gen_seed + rep)
            vals.append(mmd2(g, x_data[: len(c)], sigma2))
        cond_quality.append({"steps": steps, "mmd2_mean": float(np.mean(vals)), "mmd2_std": float(np.std(vals))})
    results["conditional_quality"] = cond_quality

    cfg_rows = []
    cfg_samples = {}
    for w in [0.0, 0.5, 1.0, 2.0, 3.0]:
        vals = []
        stds = []
        accs = []
        for rep in range(2):
            c = torch.arange(N_CLASSES).repeat_interleave(args.n_eval // N_CLASSES)
            g = sample(cond, c.numel(), 100, eta=0.0, classes=c, guidance=w, seed=gen_seed + rep)
            vals.append(mmd2(g, x_data[: len(c)], sigma2))
            # within-class standard deviation, averaged over classes
            sds = []
            acc = []
            for k in range(N_CLASSES):
                gk = g[c == k]
                sds.append(float(gk.std(dim=0).mean()))
                acc.append(float((nearest_center(gk, centers) == k).float().mean()))
            stds.append(float(np.mean(sds)))
            accs.append(float(np.mean(acc)))
        row = {
            "w": w,
            "mmd2_mean": float(np.mean(vals)),
            "mmd2_std": float(np.std(vals)),
            "within_class_std": float(np.mean(stds)),
            "class_accuracy": float(np.mean(accs)),
        }
        cfg_rows.append(row)
        print(f"CFG w={w:.1f} mmd2={row['mmd2_mean']:.6f} std={row['within_class_std']:.4f} acc={row['class_accuracy']:.4f}", flush=True)
    results["cfg"] = cfg_rows

    # save samples for figures (class 0, w sweep)
    for w in [0.0, 1.0, 2.0, 3.0]:
        c = torch.zeros(args.n_eval, dtype=torch.long)
        g = sample(cond, args.n_eval, 100, eta=0.0, classes=c, guidance=w, seed=2024)
        cfg_samples[w] = g

    results["settings"] = {
        "T": T,
        "n_classes": N_CLASSES,
        "radius": RADIUS,
        "data_std": DATA_STD,
        "train_steps": args.steps,
        "n_eval": args.n_eval,
        "final_uncond_loss": float(np.mean(uncond_loss[-100:])) if uncond_loss else None,
        "final_cond_loss": float(np.mean(cond_loss[-100:])) if cond_loss else None,
        "bandwidth_sigma2": sigma2,
    }
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # ---------------- figures ----------------
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.2))
    for row, (method, eta) in enumerate([("DDPM", 1.0), ("DDIM", 0.0)]):
        for col, steps in enumerate([10, 50, 400]):
            g = sample(uncond, 2000, steps, eta=eta, seed=gen_seed)
            scatter(axes[row, col], x_data, g, centers, f"{method}, {steps} steps")
    fig.tight_layout()
    fig.savefig(out / "figures" / "toy_ddpm_ddim_samples.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    for method, eta, color in [("DDPM", 1.0, "#d62728"), ("DDIM", 0.0, "#1f77b4")]:
        rows = [r for r in results["ddpm_vs_ddim"] if r["method"] == method]
        xs = [r["steps"] for r in rows]
        ys = [r["mmd2_mean"] for r in rows]
        axes[0].plot(xs, ys, "o-", label=method, color=color)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("sampling steps S")
    axes[0].set_ylabel("MMD$^2$ (lower is better)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    for eta, color in [(0.0, "#1f77b4"), (0.2, "#2ca02c"), (0.5, "#ff7f0e"), (1.0, "#d62728")]:
        rows = [r for r in results["eta_sweep"] if r["eta"] == eta]
        axes[1].plot([r["steps"] for r in rows], [r["mmd2_mean"] for r in rows], "o-", label=f"$\\eta={eta}$", color=color)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("sampling steps S")
    axes[1].set_ylabel("MMD$^2$")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "toy_ddim_metrics.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.0))
    for ax, steps in zip(axes, [10, 20, 50, 400]):
        g = torch.load(out / f"ddim_fixed_{steps}.pt", weights_only=True)
        scatter(ax, x_data, g, centers, f"DDIM, fixed $x_T$, {steps} steps")
    fig.tight_layout()
    fig.savefig(out / "figures" / "toy_ddim_consistency.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.0))
    real_class0 = x_data[y_data == 0]
    for ax, w in zip(axes, [0.0, 1.0, 2.0, 3.0]):
        ax.scatter(real_class0[:, 0], real_class0[:, 1], s=2, c="#d0d0d0", alpha=0.6, linewidths=0)
        g = cfg_samples[w]
        ax.scatter(g[:, 0], g[:, 1], s=2, c="#1f77b4", alpha=0.5, linewidths=0)
        ax.set_title(f"class-conditioned, w={w:.0f}", fontsize=9)
        ax.set_xlim(0.0, 2.4)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out / "figures" / "toy_cfg_samples.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    ws = [r["w"] for r in cfg_rows]
    axes[0].plot(ws, [r["within_class_std"] for r in cfg_rows], "o-", color="#2ca02c")
    axes[0].set_xlabel("guidance strength w")
    axes[0].set_ylabel("within-class std (diversity)")
    axes[0].grid(alpha=0.3)
    axes[1].plot(ws, [r["mmd2_mean"] for r in cfg_rows], "o-", color="#d62728", label="MMD$^2$")
    axes[1].set_xlabel("guidance strength w")
    axes[1].set_ylabel("MMD$^2$")
    axes[1].grid(alpha=0.3)
    for r in cfg_rows:
        axes[1].annotate(f"{r['class_accuracy']:.2f}", (r["w"], r["mmd2_mean"]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "figures" / "toy_cfg_tradeoff.png", dpi=200)
    plt.close(fig)

    try:
        shown = out.resolve().relative_to(Path(__file__).resolve().parent.parent)
    except ValueError:
        shown = Path(out.name)
    print("saved to", shown, flush=True)


if __name__ == "__main__":
    main()
