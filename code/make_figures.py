#!/usr/bin/env python3
"""Figures for 'LLM AI from the least mathematics'.

Uses numpy and matplotlib only. Run from this folder:
    python3 make_figures.py

Writes four PNG figures to ../figures/ in a clean academic light style
(white ground, navy/crimson/green palette, no top/right spines, high DPI).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(OUT, exist_ok=True)

C1 = "#1f4e79"   # deep navy
C2 = "#c0392b"   # muted crimson
C3 = "#2e7d32"   # forest green
C4 = "#c97a16"   # warm ochre
G = "#888888"    # neutral grey
GL = "#d9d9d9"   # light grey

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "font.family": "DejaVu Sans",
})


def clean_axes(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")


def make_fig1_rope():
    """Fig 1: 2D RoPE rotation geometry and multi-frequency relative kernel."""
    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(7.4, 3.05), gridspec_kw={"width_ratios": [1.0, 1.35]}
    )

    # Panel A: 2D rotation plane
    th = np.linspace(0, 2 * np.pi, 400)
    ax0.plot(np.cos(th), np.sin(th), color=GL, lw=1.2)
    ax0.axhline(0, color="#eeeeee", lw=0.8)
    ax0.axvline(0, color="#eeeeee", lw=0.8)

    # Base vectors q and k on unit circle
    phi_q, phi_k = np.deg2rad(15), np.deg2rad(42)
    m_ang, n_ang = np.deg2rad(35), np.deg2rad(105)
    a_q = phi_q + m_ang   # 50 deg
    a_k = phi_k + n_ang   # 147 deg

    # Unrotated faint reference vectors
    ax0.annotate("", xy=(np.cos(phi_q), np.sin(phi_q)), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color=G, lw=1.0, ls="--"))
    ax0.annotate("", xy=(np.cos(phi_k), np.sin(phi_k)), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color=G, lw=1.0, ls="--"))
    ax0.text(1.07 * np.cos(phi_q), 1.07 * np.sin(phi_q) - 0.04, "q", color=G, fontsize=8.5)
    ax0.text(1.09 * np.cos(phi_k), 1.09 * np.sin(phi_k), "k", color=G, fontsize=8.5)

    # Rotated vectors R_m q and R_n k
    ax0.annotate("", xy=(np.cos(a_q), np.sin(a_q)), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color=C1, lw=2.2))
    ax0.annotate("", xy=(np.cos(a_k), np.sin(a_k)), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color=C2, lw=2.2))
    ax0.text(1.13 * np.cos(a_q) + 0.04, 1.13 * np.sin(a_q) + 0.02,
             r"$R_m q$", color=C1, fontsize=9, fontweight="bold", ha="center")
    ax0.text(1.18 * np.cos(a_k) - 0.04, 1.18 * np.sin(a_k) + 0.04,
             r"$R_n k$", color=C2, fontsize=9, fontweight="bold", ha="center")

    # Relative angle arc between R_m q and R_n k
    arc = Arc((0, 0), 0.72, 0.72, angle=0,
              theta1=np.rad2deg(a_q), theta2=np.rad2deg(a_k),
              color=C3, lw=1.6)
    ax0.add_patch(arc)
    mid = 0.5 * (a_q + a_k)
    ax0.text(0.56 * np.cos(mid) - 0.04, 0.56 * np.sin(mid) + 0.14,
             r"$(n-m)\theta + \Delta\phi$", color=C3, fontsize=8, ha="center")

    ax0.set_xlim(-1.35, 1.35)
    ax0.set_ylim(-1.22, 1.32)
    ax0.set_aspect("equal")
    ax0.axis("off")
    ax0.set_title("(a) One 2D RoPE plane ($SO(2)$)", pad=6)

    # Panel B: Multi-frequency kernel across relative offset Delta = n - m
    d = 64
    base = 10000.0
    j = np.arange(d // 2)
    thetas = base ** (-2.0 * j / d)
    delta = np.linspace(0, 200, 800)
    kernel = np.cos(np.outer(delta, thetas)).mean(axis=1)

    ax1.axhline(0, color=GL, lw=0.9)
    ax1.plot(delta, np.cos(delta * thetas[0]), color="#bbbbbb", lw=0.8, ls=":",
             label=r"fast plane ($j=0$)")
    ax1.plot(delta, np.cos(delta * thetas[14]), color=C3, lw=1.3, ls="--",
             label=r"slow plane ($j=14$)")
    ax1.plot(delta, kernel, color=C1, lw=2.1,
             label=r"mean over $d/2=32$ planes")
    ax1.set_xlabel(r"relative token distance $\Delta = n - m$")
    ax1.set_ylabel(r"mean cosine $\frac{2}{d}\sum_j \cos(\Delta\theta_j)$")
    ax1.set_xlim(0, 200)
    ax1.set_ylim(-1.08, 1.12)
    ax1.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92,
               loc="lower right")
    clean_axes(ax1)
    ax1.set_title("(b) Multi-frequency decay with distance", pad=6)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig1_rope_rotation.png"),
                dpi=240, bbox_inches="tight", pad_inches=0.10)
    plt.close()


def make_fig2_attention():
    """Fig 2: Logit standard deviation scaling and softmax entropy collapse."""
    rng = np.random.default_rng(2026)
    dks = np.array([8, 16, 32, 64, 128, 256, 512])
    n_pairs = 4000
    seq_len = 32
    n_q = 400

    std_raw, std_scl = [], []
    ent_raw, ent_scl = [], []

    for dk in dks:
        q = rng.standard_normal((n_pairs, dk))
        k = rng.standard_normal((n_pairs, dk))
        dots = np.sum(q * k, axis=1)
        std_raw.append(np.std(dots))
        std_scl.append(np.std(dots / np.sqrt(dk)))

        # Softmax entropy over L = 32 keys
        qs = rng.standard_normal((n_q, dk))
        ks = rng.standard_normal((n_q, seq_len, dk))
        logits = np.einsum("ij,ilj->il", qs, ks)

        def norm_entropy(x):
            x = x - np.max(x, axis=1, keepdims=True)
            e = np.exp(x)
            p = e / np.sum(e, axis=1, keepdims=True)
            h = -np.sum(np.where(p > 1e-15, p * np.log(np.maximum(p, 1e-15)), 0.0), axis=1)
            return float(np.mean(h) / np.log(seq_len))

        ent_raw.append(norm_entropy(logits))
        ent_scl.append(norm_entropy(logits / np.sqrt(dk)))

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.4, 2.95))

    dk_line = np.linspace(8, 512, 300)
    ax0.plot(dk_line, np.sqrt(dk_line), color=C2, lw=1.8, label=r"unscaled theory ($\sqrt{d_k}$)")
    ax0.plot(dks, std_raw, "o", color=C2, ms=4.5)
    ax0.plot(dk_line, np.ones_like(dk_line), color=C1, lw=1.8, label=r"scaled theory ($1.0$)")
    ax0.plot(dks, std_scl, "s", color=C1, ms=4.2)
    ax0.set_xlabel(r"head dimension $d_k$")
    ax0.set_ylabel("logit standard deviation")
    ax0.set_xlim(0, 535)
    ax0.set_ylim(0, 25)
    ax0.legend(frameon=False, loc="upper left")
    clean_axes(ax0)
    ax0.set_title("(a) Dot-product spread grows as $\\sqrt{d_k}$", pad=6)

    ax1.plot(dks, ent_scl, "s-", color=C1, lw=2.0, ms=4.5, label=r"scaled ($q^\top k / \sqrt{d_k}$)")
    ax1.plot(dks, ent_raw, "o-", color=C2, lw=2.0, ms=4.5, label=r"unscaled ($q^\top k$)")
    ax1.axhspan(0.0, 0.22, color="#fdecea", zorder=0)
    ax1.text(335, 0.11, "saturated softmax\n(vanishing gradients)", color=C2,
             fontsize=7.8, ha="center", va="bottom")
    ax1.set_xlabel(r"head dimension $d_k$")
    ax1.set_ylabel(r"normalized entropy $H / \ln L$")
    ax1.set_xlim(0, 535)
    ax1.set_ylim(0.0, 1.05)
    ax1.legend(frameon=False, loc="center right")
    clean_axes(ax1)
    ax1.set_title(r"(b) Softmax collapse without scaling ($L=32$)", pad=6)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig2_attention_variance.png"),
                dpi=240, bbox_inches="tight", pad_inches=0.10)
    plt.close()


def make_fig3_scaling():
    """Fig 3: Chinchilla compute-optimal iso-FLOP curves and Lagrange frontier."""
    E, A, B, alpha, beta = 1.69, 406.4, 410.7, 0.34, 0.28

    def loss_nd(n, d):
        return E + A * (n ** (-alpha)) + B * (d ** (-beta))

    def opt_nd(c):
        n_opt = ((alpha * A / (beta * B)) * ((c / 6.0) ** beta)) ** (1.0 / (alpha + beta))
        d_opt = c / (6.0 * n_opt)
        return n_opt, d_opt

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.4, 3.0))

    # Panel A: iso-FLOP curves
    budgets = [1e20, 1e21, 1e22, 1e23]
    colors = ["#8fb1d4", "#5486b8", C1, "#0d2a47"]
    opt_ns, opt_ls = [], []

    for c, col in zip(budgets, colors):
        n_opt, d_opt = opt_nd(c)
        l_opt = loss_nd(n_opt, d_opt)
        opt_ns.append(n_opt)
        opt_ls.append(l_opt)
        n_grid = np.geomspace(n_opt / 12.0, n_opt * 12.0, 250)
        d_grid = c / (6.0 * n_grid)
        ax0.plot(n_grid / 1e9, loss_nd(n_grid, d_grid), color=col, lw=1.8,
                 label=r"$C = 10^{%d}$ FLOPs" % int(np.log10(c)))
        ax0.plot(n_opt / 1e9, l_opt, "o", color=C2, ms=5, zorder=5)

    # Envelope through exact Lagrange minima
    c_env = np.geomspace(5e19, 2e23, 200)
    n_env, d_env = opt_nd(c_env)
    ax0.plot(n_env / 1e9, loss_nd(n_env, d_env), color=C2, lw=1.4, ls="--",
             label="Lagrange optimum")

    ax0.set_xscale("log")
    ax0.set_xlabel("model parameters $N$ (billions)")
    ax0.set_ylabel("predicted cross-entropy loss $L(N, D)$")
    ax0.set_xlim(0.03, 240)
    ax0.set_ylim(1.94, 2.78)
    ax0.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92,
               loc="upper right", fontsize=7.6)
    clean_axes(ax0)
    ax0.set_title("(a) Iso-FLOP curves ($C = 6ND$)", pad=6)

    # Panel B: Optimal N(C) and D(C) vs compute C
    c_grid = np.geomspace(1e19, 1e24, 200)
    n_app3, d_app3 = opt_nd(c_grid)
    # Symmetric equal-exponent reference (alpha = beta => D = 20 N, N = sqrt(C/120))
    n_sym = np.sqrt(c_grid / 120.0)
    d_sym = 20.0 * n_sym

    ax1.loglog(c_grid, d_app3 / 1e9, color=C1, lw=2.0, label=r"tokens $D_{\mathrm{opt}} \propto C^{0.55}$ (fit)")
    ax1.loglog(c_grid, n_app3 / 1e9, color=C2, lw=2.0, label=r"params $N_{\mathrm{opt}} \propto C^{0.45}$ (fit)")
    ax1.loglog(c_grid, d_sym / 1e9, color=C1, lw=1.2, ls=":", label=r"symmetric $D = 20N$ ($C^{0.50}$)")
    ax1.loglog(c_grid, n_sym / 1e9, color=C2, lw=1.2, ls=":")
    ax1.set_xlabel("training compute budget $C$ (FLOPs)")
    ax1.set_ylabel("optimal scale (billions)")
    ax1.set_xlim(1e19, 1e24)
    ax1.set_ylim(0.15, 3e4)
    ax1.legend(frameon=False, loc="upper left", fontsize=7.5)
    clean_axes(ax1)
    ax1.set_title("(b) Optimal allocation $N_{\\mathrm{opt}}, D_{\\mathrm{opt}}$", pad=6)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig3_scaling_laws.png"),
                dpi=240, bbox_inches="tight", pad_inches=0.10)
    plt.close()


def make_fig4_distill_quant():
    """Fig 4: Temperature-scaled softmax distillation and INT4/INT8 quantization SQNR."""
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.4, 3.0))

    # Panel A: Softmax across temperatures T
    logits = np.array([2.6, 1.4, 0.7, 0.0, -0.6, -1.2])
    tokens = ["t1", "t2", "t3", "t4", "t5", "t6"]
    x = np.arange(len(tokens))
    temps = [0.5, 1.0, 2.0, 5.0]
    t_colors = ["#0d2a47", C1, C3, C4]
    width = 0.19

    for idx, (temp, col) in enumerate(zip(temps, t_colors)):
        s = logits / temp
        e = np.exp(s - np.max(s))
        p = e / np.sum(e)
        ax0.bar(x + (idx - 1.5) * width, p, width=width, color=col,
                label=f"T = {temp:g}", edgecolor="white", linewidth=0.4)

    ax0.set_xticks(x)
    ax0.set_xticklabels(tokens)
    ax0.set_xlabel("candidate tokens (sorted by teacher logit)")
    ax0.set_ylabel("softmax probability")
    ax0.set_ylim(0, 0.98)
    ax0.legend(frameon=False, loc="upper right", ncol=2, fontsize=7.6)
    clean_axes(ax0)
    ax0.set_title("(a) Softening teacher logits with $T > 1$", pad=6)

    # Panel B: Quantization SQNR vs bit width
    rng = np.random.default_rng(99)
    n = 4096
    w_gauss = rng.standard_normal(n)
    w_out = w_gauss.copy()
    w_out[::200] = np.where((np.arange(0, n, 200) // 200) % 2 == 0, 10.0, -10.0)

    def sqnr(weights, bits, group_size):
        qmax = (1 << (bits - 1)) - 1
        blocks = weights.reshape(-1, group_size)
        amax = np.max(np.abs(blocks), axis=1, keepdims=True)
        scale = np.where(amax > 0, amax / qmax, 1.0)
        q = np.clip(np.round(blocks / scale), -qmax, qmax)
        w_hat = (q * scale).reshape(-1)
        return 10.0 * np.log10(np.sum(weights ** 2) / np.sum((weights - w_hat) ** 2))

    bits_list = [2, 3, 4, 5, 6, 8]
    g_tensor = [sqnr(w_gauss, b, n) for b in bits_list]
    o_tensor = [sqnr(w_out, b, n) for b in bits_list]
    o_g64 = [sqnr(w_out, b, 64) for b in bits_list]

    # Reference 6.02 dB/bit line anchored at Gaussian INT8
    b_arr = np.array(bits_list, dtype=float)
    ref_line = g_tensor[-1] + 6.0206 * (b_arr - 8.0)

    ax1.plot(bits_list, ref_line, color=G, ls=":", lw=1.2, label="6.02 dB/bit slope")
    ax1.plot(bits_list, g_tensor, "s-", color=C1, lw=1.9, ms=4.5, label="Gaussian (per-tensor)")
    ax1.plot(bits_list, o_g64, "^-", color=C3, lw=1.9, ms=5.0, label="outliers (group g=64)")
    ax1.plot(bits_list, o_tensor, "o-", color=C2, lw=1.9, ms=4.5, label="outliers (per-tensor)")
    ax1.axvline(4, color=GL, lw=1.0, ls="--")
    ax1.text(4.12, 3.0, "INT4", color=G, fontsize=7.8)
    ax1.set_xticks(bits_list)
    ax1.set_xlabel("quantization precision (bits)")
    ax1.set_ylabel("SQNR (dB)")
    ax1.set_ylim(0, 46)
    ax1.legend(frameon=False, loc="upper left", fontsize=7.4)
    clean_axes(ax1)
    ax1.set_title("(b) Group-wise scaling rescues INT4", pad=6)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig4_distillation_quantization.png"),
                dpi=240, bbox_inches="tight", pad_inches=0.10)
    plt.close()


def main():
    make_fig1_rope()
    make_fig2_attention()
    make_fig3_scaling()
    make_fig4_distill_quant()
    print("Generated 4 figures in", OUT)


if __name__ == "__main__":
    main()
