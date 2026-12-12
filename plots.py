import matplotlib.pyplot as plt
import numpy as np


def make_r2_projection_plot(v: np.ndarray, w: np.ndarray, e: np.ndarray):
    proj = np.dot(v, e) * e
    perp = v - proj

    fig, ax = plt.subplots(figsize=(6.5, 4.9))
    lim = max(4.0, float(np.max(np.abs(np.vstack([v, proj, perp, w])))) * 1.25)

    t = np.linspace(-lim * 1.2, lim * 1.2, 2)
    ax.plot(t * e[0], t * e[1], color="#4c78a8", lw=2, alpha=0.5)

    ax.quiver(0, 0, *v, angles="xy", scale_units="xy", scale=1, color="#1f77b4", label=r"$v$")
    ax.quiver(0, 0, *proj, angles="xy", scale_units="xy", scale=1, color="#2ca02c", label=r"$\mathrm{proj}_W(v)$")
    ax.quiver(0, 0, *perp, angles="xy", scale_units="xy", scale=1, color="#d62728", label=r"$v_\perp$")
    ax.quiver(0, 0, *w, angles="xy", scale_units="xy", scale=1, color="#383838", label=r"$w$")
    ax.plot([proj[0], v[0]], [proj[1], v[1]], "r--", lw=1.5)

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.legend(loc="upper left")
    plt.close(fig)
    return fig, proj, perp


def make_r3_projection_plot(v: np.ndarray, w1: np.ndarray, w2: np.ndarray, basis: list[np.ndarray], elev: float, azim: float):
    proj = sum((np.dot(v, e) * e for e in basis), start=np.zeros_like(v))
    perp = v - proj

    fig = plt.figure(figsize=(6.5, 4.9))
    ax = fig.add_subplot(111, projection="3d")
    lim = max(4.0, float(np.max(np.abs(np.vstack([v, proj, perp])))) * 1.25)

    s = np.linspace(-lim * 0.85, lim * 0.85, 10)
    S, T = np.meshgrid(s, s)
    P = S[..., None] * basis[0] + T[..., None] * basis[1]
    ax.plot_surface(P[..., 0], P[..., 1], P[..., 2], alpha=0.18, color="#4c78a8")

    ax.quiver(0, 0, 0, *v, color="#1f77b4", lw=2.4, label=r"$v$")
    ax.quiver(0, 0, 0, *proj, color="#2ca02c", lw=2.4, label=r"$\mathrm{proj}_W(v)$")
    ax.quiver(0, 0, 0, *perp, color="#d62728", lw=2.0, label=r"$v_\perp$")
    ax.quiver(0, 0, 0, *w1, color="#383838", lw=2.4, label=r"$w_1$")
    ax.quiver(0, 0, 0, *w2, color="#383838", lw=2.4, label=r"$w_2$")
    ax.plot([proj[0], v[0]], [proj[1], v[1]], [proj[2], v[2]], "r--", lw=1.5)

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.view_init(elev=elev, azim=azim)
    ax.legend(loc="upper left")
    plt.close(fig)
    return fig, proj, perp


def make_signal_projection_plot(t_plot, y_plot, y_proj, y_clean_plot=None, show=None):
    fig, ax = plt.subplots(figsize=(13, 4.8), dpi=160)
    labels = {
        "y": "y (observat)",
        "s": "s (semnal real)",
        "s_hat": "ŝ = proj_W(y)",
        "eroare": "ŝ - s (eroare)",
        "reziduu": "r = y - ŝ (reziduu)",
    }
    show = set(show) if show is not None else set(labels.values())

    if labels["y"] in show:
        if y_clean_plot is not None:
            ax.plot(t_plot, y_plot, color="gray", lw=1.0, alpha=0.45, label=labels["y"])
        else:
            ax.plot(t_plot, y_plot, color="black", lw=1.0, alpha=0.5, label=labels["y"])

    if labels["s"] in show and y_clean_plot is not None:
        ax.plot(t_plot, y_clean_plot, color="black", lw=1.4, alpha=0.9, label=labels["s"])

    if y_proj is not None:
        if labels["s_hat"] in show:
            ax.plot(t_plot, y_proj, color="#d62728", lw=1.8, label=labels["s_hat"])
        if y_clean_plot is not None:
            if labels["eroare"] in show:
                err_line = y_proj - y_clean_plot
                ax.plot(t_plot, err_line, color="#2ca02c", lw=1.2, alpha=0.8, label=labels["eroare"])
            if labels["reziduu"] in show:
                residual = y_plot - y_proj
                ax.plot(t_plot, residual, color="#ff7f0e", lw=1.0, alpha=0.7, label=labels["reziduu"])
        else:
            if labels["reziduu"] in show:
                err_line = y_plot - y_proj
                ax.plot(t_plot, err_line, color="#2ca02c", lw=1.2, alpha=0.8, label=labels["reziduu"])

    ax.set_xlabel("t")
    ax.set_ylabel("valoare")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    plt.close(fig)
    return fig


def make_basis_plot(t_dense, A_dense, labels):
    fig, ax = plt.subplots(figsize=(13, 5.5), dpi=140)
    for i in range(A_dense.shape[1]):
        ax.plot(t_dense, A_dense[:, i], lw=1.8, label=labels[i])
    ax.set_xlabel("t")
    ax.set_ylabel("valoare")
    ax.set_title("Vectorii (funcțiile) bazei subspațiului W pe intervalul de timp")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    plt.close(fig)
    return fig
