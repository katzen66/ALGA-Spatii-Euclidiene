import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    def parse_vec(text: str, fallback: list[float]) -> np.ndarray:
        try:
            vals = [float(x.strip()) for x in text.split(",")]
            if len(vals) == 3:
                return np.array(vals, dtype=float)
        except ValueError:
            pass
        return np.array(fallback, dtype=float)

    def orthonormal_basis(vecs: list[np.ndarray]) -> list[np.ndarray]:
        basis = []
        for w in vecs:
            u = w.copy()
            for e in basis:
                u = u - np.dot(u, e) * e
            n = np.linalg.norm(u)
            if n > 1e-9:
                basis.append(u / n)
        return basis

    return json, mo, np, orthonormal_basis, parse_vec, plt


@app.cell
def _(mo):
    gen_btn = mo.ui.button(
        label="Generează valori",
        value=0,
        on_click=lambda v: (v or 0) + 1,
    ) 
    elev = mo.ui.slider(-90, 90, value=22, label="Elevație")
    azim = mo.ui.slider(-180, 180, value=40, label="Azimut")
    return azim, elev, gen_btn


@app.cell
def _(gen_btn, json, mo, np):
    v_str, w1_str, w2_str = "3, 4, 3", "1, 0, 0.3", "0, 1, -0.4"

    if gen_btn.value and gen_btn.value > 0:
        rng = np.random.default_rng()
        v_str = ", ".join(map(str, np.round(rng.uniform(-4, 4, 3), 1)))
        w1_str = ", ".join(map(str, np.round(rng.uniform(-2, 2, 3), 1)))
        w2_str = ", ".join(map(str, np.round(rng.uniform(-2, 2, 3), 1)))
 
    v_in = mo.ui.text(value=v_str, label="v")
    w1_in = mo.ui.text(value=w1_str, label="w1")
    w2_in = mo.ui.text(value=w2_str, label="w2")
    return w1_in, w2_in, v_in


@app.cell
def _(
    azim,
    elev,
    gen_btn,
    mo,
    np,
    orthonormal_basis,
    parse_vec,
    plt,
    w1_in,
    w2_in,
    v_in,
):
    v = parse_vec(v_in.value, [3.0, 4.0, 3.0])
    w1 = parse_vec(w1_in.value, [1.0, 0.0, 0.3])
    w2 = parse_vec(w2_in.value, [0.0, 1.0, -0.4])

    basis = orthonormal_basis([w1, w2])

    controls = mo.vstack(
        [
            mo.md("### Valori & Unghi 3D"),
            gen_btn,
            v_in,
            w1_in,
            w2_in,
            elev,
            azim,
        ],
        gap=0.5,
    )

    if not basis:
        out = mo.callout(mo.md("Baza pentru W este nulă. Alege vectori nenuli."), kind="danger")
    else:
        proj = sum(np.dot(v, e) * e for e in basis)
        perp = v - proj

        fig = plt.figure(figsize=(6.5, 5.5))
        ax = fig.add_subplot(111, projection="3d")
        lim = max(4.0, float(np.max(np.abs(np.vstack([v, proj, perp])))) * 1.25)

        if len(basis) == 2:
            s = np.linspace(-lim * 0.85, lim * 0.85, 10)
            S, T = np.meshgrid(s, s)
            P = S[..., None] * basis[0] + T[..., None] * basis[1]
            ax.plot_surface(P[..., 0], P[..., 1], P[..., 2], alpha=0.18, color="#4c78a8")
        else:
            t = np.linspace(-lim * 0.9, lim * 0.9, 2)
            L = t[:, None] * basis[0]
            ax.plot(L[:, 0], L[:, 1], L[:, 2], color="#4c78a8", lw=2, alpha=0.6, label="W")

        ax.quiver(0, 0, 0, *v, color="#1f77b4", lw=2.4, label=r"$v$")
        ax.quiver(0, 0, 0, *proj, color="#2ca02c", lw=2.4, label=r"$\mathrm{proj}_W(v)$")
        ax.quiver(0, 0, 0, *perp, color="#d62728", lw=2.0, label=r"$v_\perp$")
        ax.plot([proj[0], v[0]], [proj[1], v[1]], [proj[2], v[2]], "r--", lw=1.5)

        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.view_init(elev=elev.value, azim=azim.value)
        ax.legend(loc="upper left")
        plt.close(fig)

        math_md = mo.md(
            rf"""
### Calcul și verificare

$$
v = \operatorname{{proj}}_W(v) + v_\perp, \quad \operatorname{{proj}}_W(v) = \sum_{{i}} \langle v, e_i \rangle e_i
$$

$$
v = \begin{{bmatrix}} {v[0]:.2f} \\ {v[1]:.2f} \\ {v[2]:.2f} \end{{bmatrix}}, \quad
\operatorname{{proj}}_W(v) = \begin{{bmatrix}} {proj[0]:.2f} \\ {proj[1]:.2f} \\ {proj[2]:.2f} \end{{bmatrix}}, \quad
v_\perp = \begin{{bmatrix}} {perp[0]:.2f} \\ {perp[1]:.2f} \\ {perp[2]:.2f} \end{{bmatrix}}
$$

$$
\langle \operatorname{{proj}}_W(v),\, v_\perp \rangle = {np.dot(proj, perp):.2e}
$$

$$
\|v\|^2 = {np.dot(v, v):.3f} \quad \stackrel{{?}}{{=}} \quad \|\operatorname{{proj}}_W(v)\|^2 + \|v_\perp\|^2 = {np.dot(proj, proj) + np.dot(perp, perp):.3f}
$$
"""
        )
        out = mo.hstack([fig, math_md], widths=[1.15, 1.0], align="start")

    mo.vstack(
        [
            mo.md("# 4. Decompoziție ortogonală în $\\mathbb{R}^3$"),
            mo.hstack([controls, out], widths=[0.28, 1.0], align="start"),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
