import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    def parse_vec(text: str, fallback: list[float]) -> np.ndarray:
        try:
            vals = [float(x.strip()) for x in text.split(",")]
            if len(vals) == len(fallback):
                return np.array(vals, dtype=float)
        except ValueError:
            pass
        return np.array(fallback, dtype=float)

    def orthonormal_basis(vecs: list[np.ndarray]) -> list[np.ndarray]:
        _basis = []
        for _w in vecs:
            _u = _w.copy()
            for _e in _basis:
                _u = _u - np.dot(_u, _e) * _e
            _n = np.linalg.norm(_u)
            if _n > 1e-9:
                _basis.append(_u / _n)
        return _basis

    return mo, np, orthonormal_basis, parse_vec, plt


@app.cell
def _(mo):
    gen_btn = mo.ui.button(
        label="Gen. val.",
        value=0,
        on_click=lambda v: (v or 0) + 1,
    )
    elev = mo.ui.slider(-90, 90, value=22, label="Elevație")
    azim = mo.ui.slider(-180, 180, value=40, label="Azimut")
    return azim, elev, gen_btn


@app.cell
def _(gen_btn, mo, np):
    _v_str, _w1_str, _w2_str = "3, 4, 3", "1, 0, 0.3", "0, 1, -0.4"

    if gen_btn.value and gen_btn.value > 0:
        _rng = np.random.default_rng()
        _v_str = ", ".join(map(str, np.round(_rng.uniform(-4, 4, 3), 1)))
        _w1_str = ", ".join(map(str, np.round(_rng.uniform(-2, 2, 3), 1)))
        _w2_str = ", ".join(map(str, np.round(_rng.uniform(-2, 2, 3), 1)))

    v_in = mo.ui.text(value=_v_str, label="v", full_width=False)
    w1_in = mo.ui.text(value=_w1_str, label="w1", full_width=False)
    w2_in = mo.ui.text(value=_w2_str, label="w2", full_width=False)
    return w1_in, w2_in, v_in


@app.cell
def _(mo):
    sec1 = mo.md(
        r"""
# 1. Definirea produsului scalar

Pentru $u,v\in\mathbb{R}^n$, $\langle u,v\rangle=\sum_{i=1}^{n}u_i v_i$, cu $\|v\|=\sqrt{\langle v,v\rangle}$.

**Proprietăți:**
- **Liniaritate:** $\langle \alpha u+\beta w,v\rangle=\alpha\langle u,v\rangle+\beta\langle w,v\rangle$ &nbsp; (din $\sum_i(\alpha u_i+\beta w_i)v_i=\alpha\sum_i u_i v_i+\beta\sum_i w_i v_i$)
- **Simetrie:** $\langle u,v\rangle=\langle v,u\rangle$
- **Pozitivitate:** $\langle v,v\rangle=\sum_i v_i^2\ge 0$, iar $\langle v,v\rangle=0 \Leftrightarrow v=0$
"""
    )
    sec2 = mo.md(
        r"""
# 2. Studiul ortogonalității vectorilor

$u\perp v \Leftrightarrow \langle u,v\rangle=0$.

**Extindere la subspații:** $v\perp W$ dacă $\langle v,w\rangle=0,\ \forall w\in W$ (echivalent: $v$ este ortogonal pe o bază a lui $W$).

**Baze ortogonale:** baza $\{e_1,\ldots,e_k\}$ a lui $W$ este *ortogonală* dacă $\langle e_i,e_j\rangle=0$ ($i\neq j$) și *ortonormată* dacă în plus $\|e_i\|=1$.
"""
    )
    sec3 = mo.md(
        r"""
# 3. Formula proiecției pe subspații

Pentru $W$ cu baza ortonormată $\{e_1,\ldots,e_k\}$:
$$
\operatorname{proj}_W(v)=\sum_{i=1}^{k}\langle v,e_i\rangle\, e_i
\qquad
\left(\text{în general: } \sum_{i=1}^{k}\frac{\langle v,e_i\rangle}{\langle e_i,e_i\rangle}e_i\right)
$$

**Derivare:** cu $p=\sum c_i e_i$ și condiția $v-p\perp W$, din $\langle v-p,e_j\rangle=0$ rezultă $c_j=\langle v,e_j\rangle$.

**Verificare:** $v=\operatorname{proj}_W(v)+\bigl(v-\operatorname{proj}_W(v)\bigr)$, cu $v-\operatorname{proj}_W(v)\in W^\perp$.
"""
    )
    section4_intro = mo.md(
        r"""
# 4. Construirea descompunerilor ortogonale
$$\forall v \in \mathbb{R}^n, \forall W \text{ s.s.l. cu } dim{W}<n \text{ există o descompunere unică: }
v = v_{\parallel} + v_{\perp}, \qquad v_{\parallel} = \operatorname{proj}_W(v) \in W, \quad v_{\perp} = v - v_{\parallel} \in W^{\perp}, \text{ cu } \langle v_{\parallel},v_{\perp}\rangle=0 \text{ și } \|v\|^2=\|v_{\parallel}\|^2+\|v_{\perp}\|^2$$
"""
    )
    return sec1, sec2, sec3, section4_intro


@app.cell
def _(mo):
    gen2_btn = mo.ui.button(
        label="Gen. val.",
        value=0,
        on_click=lambda v: (v or 0) + 1,
    )
    return (gen2_btn,)


@app.cell
def _(gen2_btn, mo, np):
    _v_str, _w_str = "3, 2", "2, 1"
    if gen2_btn.value and gen2_btn.value > 0:
        _rng = np.random.default_rng()
        _v_str = ", ".join(map(str, np.round(_rng.uniform(-4, 4, 2), 1)))
        _w_str = ", ".join(map(str, np.round(_rng.uniform(-3, 3, 2), 1)))

    v2_in = mo.ui.text(value=_v_str, label="v", full_width=False)
    w2d_in = mo.ui.text(value=_w_str, label="w", full_width=False)
    return v2_in, w2d_in


@app.cell
def _(gen2_btn, mo, np, orthonormal_basis, parse_vec, plt, v2_in, w2d_in):
    _v = parse_vec(v2_in.value, [3.0, 2.0])
    _w = parse_vec(w2d_in.value, [2.0, 1.0])
    _basis = orthonormal_basis([_w])

    _controls = mo.hstack(
        [v2_in.style({"maxWidth": "170px"}), w2d_in.style({"maxWidth": "170px"}), gen2_btn.style({"whiteSpace": "nowrap"})],
        justify="start",
        gap=0.5,
    )

    if not _basis:
        _out = mo.callout(
            mo.md("Baza pentru W este nulă. Alege un vector nenul."),
            kind="danger",
        )
    else:
        _e = _basis[0]
        _proj = np.dot(_v, _e) * _e
        _perp = _v - _proj

        _fig, _ax = plt.subplots(figsize=(6.5, 4.9))
        _lim = max(4.0, float(np.max(np.abs(np.vstack([_v, _proj, _perp, _w])))) * 1.25)

        _t = np.linspace(-_lim * 1.2, _lim * 1.2, 2)
        _ax.plot(
            _t * _e[0],
            _t * _e[1],
            color="#4c78a8",
            lw=2,
            alpha=0.5,
        )

        _ax.quiver(0, 0, *_v, angles="xy", scale_units="xy", scale=1, color="#1f77b4", label=r"$v$")
        _ax.quiver(0, 0, *_proj, angles="xy", scale_units="xy", scale=1, color="#2ca02c", label=r"$\mathrm{proj}_W(v)$")
        _ax.quiver(0, 0, *_perp, angles="xy", scale_units="xy", scale=1, color="#d62728", label=r"$v_\perp$")
        _ax.quiver(0, 0, *_w, angles="xy", scale_units="xy", scale=1, color="#383838", label=r"$w$")
        _ax.plot([_proj[0], _v[0]], [_proj[1], _v[1]], "r--", lw=1.5)

        _ax.set_xlim(-_lim, _lim)
        _ax.set_ylim(-_lim, _lim)
        _ax.set_aspect("equal")
        _ax.grid(True, alpha=0.3)
        _ax.axhline(0, color="k", lw=0.5)
        _ax.axvline(0, color="k", lw=0.5)
        _ax.set_xlabel("X")
        _ax.set_ylabel("Y")
        _ax.legend(loc="upper left")
        plt.close(_fig)

        _math_md = mo.md(
            rf"""
$$
\begin{{gathered}}
v = \operatorname{{proj}}_W(v) + v_\perp, \quad \operatorname{{proj}}_W(v) = \langle v, e \rangle e \\[4pt]
v = \begin{{bmatrix}} {_v[0]:.2f} \\ {_v[1]:.2f} \end{{bmatrix}}, \quad
\operatorname{{proj}}_W(v) = \begin{{bmatrix}} {_proj[0]:.2f} \\ {_proj[1]:.2f} \end{{bmatrix}}, \quad
v_\perp = \begin{{bmatrix}} {_perp[0]:.2f} \\ {_perp[1]:.2f} \end{{bmatrix}} \\[4pt]
\langle \operatorname{{proj}}_W(v),\, v_\perp \rangle = {np.dot(_proj, _perp):.2e} \\[4pt]
\|v\|^2 = {np.dot(_v, _v):.3f} \quad \stackrel{{?}}{{=}} \quad \|\operatorname{{proj}}_W(v)\|^2 + \|v_\perp\|^2 = {np.dot(_proj, _proj) + np.dot(_perp, _perp):.3f}
\end{{gathered}}
$$
"""
        )
        _out = mo.vstack([_fig, _math_md], gap=0.2)

    page3 = mo.vstack(
        [
            mo.md(r"### Proiecție în $\mathbb{R}^2$ (pe o dreaptă)"),
            _controls,
            _out,
        ],
        gap=0.35,
    )
    return (page3,)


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
    _v = parse_vec(v_in.value, [3.0, 4.0, 3.0])
    _w1 = parse_vec(w1_in.value, [1.0, 0.0, 0.3])
    _w2 = parse_vec(w2_in.value, [0.0, 1.0, -0.4])

    _basis = orthonormal_basis([_w1, _w2])

    _controls = mo.vstack(
        [
            mo.hstack(
                [
                    v_in.style({"maxWidth": "165px"}),
                    w1_in.style({"maxWidth": "165px"}),
                    w2_in.style({"maxWidth": "165px"}),
                    gen_btn.style({"whiteSpace": "nowrap"}),
                ],
                justify="start",
                gap=0.4,
            ),
            mo.hstack([elev, azim], justify="start", gap=1.0),
        ],
        gap=0.25,
    )

    if not _basis:
        _out = mo.callout(mo.md("Baza pentru W este nulă. Alege vectori nenuli."), kind="danger")
    else:
        _proj = sum(np.dot(_v, _e) * _e for _e in _basis)
        _perp = _v - _proj

        _fig = plt.figure(figsize=(6.5, 4.9))
        _ax = _fig.add_subplot(111, projection="3d")
        _lim = max(4.0, float(np.max(np.abs(np.vstack([_v, _proj, _perp])))) * 1.25)

        _s = np.linspace(-_lim * 0.85, _lim * 0.85, 10)
        _S, _T = np.meshgrid(_s, _s)
        _P = _S[..., None] * _basis[0] + _T[..., None] * _basis[1]
        _ax.plot_surface(_P[..., 0], _P[..., 1], _P[..., 2], alpha=0.18, color="#4c78a8")

        _ax.quiver(0, 0, 0, *_v, color="#1f77b4", lw=2.4, label=r"$v$")
        _ax.quiver(0, 0, 0, *_proj, color="#2ca02c", lw=2.4, label=r"$\mathrm{proj}_W(v)$")
        _ax.quiver(0, 0, 0, *_perp, color="#d62728", lw=2.0, label=r"$v_\perp$")
        _ax.quiver(0, 0, 0, *_w1, color="#383838", lw=2.4, label=r"$w_1$")
        _ax.quiver(0, 0, 0, *_w2, color="#383838", lw=2.4, label=r"$w_2$")
        _ax.plot([_proj[0], _v[0]], [_proj[1], _v[1]], [_proj[2], _v[2]], "r--", lw=1.5)

        _ax.set_xlim(-_lim, _lim)
        _ax.set_ylim(-_lim, _lim)
        _ax.set_zlim(-_lim, _lim)
        _ax.set_xlabel("X")
        _ax.set_ylabel("Y")
        _ax.set_zlabel("Z")
        _ax.view_init(elev=elev.value, azim=azim.value)
        _ax.legend(loc="upper left")
        plt.close(_fig)

        _math_md = mo.md(
            rf"""
$$
\begin{{gathered}}
v = \operatorname{{proj}}_W(v) + v_\perp, \quad \operatorname{{proj}}_W(v) = \sum_{{i}} \langle v, e_i \rangle e_i \\[4pt]
v = \begin{{bmatrix}} {_v[0]:.2f} \\ {_v[1]:.2f} \\ {_v[2]:.2f} \end{{bmatrix}}, \quad
\operatorname{{proj}}_W(v) = \begin{{bmatrix}} {_proj[0]:.2f} \\ {_proj[1]:.2f} \\ {_proj[2]:.2f} \end{{bmatrix}}, \quad
v_\perp = \begin{{bmatrix}} {_perp[0]:.2f} \\ {_perp[1]:.2f} \\ {_perp[2]:.2f} \end{{bmatrix}} \\[4pt]
\langle \operatorname{{proj}}_W(v),\, v_\perp \rangle = {np.dot(_proj, _perp):.2e} \\[4pt]
\|v\|^2 = {np.dot(_v, _v):.3f} \quad \stackrel{{?}}{{=}} \quad \|\operatorname{{proj}}_W(v)\|^2 + \|v_\perp\|^2 = {np.dot(_proj, _proj) + np.dot(_perp, _perp):.3f}
\end{{gathered}}
$$
"""
        )
        _out = mo.vstack([_fig, _math_md], gap=0.2)

    page4 = mo.vstack(
        [
            mo.md(r"### Proiecție în $\mathbb{R}^3$ (pe un plan)"),
            _controls,
            _out,
        ],
        gap=0.35,
    )
    return (page4,)


@app.cell
def _(mo, page3, page4, sec1, sec2, sec3, section4_intro):
    _page_style = {
        "maxWidth": "1200px",
        "width": "100%",
        "margin": "0 auto",
        "fontSize": "1.1rem",
        "lineHeight": "1.75",
        "padding": "1.5rem 1rem",
    }

    _sec4 = mo.vstack(
        [
            section4_intro,
            mo.hstack([page3, page4], widths=[1, 1], gap=1.5, align="start"),
        ],
        gap=1.0,
    ).style({"width": "100%", "padding": "1rem 0.5rem"})

    mo.ui.tabs(
        {
            "1. Produs scalar": mo.vstack([sec1], gap=1).style(_page_style),
            "2. Ortogonalitate": mo.vstack([sec2], gap=1).style(_page_style),
            "3. Proiecție": mo.vstack([sec3], gap=1).style(_page_style),
            "4. Descompuneri ortogonale": _sec4,
        }
    )
    return


if __name__ == "__main__":
    app.run()
