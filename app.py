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
        label="Generează valori",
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

    v_in = mo.ui.text(value=_v_str, label="v")
    w1_in = mo.ui.text(value=_w1_str, label="w1")
    w2_in = mo.ui.text(value=_w2_str, label="w2")
    return w1_in, w2_in, v_in


@app.cell
def _(mo):
    theory = mo.md(
        r"""
# 1. Definirea produsului scalar
Pentru $u,v\in\mathbb{R}^n$, $\langle u,v\rangle=\sum_{i=1}^{n}u_i v_i$, cu $\|v\|=\sqrt{\langle v,v\rangle}$. Proprietăți: (i) *liniaritate* $\langle \alpha u+\beta w,v\rangle=\alpha\langle u,v\rangle+\beta\langle w,v\rangle$ (din $\sum_i(\alpha u_i+\beta w_i)v_i=\alpha\sum_i u_i v_i+\beta\sum_i w_i v_i$); (ii) *simetrie* $\langle u,v\rangle=\langle v,u\rangle$; (iii) *pozitivitate* $\langle v,v\rangle=\sum_i v_i^2\ge 0$, iar $\langle v,v\rangle=0 \Leftrightarrow v=0$.

# 2. Studiul ortogonalității vectorilor
$u\perp v \Leftrightarrow \langle u,v\rangle=0$. Extindere: $v\perp W$ dacă $\langle v,w\rangle=0,\ \forall w\in W$ (echivalent: ortogonal pe o bază a lui $W$). Baza $\{e_1,\ldots,e_k\}$ a lui $W$ este *ortogonală* dacă $\langle e_i,e_j\rangle=0$ ($i\neq j$) și *ortonormată* dacă în plus $\|e_i\|=1$.

# 3. Formula proiecției pe subspații
Pentru $W$ cu bază ortonormată $\{e_1,\ldots,e_k\}$, $\operatorname{proj}_W(v)=\sum_{i=1}^{k}\langle v,e_i\rangle e_i$ (în general $\sum_{i=1}^{k}\frac{\langle v,e_i\rangle}{\langle e_i,e_i\rangle}e_i$). Derivare: cu $p=\sum c_i e_i$ și condiția $v-p\perp W$, din $\langle v-p,e_j\rangle=0$ rezultă $c_j=\langle v,e_j\rangle$. Verificare: $v=\operatorname{proj}_W(v)+\bigl(v-\operatorname{proj}_W(v)\bigr)$, cu $v-\operatorname{proj}_W(v)\in W^\perp$.
"""
    )
    section4_intro = mo.md(
        r"""
# 4. Construirea descompunerilor ortogonale
Pentru orice $v$ și subspațiu $W$ există unic $v=v_{\parallel}+v_{\perp}$, $v_{\parallel}=\operatorname{proj}_W(v)\in W$, $v_{\perp}=v-v_{\parallel}\in W^\perp$, cu $\langle v_{\parallel},v_{\perp}\rangle=0$ și $\|v\|^2=\|v_{\parallel}\|^2+\|v_{\perp}\|^2$. Construire: se alege o bază ortogonală/ortonormată a lui $W$, se calculează $v_{\parallel}$, apoi $v_{\perp}$.
"""
    )
    return theory, section4_intro


@app.cell
def _(mo):
    gen2_btn = mo.ui.button(
        label="Generează valori",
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

    v2_in = mo.ui.text(value=_v_str, label="v")
    w2d_in = mo.ui.text(value=_w_str, label="w")
    return v2_in, w2d_in


@app.cell
def _(gen2_btn, mo, np, orthonormal_basis, parse_vec, plt, v2_in, w2d_in):
    _v = parse_vec(v2_in.value, [3.0, 2.0])
    _w = parse_vec(w2d_in.value, [2.0, 1.0])
    _basis = orthonormal_basis([_w])

    _controls = mo.vstack(
        [
            mo.md("### Valori"),
            gen2_btn,
            v2_in,
            w2d_in,
        ],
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

        _fig, _ax = plt.subplots(figsize=(6.0, 5.0))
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
###
$$
v = \operatorname{{proj}}_W(v) + v_\perp, \quad \operatorname{{proj}}_W(v) = \langle v, e \rangle e
$$

$$
v = \begin{{bmatrix}} {_v[0]:.2f} \\ {_v[1]:.2f} \end{{bmatrix}}, \quad
\operatorname{{proj}}_W(v) = \begin{{bmatrix}} {_proj[0]:.2f} \\ {_proj[1]:.2f} \end{{bmatrix}}, \quad
v_\perp = \begin{{bmatrix}} {_perp[0]:.2f} \\ {_perp[1]:.2f} \end{{bmatrix}}
$$

$$
\langle \operatorname{{proj}}_W(v),\, v_\perp \rangle = {np.dot(_proj, _perp):.2e}
$$

$$
\|v\|^2 = {np.dot(_v, _v):.3f} \quad \stackrel{{?}}{{=}} \quad \|\operatorname{{proj}}_W(v)\|^2 + \|v_\perp\|^2 = {np.dot(_proj, _proj) + np.dot(_perp, _perp):.3f}
$$
"""
        )
        _out = mo.hstack([_fig, _math_md], widths=[1.15, 1.0], align="start")

    page3 = mo.vstack(
        [
            mo.md(r"### Proiecție în $\mathbb{R}^2$ (pe o dreaptă)"),
            mo.hstack([_controls, _out], widths=[0.28, 1.0], align="start"),
        ]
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

    if not _basis:
        _out = mo.callout(mo.md("Baza pentru W este nulă. Alege vectori nenuli."), kind="danger")
    else:
        _proj = sum(np.dot(_v, _e) * _e for _e in _basis)
        _perp = _v - _proj

        _fig = plt.figure(figsize=(6.5, 5.5))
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
###
$$
v = \operatorname{{proj}}_W(v) + v_\perp, \quad \operatorname{{proj}}_W(v) = \sum_{{i}} \langle v, e_i \rangle e_i
$$

$$
v = \begin{{bmatrix}} {_v[0]:.2f} \\ {_v[1]:.2f} \\ {_v[2]:.2f} \end{{bmatrix}}, \quad
\operatorname{{proj}}_W(v) = \begin{{bmatrix}} {_proj[0]:.2f} \\ {_proj[1]:.2f} \\ {_proj[2]:.2f} \end{{bmatrix}}, \quad
v_\perp = \begin{{bmatrix}} {_perp[0]:.2f} \\ {_perp[1]:.2f} \\ {_perp[2]:.2f} \end{{bmatrix}}
$$

$$
\langle \operatorname{{proj}}_W(v),\, v_\perp \rangle = {np.dot(_proj, _perp):.2e}
$$

$$
\|v\|^2 = {np.dot(_v, _v):.3f} \quad \stackrel{{?}}{{=}} \quad \|\operatorname{{proj}}_W(v)\|^2 + \|v_\perp\|^2 = {np.dot(_proj, _proj) + np.dot(_perp, _perp):.3f}
$$
"""
        )
        _out = mo.hstack([_fig, _math_md], widths=[1.15, 1.0], align="start")

    page4 = mo.vstack(
        [
            mo.md(r"### Proiecție în $\mathbb{R}^3$ (pe un plan)"),
            mo.hstack([_controls, _out], widths=[0.28, 1.0], align="start"),
        ]
    )
    return (page4,)


@app.cell
def _(mo, page3, page4, section4_intro, theory):
    mo.vstack([theory, section4_intro, page3, page4], gap=1.25)
    return


if __name__ == "__main__":
    app.run()
