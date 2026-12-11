import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    from linalg_utils import orthonormal_basis, parse_vec, project_onto_basis
    from plots import make_basis_plot, make_r2_projection_plot, make_r3_projection_plot, make_signal_projection_plot
    from signal_utils import build_basis, densify, num_col, read_csv_dataset

    return (
        build_basis,
        densify,
        make_basis_plot,
        make_r2_projection_plot,
        make_r3_projection_plot,
        make_signal_projection_plot,
        mo,
        np,
        num_col,
        orthonormal_basis,
        parse_vec,
        plt,
        project_onto_basis,
        read_csv_dataset,
    )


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
def _(gen2_btn, make_r2_projection_plot, mo, np, orthonormal_basis, parse_vec, v2_in, w2d_in):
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
        _fig, _proj, _perp = make_r2_projection_plot(_v, _w, _basis[0])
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
    make_r3_projection_plot,
    mo,
    np,
    orthonormal_basis,
    parse_vec,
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
        _fig, _proj, _perp = make_r3_projection_plot(_v, _w1, _w2, _basis, elev.value, azim.value)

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
def _(mo):
    csv_files = mo.ui.file(filetypes=[".csv"], multiple=True, label="Încarcă CSV")
    basis_kind = mo.ui.radio(["Polinomială", "Fourier"], value="Polinomială", label="Bază W")
    dim_in = mo.ui.number(value=2, step=1, label="d / k")
    return basis_kind, csv_files, dim_in


@app.cell
def _(csv_files, mo, read_csv_dataset):
    files = list(csv_files.value or [])
    datasets = []
    csv_error = None
    for f in files:
        try:
            datasets.append(read_csv_dataset(f))
        except Exception as e:
            csv_error = f"Eroare la citirea CSV '{getattr(f, 'name', '?')}': {e}"
            break

    options = [d["name"] for d in datasets] or ["(niciun CSV)"]
    dataset_pick = mo.ui.radio(options, value=options[0], label="Dataset")
    return csv_error, dataset_pick, datasets


@app.cell
def _(
    basis_kind,
    build_basis,
    csv_error,
    csv_files,
    dataset_pick,
    datasets,
    densify,
    dim_in,
    make_basis_plot,
    make_signal_projection_plot,
    mo,
    np,
    num_col,
):
    _err = csv_error
    _t = np.linspace(0.0, 1.0, 100)
    _y = None
    _info = None

    if not _err and datasets:
        wanted = dataset_pick.value
        ds = next((d for d in datasets if d["name"] == wanted), datasets[0])
        cols = ds["columns"]
        if len(cols) < 1:
            _err = f"Datasetul '{ds['name']}' nu are coloane."
        else:
            num_cols = []
            for c in cols:
                try:
                    num_col(ds["rows"], c)
                    num_cols.append(c)
                except Exception:
                    pass
            if len(num_cols) >= 2:
                tc, yc = num_cols[0], num_cols[1]
                try:
                    _t = num_col(ds["rows"], tc)
                    _y = num_col(ds["rows"], yc)
                    _info = f"Dataset: {ds['name']} | t={tc}, y={yc}, n={len(_y)}"
                except Exception as e:
                    _err = f"Eroare la citirea coloanelor: {e}"
            elif len(num_cols) == 1:
                yc = num_cols[0]
                try:
                    _y = num_col(ds["rows"], yc)
                    _t = np.arange(len(_y), dtype=float)
                    _info = f"Dataset: {ds['name']} | y={yc}, t=0..{len(_y)-1}, n={len(_y)}"
                except Exception as e:
                    _err = f"Eroare la citirea coloanei: {e}"
            else:
                _err = f"Datasetul '{ds['name']}' nu are coloane numerice."

    _dim = int(dim_in.value)
    if _err is None and _dim < 0:
        _err = "Dimensiunea (d/k) trebuie să fie >= 0."

    if _err:
        _signal_out = mo.md("")
        _out = mo.callout(mo.md(_err), kind="warn")
        _basis_info = ""
    else:
        _t_plot, _y_plot = _t, _y
        if _y is not None and len(_y) == len(_t):
            _t_plot, _y_plot = densify(_t, _y, target=1500)

        _A_t, _labels_t, _basis_info = build_basis(_t_plot, basis_kind.value, _dim)
        _y_proj = None
        if _y_plot is not None and len(_y_plot) == len(_t_plot):
            _Q, _ = np.linalg.qr(_A_t, mode="reduced")
            _y_proj = _Q @ (_Q.T @ _y_plot)

        _signal_out = mo.md("")
        if _y_plot is not None and len(_y_plot) == len(_t_plot):
            _signal_out = make_signal_projection_plot(_t_plot, _y_plot, _y_proj)

        _t_dense = np.linspace(float(np.min(_t)), float(np.max(_t)), max(len(_t), 1200))
        _A_dense, _labels, _basis_info = build_basis(_t_dense, basis_kind.value, _dim)
        _out = make_basis_plot(_t_dense, _A_dense, _labels)

    page5 = mo.vstack(
        [
            mo.md("# 5. Aplicație"),
            mo.md("Upload CSV (multiple), selectare dataset, definirea subspațiului relevant `W` și reprezentarea vectorilor bazei."),
            mo.hstack([csv_files, basis_kind, dim_in], justify="start", gap=1.0, wrap=True),
            dataset_pick,
            mo.callout(mo.md(_info), kind="neutral") if _info else mo.md(""),
            _signal_out,
            mo.callout(mo.md(_basis_info), kind="neutral") if not _err else mo.md(""),
            _out,
        ],
        gap=0.75,
    ).style({"maxWidth": "1100px", "width": "100%", "margin": "0 auto", "padding": "1.5rem 1rem"})
    return (page5,)


@app.cell
def _(mo, page3, page4, page5, sec1, sec2, sec3, section4_intro):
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
            "5. Aplicație": page5,
        }
    )
    return


if __name__ == "__main__":
    app.run()
