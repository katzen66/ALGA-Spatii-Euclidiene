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
def _(mo):
    csv_files = mo.ui.file(filetypes=[".csv"], multiple=True, label="Încarcă CSV")
    basis_kind = mo.ui.radio(["Polinomială", "Fourier"], value="Polinomială", label="Bază W")
    dim_in = mo.ui.number(value=2, step=1, label="d / k")
    return basis_kind, csv_files, dim_in


@app.cell
def _(csv_files, mo):
    import csv
    import io

    def _read_csv_dataset(file) -> dict:
        name = getattr(file, "name", "dataset.csv")
        data = file.contents
        if isinstance(data, bytes):
            text = data.decode("utf-8-sig", errors="replace")
        else:
            text = str(data)
        rows = list(csv.DictReader(io.StringIO(text)))
        if not rows:
            raw = list(csv.reader(io.StringIO(text)))
            raw = [r for r in raw if any(c.strip() for c in r)]
            if not raw:
                return {"name": name, "columns": [], "rows": []}
            cols = [f"col{i+1}" for i in range(len(raw[0]))]
            rows = [dict(zip(cols, r)) for r in raw]
        cols = list(rows[0].keys()) if rows else []
        return {"name": name, "columns": cols, "rows": rows}

    files = list(csv_files.value or [])
    datasets = []
    csv_error = None
    for f in files:
        try:
            datasets.append(_read_csv_dataset(f))
        except Exception as e:
            csv_error = f"Eroare la citirea CSV '{getattr(f, 'name', '?')}': {e}"
            break

    options = [d["name"] for d in datasets] or ["(niciun CSV)"]
    dataset_pick = mo.ui.radio(options, value=options[0], label="Dataset")
    return csv_error, dataset_pick, datasets


@app.cell
def _(basis_kind, csv_error, csv_files, dataset_pick, datasets, dim_in, mo, np, plt):
    def _num_col(rows, col):
        vals = []
        for r in rows:
            v = (r.get(col) or "").strip()
            if v == "":
                continue
            vals.append(float(v))
        return np.array(vals, dtype=float)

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
                    _num_col(ds["rows"], c)
                    num_cols.append(c)
                except Exception:
                    pass
            if len(num_cols) >= 2:
                tc, yc = num_cols[0], num_cols[1]
                try:
                    _t = _num_col(ds["rows"], tc)
                    _y = _num_col(ds["rows"], yc)
                    _info = f"Dataset: {ds['name']} | t={tc}, y={yc}, n={len(_y)}"
                except Exception as e:
                    _err = f"Eroare la citirea coloanelor: {e}"
            elif len(num_cols) == 1:
                yc = num_cols[0]
                try:
                    _y = _num_col(ds["rows"], yc)
                    _t = np.arange(len(_y), dtype=float)
                    _info = f"Dataset: {ds['name']} | y={yc}, t=0..{len(_y)-1}, n={len(_y)}"
                except Exception as e:
                    _err = f"Eroare la citirea coloanei: {e}"
            else:
                _err = f"Datasetul '{ds['name']}' nu are coloane numerice."

    _dim = int(dim_in.value)
    if _err is None and _dim < 0:
        _err = "Dimensiunea (d/k) trebuie să fie >= 0."

    _controls = mo.hstack([basis_kind, dim_in], justify="start", gap=1.0, wrap=True)

    if _err:
        _signal_out = mo.md("")
        _out = mo.callout(mo.md(_err), kind="warn")
        _basis_info = ""
    else:
        def _basis_on(tvals):
            tvals = np.asarray(tvals, dtype=float)
            tmin, tmax = float(np.min(tvals)), float(np.max(tvals))
            dt = tmax - tmin
            tn = (tvals - tmin) / dt if dt != 0 else tvals.copy()
            labels = []
            cols = []
            if basis_kind.value == "Polinomială":
                max_d = min(_dim, 256)
                for d in range(max_d + 1):
                    cols.append(tn ** d)
                    labels.append(rf"$t^{{{d}}}$")
                info = f"Subspațiu W = span{{1, t, ..., t^{max_d}}}, dim(W) = {max_d + 1} (t normalizat)"
            else:
                max_k = min(_dim, 256)
                cols.append(np.ones_like(tn))
                labels.append(r"$1$")
                for k in range(1, max_k + 1):
                    cols.append(np.cos(2 * np.pi * k * tn))
                    labels.append(rf"$\cos(2\pi\cdot {k}\cdot t)$")
                    cols.append(np.sin(2 * np.pi * k * tn))
                    labels.append(rf"$\sin(2\pi\cdot {k}\cdot t)$")
                info = f"Subspațiu W = span{{1, cos(2πkt), sin(2πkt), k=1..{max_k}}}, dim(W) = {2 * max_k + 1} (t normalizat)"
            return np.column_stack(cols), labels, info

        def _densify(tvals, yvals, target=1500):
            td, yd = np.asarray(tvals, dtype=float), np.asarray(yvals, dtype=float)
            while len(td) < target and len(td) > 1:
                tm = (td[:-1] + td[1:]) / 2.0
                ym = (yd[:-1] + yd[1:]) / 2.0
                t_new = np.empty(td.size + tm.size, dtype=float)
                y_new = np.empty(yd.size + ym.size, dtype=float)
                t_new[0::2] = td
                t_new[1::2] = tm
                y_new[0::2] = yd
                y_new[1::2] = ym
                td, yd = t_new, y_new
            return td, yd

        _t_plot, _y_plot = _t, _y
        if _y is not None and len(_y) == len(_t):
            _t_plot, _y_plot = _densify(_t, _y, target=1500)

        _A_t, _labels_t, _basis_info = _basis_on(_t_plot)
        _y_proj = None
        if _y_plot is not None and len(_y_plot) == len(_t_plot):
            _Q, _ = np.linalg.qr(_A_t, mode="reduced")
            _y_proj = _Q @ (_Q.T @ _y_plot)

        _signal_out = mo.md("")
        if _y_plot is not None and len(_y_plot) == len(_t_plot):
            _fig_s, _ax_s = plt.subplots(figsize=(10, 4.2), dpi=160)
            _ax_s.plot(_t_plot, _y_plot, color="black", lw=1.0, alpha=0.5, label="semnal (y)")
            if _y_proj is not None:
                _err_line = _y_plot - _y_proj
                _ax_s.plot(_t_plot, _y_proj, color="#d62728", lw=1.8, label="proiecția pe W")
                _ax_s.plot(_t_plot, _err_line, color="#2ca02c", lw=1.2, alpha=0.8, label="eroare (y - proj_W(y))")
            _ax_s.set_xlabel("t")
            _ax_s.set_ylabel("y")
            _ax_s.set_title("Semnalul încărcat, proiecția pe W și eroarea")
            _ax_s.grid(True, alpha=0.3)
            _ax_s.legend(loc="upper right")
            plt.close(_fig_s)
            _signal_out = _fig_s

        _t_dense = np.linspace(float(np.min(_t)), float(np.max(_t)), max(len(_t), 1200))
        _A_dense, _labels, _basis_info = _basis_on(_t_dense)
        _fig, _ax = plt.subplots(figsize=(11, 5.5), dpi=140)
        for i in range(_A_dense.shape[1]):
            _ax.plot(_t_dense, _A_dense[:, i], lw=1.8, label=_labels[i])
        _ax.set_xlabel("t")
        _ax.set_ylabel("valoare")
        _ax.set_title("Vectorii (funcțiile) bazei subspațiului W pe intervalul de timp")
        _ax.grid(True, alpha=0.3)
        _ax.legend(loc="upper right", ncol=2, fontsize=8)
        plt.close(_fig)
        _out = _fig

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
