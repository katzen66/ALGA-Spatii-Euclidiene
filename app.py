import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    from config import (
        APP_PAGE_STYLE,
        AZIM_DEFAULT, AZIM_MAX, AZIM_MIN,
        BASIS_DEFAULT, BASIS_OPTIONS,
        DENSE_POINTS_MIN, DENSIFY_TARGET,
        DIM_DEFAULT,
        ELEV_DEFAULT, ELEV_MAX, ELEV_MIN,
        PAGE_STYLE,
        R2_DEFAULT_V, R2_DEFAULT_V_STR,
        R2_DEFAULT_W, R2_DEFAULT_W_STR,
        R3_DEFAULT_V, R3_DEFAULT_V_STR,
        R3_DEFAULT_W1, R3_DEFAULT_W1_STR,
        R3_DEFAULT_W2, R3_DEFAULT_W2_STR,
    )
    from content_utils import get_teorie_dir, load_md
    from linalg_utils import orthonormal_basis, parse_vec, project_onto_basis
    from plots import make_basis_plot, make_r2_projection_plot, make_r3_projection_plot, make_signal_projection_plot
    from signal_utils import (
        build_basis,
        build_basis_from_csv,
        compute_basis_preview, compute_signal_projection, densify,
        load_datasets, num_col, read_csv_dataset, select_signal,
    )

    return (
        APP_PAGE_STYLE,
        AZIM_DEFAULT, AZIM_MAX, AZIM_MIN,
        BASIS_DEFAULT, BASIS_OPTIONS,
        DENSE_POINTS_MIN, DENSIFY_TARGET,
        DIM_DEFAULT,
        ELEV_DEFAULT, ELEV_MAX, ELEV_MIN,
        PAGE_STYLE,
        R2_DEFAULT_V, R2_DEFAULT_V_STR,
        R2_DEFAULT_W, R2_DEFAULT_W_STR,
        R3_DEFAULT_V, R3_DEFAULT_V_STR,
        R3_DEFAULT_W1, R3_DEFAULT_W1_STR,
        R3_DEFAULT_W2, R3_DEFAULT_W2_STR,
        build_basis,
        build_basis_from_csv,
        compute_basis_preview, compute_signal_projection, densify,
        get_teorie_dir, load_datasets, load_md,
        make_basis_plot, make_r2_projection_plot, make_r3_projection_plot, make_signal_projection_plot,
        mo, np, num_col, orthonormal_basis, parse_vec,
        plt, project_onto_basis, read_csv_dataset,
        select_signal,
    )


@app.cell
def _(AZIM_DEFAULT, AZIM_MAX, AZIM_MIN, ELEV_DEFAULT, ELEV_MAX, ELEV_MIN, mo):
    gen_btn = mo.ui.button(
        label="Gen. val.",
        value=0,
        on_click=lambda v: (v or 0) + 1,
    )
    elev = mo.ui.slider(ELEV_MIN, ELEV_MAX, value=ELEV_DEFAULT, label="Elevație")
    azim = mo.ui.slider(AZIM_MIN, AZIM_MAX, value=AZIM_DEFAULT, label="Azimut")
    return azim, elev, gen_btn


@app.cell
def _(R3_DEFAULT_V_STR, R3_DEFAULT_W1_STR, R3_DEFAULT_W2_STR, gen_btn, mo, np):
    _v_str, _w1_str, _w2_str = R3_DEFAULT_V_STR, R3_DEFAULT_W1_STR, R3_DEFAULT_W2_STR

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
def _(get_teorie_dir, load_md, mo):
    _teorie_dir = get_teorie_dir(__file__)

    sec1 = mo.md(load_md(_teorie_dir / "01_produs_scalar.md"))
    sec2 = mo.md(load_md(_teorie_dir / "02_ortogonalitate.md"))
    sec3 = mo.md(load_md(_teorie_dir / "03_proiectie.md"))
    section4_intro = mo.md(load_md(_teorie_dir / "04_descompuneri.md"))
    sec5 = mo.md(load_md(_teorie_dir / "05_aplicatie.md"))
    return sec1, sec2, sec3, section4_intro, sec5


@app.cell
def _(mo):
    gen2_btn = mo.ui.button(
        label="Gen. val.",
        value=0,
        on_click=lambda v: (v or 0) + 1,
    )
    return (gen2_btn,)


@app.cell
def _(R2_DEFAULT_V_STR, R2_DEFAULT_W_STR, gen2_btn, mo, np):
    _v_str, _w_str = R2_DEFAULT_V_STR, R2_DEFAULT_W_STR
    if gen2_btn.value and gen2_btn.value > 0:
        _rng = np.random.default_rng()
        _v_str = ", ".join(map(str, np.round(_rng.uniform(-4, 4, 2), 1)))
        _w_str = ", ".join(map(str, np.round(_rng.uniform(-3, 3, 2), 1)))

    v2_in = mo.ui.text(value=_v_str, label="v", full_width=False)
    w2d_in = mo.ui.text(value=_w_str, label="w", full_width=False)
    return v2_in, w2d_in


@app.cell
def _(R2_DEFAULT_V, R2_DEFAULT_W, gen2_btn, make_r2_projection_plot, mo, np, orthonormal_basis, parse_vec, v2_in, w2d_in):
    _v = parse_vec(v2_in.value, R2_DEFAULT_V)
    _w = parse_vec(w2d_in.value, R2_DEFAULT_W)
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
    R3_DEFAULT_V, R3_DEFAULT_W1, R3_DEFAULT_W2,
    azim, elev,
    gen_btn,
    make_r3_projection_plot,
    mo, np,
    orthonormal_basis, parse_vec,
    w1_in, w2_in, v_in,
):
    _v = parse_vec(v_in.value, R3_DEFAULT_V)
    _w1 = parse_vec(w1_in.value, R3_DEFAULT_W1)
    _w2 = parse_vec(w2_in.value, R3_DEFAULT_W2)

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
def _(BASIS_DEFAULT, BASIS_OPTIONS, DIM_DEFAULT, mo):
    csv_files = mo.ui.file(filetypes=[".csv"], multiple=True, label="Încarcă CSV")
    basis_kind = mo.ui.radio(BASIS_OPTIONS, value=BASIS_DEFAULT, label="Bază W")
    dim_in = mo.ui.number(value=DIM_DEFAULT, step=1, label="d / k")
    basis_csv = mo.ui.file(filetypes=[".csv"], multiple=False, label="CSV bază")
    show_opts = mo.ui.multiselect(
        options=["y (observat)", "s (semnal real)", "ŝ = proj_W(y)", "ŝ - s (eroare)", "r = y - ŝ (reziduu)"],
        value=["y (observat)", "s (semnal real)", "ŝ = proj_W(y)", "ŝ - s (eroare)", "r = y - ŝ (reziduu)"],
        label="Afișează",
    )
    return basis_csv, basis_kind, csv_files, dim_in, show_opts


@app.cell
def _(csv_files, load_datasets, mo):
    files = list(csv_files.value or [])
    datasets, csv_error = load_datasets(files)

    options = [d["name"] for d in datasets] or ["(niciun CSV)"]
    dataset_pick = mo.ui.radio(options, value=options[0], label="Dataset")
    noise_pick = mo.ui.radio(["Fără zgomot", "Din CSV", "Generat"], value="Fără zgomot", label="Zgomot")
    noise_sigma = mo.ui.number(value=0.2, step=0.05, label="σ")
    return csv_error, dataset_pick, datasets, noise_pick, noise_sigma


@app.cell
def _(
    APP_PAGE_STYLE,
    DENSE_POINTS_MIN, DENSIFY_TARGET,
    basis_csv, basis_kind, build_basis_from_csv, compute_basis_preview, compute_signal_projection,
    csv_error, csv_files,
    dataset_pick, datasets,
    densify, dim_in,
    make_basis_plot, make_signal_projection_plot,
    mo, noise_pick, noise_sigma, np, read_csv_dataset, sec5, select_signal, show_opts,
):
    _err = csv_error
    _noise_mode = noise_pick.value
    _add_noise_csv = (_noise_mode == "Din CSV")
    _y_clean = None
    if _err is None:
        _t, _y, _info, _err, _y_clean = select_signal(datasets, dataset_pick.value, add_noise=_add_noise_csv)
        if _err is None and _noise_mode == "Generat" and _y is not None:
            _y_clean = _y.copy()
            _sigma = float(noise_sigma.value or 0.0)
            _rng = np.random.default_rng(0)
            _y = _y + _rng.normal(0.0, _sigma, size=len(_y))
            _info = (_info or "") + f" | +zgomot generat (σ={_sigma:g})"
    else:
        _t, _y, _info = np.linspace(0.0, 1.0, 100), None, None

    _dim = int(dim_in.value)
    _err_pct = None
    if _err:
        _signal_out = mo.md("")
        _out = mo.callout(mo.md(_err), kind="warn")
        _basis_info = ""
    else:
        _t_plot, _y_plot, _y_proj, _basis_info, _proj_err = None, None, None, "", None

        if basis_kind.value == "CSV":
            _bv = basis_csv.value
            _basis_files = _bv if isinstance(_bv, list) else ([_bv] if _bv else [])
            if not _basis_files:
                _proj_err = "Încarcă un CSV pentru bază (sau alege Polinomială/Fourier)."
            else:
                try:
                    _basis_ds = read_csv_dataset(_basis_files[0])
                    _t_plot, _y_plot = _t, _y
                    if _y is not None and len(_y) == len(_t):
                        _t_plot, _y_plot = densify(_t, _y, target=DENSIFY_TARGET)
                    _A_t, _labels_t, _basis_info = build_basis_from_csv(_basis_ds, _t_plot)
                    if _y_plot is not None and len(_y_plot) == len(_t_plot):
                        _Q, _ = np.linalg.qr(_A_t, mode="reduced")
                        _y_proj = _Q @ (_Q.T @ _y_plot)
                    # preview bază
                    _t_dense = np.linspace(float(np.min(_t_plot)), float(np.max(_t_plot)), max(len(_t_plot), DENSE_POINTS_MIN))
                    _A_dense, _labels, _basis_info = build_basis_from_csv(_basis_ds, _t_dense)
                except Exception as e:
                    _proj_err = f"Eroare la baza CSV: {e}"
        else:
            _t_plot, _y_plot, _y_proj, _basis_info, _proj_err = compute_signal_projection(
                _t,
                _y,
                basis_kind.value,
                _dim,
                densify_target=DENSIFY_TARGET,
            )

        if _proj_err:
            _signal_out = mo.md("")
            _out = mo.callout(mo.md(_proj_err), kind="warn")
            _basis_info = ""
        else:
            _signal_out = mo.md("")
            if _y_plot is not None and len(_y_plot) == len(_t_plot):
                _y_clean_plot = None
                if _noise_mode != "Fără zgomot" and _y_clean is not None and len(_y_clean) == len(_t):
                    _, _y_clean_plot = densify(_t, _y_clean, target=DENSIFY_TARGET)
                _signal_out = make_signal_projection_plot(
                    _t_plot,
                    _y_plot,
                    _y_proj,
                    y_clean_plot=_y_clean_plot,
                    show=set(show_opts.value or []),
                )
                if _y_proj is not None:
                    if _y_clean_plot is not None:
                        _den = np.linalg.norm(_y_clean_plot)
                        _num = np.linalg.norm(_y_proj - _y_clean_plot)
                    else:
                        _den = np.linalg.norm(_y_plot)
                        _num = np.linalg.norm(_y_plot - _y_proj)
                    _err_pct = 100.0 * _num / _den if _den > 1e-12 else None

            if basis_kind.value != "CSV":
                _t_dense, _A_dense, _labels, _basis_info = compute_basis_preview(
                    _t,
                    basis_kind.value,
                    _dim,
                    dense_points_min=DENSE_POINTS_MIN,
                )
            _out = make_basis_plot(_t_dense, _A_dense, _labels)

    _matrix_md = mo.md(
        r"""
Fie o bază $\{\phi_1,\ldots,\phi_m\}$ a lui $W$ și punctele de eșantionare $t_1,\ldots,t_N$. Matricea de forma:
$$
A=\begin{bmatrix}
\phi_1(t_1) & \cdots & \phi_m(t_1)\\
\vdots      & \ddots & \vdots\\
\phi_1(t_N) & \cdots & \phi_m(t_N)
\end{bmatrix}\in\mathbb{R}^{N\times m},
\qquad
y=\begin{bmatrix}y(t_1)\\ \vdots\\ y(t_N)\end{bmatrix}.
$$

Proiecție (minime pătrate):
$$
\hat{c}=\arg\min_{c\in\mathbb{R}^{m}}\|y-Ac\|^2
\;\Rightarrow\;
A^T A\,\hat{c}=A^T y,
\qquad
\hat{s}=A\hat{c}.
$$

Numeric (QR): $A=QR$, unde coloanele lui $Q$ formează o bază ortonormată a lui $W$ ($Q^TQ=I$), iar
$$
\hat{s}=QQ^T y,\qquad r=y-\hat{s}.
$$
"""
    )

    _basis_block = _out
    if not _err:
        _basis_block = mo.hstack([_out, _matrix_md], widths=[2, 1], gap=1.0, align="start")

    page5 = mo.vstack(
        [
            sec5,
            mo.hstack(
                [
                    mo.vstack(
                        [
                            mo.hstack(
                                [
                                    dataset_pick,
                                    mo.hstack([noise_pick, noise_sigma.style({"minWidth": "110px", "width": "110px"})], justify="start", gap=0.8, align="end"),
                                    csv_files,
                                ],
                                justify="start",
                                gap=1.0,
                                wrap=True,
                                align="end",
                            ),
                            mo.hstack(
                                [
                                    basis_kind,
                                    dim_in,
                                    basis_csv,
                                    show_opts,
                                    mo.md(f"**Eroare aprox.:** `{_err_pct:.2f}%`") if _err_pct is not None else mo.md(""),
                                ],
                                justify="start",
                                gap=1.0,
                                wrap=True,
                                align="end",
                            ),
                            mo.callout(mo.md(_info), kind="neutral") if _info else mo.md(""),
                        ],
                        gap=0.5,
                    ),
                    _signal_out,
                ],
                widths=[1, 2],
                gap=1.0,
                align="start",
            ),
            mo.callout(mo.md(_basis_info), kind="neutral") if not _err else mo.md(""),
            _basis_block,
        ],
        gap=0.75,
    ).style(APP_PAGE_STYLE)
    return (page5,)


@app.cell
def _(PAGE_STYLE, mo, page3, page4, page5, sec1, sec2, sec3, section4_intro):
    _sec4 = mo.vstack(
        [
            section4_intro,
            mo.hstack([page3, page4], widths=[1, 1], gap=1.5, align="start"),
        ],
        gap=1.0,
    ).style({"width": "100%", "padding": "1rem 0.5rem"})

    mo.ui.tabs(
        {
            "1. Produs scalar": mo.vstack([sec1], gap=1).style(PAGE_STYLE),
            "2. Ortogonalitate": mo.vstack([sec2], gap=1).style(PAGE_STYLE),
            "3. Proiecție": mo.vstack([sec3], gap=1).style(PAGE_STYLE),
            "4. Descompuneri ortogonale": _sec4,
            "5. Aplicație": page5,
        }
    )
    return


if __name__ == "__main__":
    app.run()
