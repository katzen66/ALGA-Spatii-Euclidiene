import csv
import io

import numpy as np


def read_csv_dataset(file) -> dict:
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
        cols = [f"col{i + 1}" for i in range(len(raw[0]))]
        rows = [dict(zip(cols, r)) for r in raw]

    cols = list(rows[0].keys()) if rows else []
    return {"name": name, "columns": cols, "rows": rows}


def num_col(rows, col):
    vals = []
    for r in rows:
        v = (r.get(col) or "").strip()
        if v == "":
            continue
        vals.append(float(v))
    return np.array(vals, dtype=float)


def densify(tvals, yvals, target=1500):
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


def build_basis(tvals, kind: str, dim: int):
    tvals = np.asarray(tvals, dtype=float)
    tmin, tmax = float(np.min(tvals)), float(np.max(tvals))
    dt = tmax - tmin
    tn = (tvals - tmin) / dt if dt != 0 else tvals.copy()

    labels: list[str] = []
    cols = []

    if kind == "Polinomială":
        max_d = min(dim, 256)
        for d in range(max_d + 1):
            cols.append(tn**d)
            labels.append(rf"$t^{{{d}}}$")
        info = f"Subspațiu W = span{{1, t, ..., t^{max_d}}}, dim(W) = {max_d + 1} (t normalizat)"
    else:
        max_k = min(dim, 256)
        cols.append(np.ones_like(tn))
        labels.append(r"$1$")
        for k in range(1, max_k + 1):
            cols.append(np.cos(2 * np.pi * k * tn))
            labels.append(rf"$\cos(2\pi\cdot {k}\cdot t)$")
            cols.append(np.sin(2 * np.pi * k * tn))
            labels.append(rf"$\sin(2\pi\cdot {k}\cdot t)$")
        info = (
            f"Subspațiu W = span{{1, cos(2πkt), sin(2πkt), k=1..{max_k}}}, "
            f"dim(W) = {2 * max_k + 1} (t normalizat)"
        )

    return np.column_stack(cols), labels, info
