import csv
import io

import numpy as np


def _file_name_and_data(file):
    # marimo UploadedFile-like
    if hasattr(file, "name") and hasattr(file, "contents"):
        return getattr(file, "name", "dataset.csv"), getattr(file, "contents")

    # dict shape
    if isinstance(file, dict):
        return file.get("name", "dataset.csv"), file.get("contents", b"")

    # tuple/list shapes: may be a wrapper (e.g. (FileUploadResults(...),))
    if isinstance(file, (tuple, list)):
        items = list(file)

        # if it's a single wrapped file-like object, unwrap it
        if len(items) == 1 and not isinstance(items[0], (str, bytes, bytearray)):
            inner = items[0]
            if hasattr(inner, "name") and hasattr(inner, "contents"):
                return getattr(inner, "name", "dataset.csv"), getattr(inner, "contents")
            if isinstance(inner, dict):
                return inner.get("name", "dataset.csv"), inner.get("contents", b"")
            if isinstance(inner, (tuple, list)):
                return _file_name_and_data(inner)

        # pick content: bytes/bytearray first, else string that looks like CSV/text
        content_idx = None
        for i, it in enumerate(items):
            if isinstance(it, (bytes, bytearray)):
                content_idx = i
                break
        if content_idx is None:
            for i, it in enumerate(items):
                if isinstance(it, str) and ("\n" in it or "," in it or ";" in it):
                    content_idx = i
                    break
        # if content looks like a nested file object, unwrap
        if content_idx is None:
            for i, it in enumerate(items):
                if hasattr(it, "name") and hasattr(it, "contents"):
                    return getattr(it, "name", "dataset.csv"), getattr(it, "contents")
        if content_idx is None and len(items) >= 2:
            content_idx = len(items) - 1
        elif content_idx is None:
            content_idx = 0

        # pick name: string that looks like filename
        name = "dataset.csv"
        for i, it in enumerate(items):
            if i == content_idx:
                continue
            if isinstance(it, str) and ("." in it or len(it) < 120):
                name = it
                break

        content = items[content_idx] if items else b""
        # if selected content is itself a file-like object, unwrap
        if hasattr(content, "name") and hasattr(content, "contents"):
            return getattr(content, "name", "dataset.csv"), getattr(content, "contents")
        return name or "dataset.csv", content

    # fallback
    return getattr(file, "name", "dataset.csv"), file


def read_csv_dataset(file) -> dict:
    name, data = _file_name_and_data(file)
    if isinstance(data, bytes):
        text = data.decode("utf-8-sig", errors="replace")
    elif hasattr(data, "read"):
        raw = data.read()
        text = raw.decode("utf-8-sig", errors="replace") if isinstance(raw, bytes) else str(raw)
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


def load_datasets(files) -> tuple[list[dict], str | None]:
    datasets = []
    csv_error = None
    for f in files:
        try:
            datasets.append(read_csv_dataset(f))
        except Exception as e:
            csv_error = f"Eroare la citirea CSV '{getattr(f, 'name', '?')}': {e}"
            break
    return datasets, csv_error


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


def select_signal(datasets: list[dict], wanted_name: str | None, add_noise: bool = False):
    """Return (t, y, info, err, y_clean). t/y are numpy arrays; y may be None."""
    t = np.linspace(0.0, 1.0, 100)
    y = None
    y_clean = None
    info = None
    err = None

    if not datasets:
        return t, y, info, err, y_clean

    ds = next((d for d in datasets if d["name"] == wanted_name), datasets[0])
    cols = ds["columns"]
    if len(cols) < 1:
        return t, y, info, f"Datasetul '{ds['name']}' nu are coloane.", y_clean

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
            t = num_col(ds["rows"], tc)
            y = num_col(ds["rows"], yc)
            y_clean = y.copy()
            noise_col = "zgomot" if "zgomot" in num_cols else (num_cols[2] if len(num_cols) > 2 else None)
            if add_noise and noise_col is not None:
                noise = num_col(ds["rows"], noise_col)
                if len(noise) == len(y):
                    y = y + noise
                    info = f"Dataset: {ds['name']} | t={tc}, y={yc}+{noise_col}, n={len(y)}"
                else:
                    err = f"Coloana de zgomot '{noise_col}' are lungime diferită."
            else:
                y_clean = None
                info = f"Dataset: {ds['name']} | t={tc}, y={yc}, n={len(y)}"
        except Exception as e:
            err = f"Eroare la citirea coloanelor: {e}"
    elif len(num_cols) == 1:
        yc = num_cols[0]
        try:
            y = num_col(ds["rows"], yc)
            t = np.arange(len(y), dtype=float)
            y_clean = None
            info = f"Dataset: {ds['name']} | y={yc}, t=0..{len(y)-1}, n={len(y)}"
        except Exception as e:
            err = f"Eroare la citirea coloanei: {e}"
    else:
        err = f"Datasetul '{ds['name']}' nu are coloane numerice."

    return t, y, info, err, y_clean


def compute_signal_projection(t, y, kind: str, dim: int, densify_target: int = 1500):
    """Return (t_plot, y_plot, y_proj, basis_info, err)."""
    err = None
    dim = int(dim)
    if dim < 0:
        return t, y, None, "", "Dimensiunea (d/k) trebuie să fie >= 0."

    t_plot, y_plot = t, y
    if y is not None and len(y) == len(t):
        t_plot, y_plot = densify(t, y, target=densify_target)

    A_t, _labels_t, basis_info = build_basis(t_plot, kind, dim)
    y_proj = None
    if y_plot is not None and len(y_plot) == len(t_plot):
        Q, _ = np.linalg.qr(A_t, mode="reduced")
        y_proj = Q @ (Q.T @ y_plot)

    return t_plot, y_plot, y_proj, basis_info, err


def build_basis_from_csv(dataset: dict, tvals, dense: bool = False):
    rows = dataset.get("rows", [])
    cols = dataset.get("columns", [])
    if not rows or not cols:
        raise ValueError("CSV-ul de bază este gol.")

    num_cols = []
    for c in cols:
        try:
            num_col(rows, c)
            num_cols.append(c)
        except Exception:
            pass
    if not num_cols:
        raise ValueError(
            f"CSV-ul de bază nu are coloane numerice. cols={cols!r} rows={len(rows)} sample={rows[:2]!r}"
        )

    # dacă prima coloană e 't'/'time', o folosim ca axă și restul ca bază
    t_col = None
    basis_cols = num_cols[:]
    if num_cols[0].lower() in {"t", "time", "x"} and len(num_cols) > 1:
        t_col = num_cols[0]
        basis_cols = num_cols[1:]

    if not basis_cols:
        raise ValueError("CSV-ul de bază trebuie să conțină cel puțin o coloană pentru bază.")

    tvals = np.asarray(tvals, dtype=float)
    if t_col is not None:
        tb = num_col(rows, t_col)
        # interpolează fiecare coloană de bază pe tvals
        mat_cols = []
        labels = []
        for c in basis_cols:
            yb = num_col(rows, c)
            n = min(len(tb), len(yb))
            mat_cols.append(np.interp(tvals, tb[:n], yb[:n]))
            labels.append(f"${c}$")
        A = np.column_stack(mat_cols)
    else:
        mat_cols = []
        labels = []
        for c in basis_cols:
            yb = num_col(rows, c)
            if len(yb) != len(tvals):
                # încearcă interpolare pe index normalizat
                xb = np.linspace(float(np.min(tvals)), float(np.max(tvals)), len(yb))
                mat_cols.append(np.interp(tvals, xb, yb))
            else:
                mat_cols.append(np.asarray(yb, dtype=float))
            labels.append(f"${c}$")
        A = np.column_stack(mat_cols)

    info = f"Subspațiu W din CSV: {dataset.get('name','basis.csv')} | coloane={len(labels)} | dim(W)={A.shape[1]}"
    return A, labels, info


def compute_basis_preview(t, kind: str, dim: int, dense_points_min: int = 1200):
    t = np.asarray(t, dtype=float)
    t_dense = np.linspace(float(np.min(t)), float(np.max(t)), max(len(t), dense_points_min))
    A_dense, labels, basis_info = build_basis(t_dense, kind, dim)
    return t_dense, A_dense, labels, basis_info
