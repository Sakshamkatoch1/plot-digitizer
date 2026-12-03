"""NE111 Term Project - Plot Digitizer (Streamlit)

Workflow:
  1. Upload an image of a graph.
  2. Click 4 calibration points: X1, X2 (on the x-axis) and Y1, Y2 (on the y-axis),
     then type the real axis values at those points in the sidebar.
  3. Switch to "Add points" and click on the data. Each dataset gets its own colour.
  4. Download the CSV.

Calibration solves an affine map from pixels to (transformed) data space, so
rotated scans work. Log axes are handled by working in log10 space.
"""
import streamlit as st

st.set_page_config(page_title="Plot Digitizer", layout="wide")
st.title("Plot Digitizer")
_status = st.empty()
_status.caption("Loading libraries...")

try:  # show any import problem on the page instead of a blank screen
    import csv
    import io

    import numpy as np
    import pandas as pd
    from PIL import Image, ImageDraw
    from streamlit_image_coordinates import streamlit_image_coordinates
except Exception as _e:
    st.error("A library failed to load. Please send this message to your helper:")
    st.exception(_e)
    st.stop()

_status.empty()

MODES = ["Set X1", "Set X2", "Set Y1", "Set Y2", "Add points"]
NEXT_MODE = {"x1": "Set X2", "x2": "Set Y1", "y1": "Set Y2", "y2": "Add points"}
PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
           "#00a8a8", "#f032e6", "#9a6324", "#808000", "#000075"]
DISPLAY_WIDTH = 800

ss = st.session_state


# ----------------------------------------------------------------- state
def new_dataset(name=None):
    ss.uid_seq += 1
    ds = {
        "uid": ss.uid_seq,
        "name": name or f"Dataset {ss.uid_seq}",
        "color": PALETTE[ss.color_seq % len(PALETTE)],
        "pts": [],  # pixel coordinates in the ORIGINAL image
    }
    ss.color_seq += 1
    ss.datasets.append(ds)
    return ds


def touch():
    """Bump counters so click/table widgets get fresh keys after any change."""
    ss.ver += 1
    ss.counter += 1


if "datasets" not in ss:
    ss.datasets, ss.uid_seq, ss.color_seq = [], 0, 0
    ss.cal, ss.counter, ss.ver = {}, 0, 0
    ss.pending_mode, ss.file_id, ss.mode = None, None, MODES[0]
    ss.active_uid = new_dataset()["uid"]


def get_active():
    for ds in ss.datasets:
        if ds["uid"] == ss.active_uid:
            return ds
    ss.active_uid = ss.datasets[0]["uid"]
    return ss.datasets[0]


def cb_add():
    ds = new_dataset((ss.new_name or "").strip() or None)
    ss.new_name = ""
    ss.active_uid = ds["uid"]
    touch()


def cb_rename(uid):
    for ds in ss.datasets:
        if ds["uid"] == uid:
            ds["name"] = ss[f"rename_{uid}"].strip() or ds["name"]


def cb_undo():
    ds = get_active()
    if ds["pts"]:
        ds["pts"].pop()
    touch()


def cb_delete():
    ss.datasets = [d for d in ss.datasets if d["uid"] != ss.active_uid]
    if not ss.datasets:
        new_dataset()
    ss.active_uid = ss.datasets[0]["uid"]
    touch()


def cb_reset_cal():
    ss.cal = {}
    ss.mode = MODES[0]
    touch()


# ------------------------------------------------------------ image/math
@st.cache_data(show_spinner=False)
def load_image(data: bytes):
    img = Image.open(io.BytesIO(data))
    img.seek(0)  # first frame of GIF/TIFF
    if img.mode in ("I;16", "I", "F"):  # 16-bit / float scans -> 8-bit
        arr = np.asarray(img, dtype=float)
        rng = (arr.max() - arr.min()) or 1.0
        img = Image.fromarray(((arr - arr.min()) / rng * 255).astype("uint8"))
    return img.convert("RGB")  # works for colour and greyscale


def parse(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def build_transform(cal, xv, yv, xlog, ylog):
    """Return ((a, b), None) or (None, error). X(p)=a.[px,py,1], Y(p)=b.[px,py,1]."""
    if not all(k in cal for k in ("x1", "x2", "y1", "y2")):
        return None, "Set all four calibration points (X1, X2, Y1, Y2)."
    if None in xv or None in yv:
        return None, "Enter numeric values for the calibration points in the sidebar."
    if (xlog and min(xv) <= 0) or (ylog and min(yv) <= 0):
        return None, "Log axes need positive calibration values."
    if xv[0] == xv[1] or yv[0] == yv[1]:
        return None, "The two values on each axis must be different."
    tx = [np.log10(v) if xlog else v for v in xv]
    ty = [np.log10(v) if ylog else v for v in yv]
    X1, X2, Y1, Y2 = (np.array(cal[k], float) for k in ("x1", "x2", "y1", "y2"))
    try:
        # X is constant along the y-axis line (Y1-Y2); Y is constant along the x-axis line.
        a = np.linalg.solve([[*X1, 1], [*X2, 1], [*(Y1 - Y2), 0]], [tx[0], tx[1], 0])
        b = np.linalg.solve([[*Y1, 1], [*Y2, 1], [*(X1 - X2), 0]], [ty[0], ty[1], 0])
    except np.linalg.LinAlgError:
        return None, "Calibration points are degenerate - pick distinct points on each axis."
    return (a, b), None


def to_data(p, tf, xlog, ylog):
    a, b = tf
    X = a[0] * p[0] + a[1] * p[1] + a[2]
    Y = b[0] * p[0] + b[1] * p[1] + b[2]
    return (10 ** X if xlog else X), (10 ** Y if ylog else Y)


def to_pixel(x, y, tf, xlog, ylog):
    a, b = tf
    tx = np.log10(x) if xlog else x
    ty = np.log10(y) if ylog else y
    px, py = np.linalg.solve([[a[0], a[1]], [b[0], b[1]]], [tx - a[2], ty - b[2]])
    return float(px), float(py)


def make_view(img, zoom, fx, fy):
    """Draw all marks, crop for zoom, and scale to the display width."""
    w, h = img.size
    base = img.copy()
    d = ImageDraw.Draw(base)
    r = max(3, round(min(w, h) / 150))
    for ds in ss.datasets:
        for x, y in ds["pts"]:
            d.ellipse([x - r, y - r, x + r, y + r], fill=ds["color"], outline="black")
    for k, (x, y) in ss.cal.items():
        d.line([x - 2 * r, y, x + 2 * r, y], fill="magenta", width=2)
        d.line([x, y - 2 * r, x, y + 2 * r], fill="magenta", width=2)
        d.text((x + 2 * r + 2, y - 2 * r), k.upper(), fill="magenta")
    cw, ch = max(1, round(w / zoom)), max(1, round(h / zoom))
    left, top = int((w - cw) * fx), int((h - ch) * fy)
    box = (left, top, min(w, left + cw), min(h, top + ch))
    view = base.crop(box)
    scale = DISPLAY_WIDTH / view.width
    view = view.resize((DISPLAY_WIDTH, max(1, round(view.height * scale))), Image.BICUBIC)
    return view, box


def make_csv(xlabel, ylabel, tf, xlog, ylog):
    out = io.StringIO()
    wr = csv.writer(out)
    dsets = ss.datasets
    wr.writerow([c for ds in dsets for c in (ds["name"], "")])
    wr.writerow([c for _ in dsets for c in (xlabel, ylabel)])
    cols = [[to_data(p, tf, xlog, ylog) for p in ds["pts"]] for ds in dsets]
    for i in range(max(len(c) for c in cols)):
        row = []
        for c in cols:
            row += [f"{c[i][0]:.8g}", f"{c[i][1]:.8g}"] if i < len(c) else ["", ""]
        wr.writerow(row)
    return out.getvalue()


# --------------------------------------------------------------- sidebar
sb = st.sidebar
sb.header("1. Image")
file = sb.file_uploader("Upload a graph image",
                        type=["png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp"])
if file is None:
    st.info("Upload an image of a graph in the sidebar to get started.")
    st.stop()

if ss.file_id != (file.name, file.size):  # new image -> clear old clicks
    ss.file_id = (file.name, file.size)
    ss.cal = {}
    ss.mode = MODES[0]
    for d in ss.datasets:
        d["pts"] = []
    touch()

img = load_image(file.getvalue())

sb.header("2. Axes")
xlabel = sb.text_input("X axis label", "x")
ylabel = sb.text_input("Y axis label", "y")
c1, c2 = sb.columns(2)
xlog = c1.checkbox("X log scale")
ylog = c2.checkbox("Y log scale")
sb.caption("Real axis values at the calibration points you click:")
c1, c2 = sb.columns(2)
xv = [parse(c1.text_input("X1 value", "0")), parse(c2.text_input("X2 value", "1"))]
yv = [parse(c1.text_input("Y1 value", "0")), parse(c2.text_input("Y2 value", "1"))]
sb.button("Reset calibration points", on_click=cb_reset_cal)

sb.header("3. Datasets")
sb.selectbox("Active dataset", [d["uid"] for d in ss.datasets], key="active_uid",
             format_func=lambda u: next(d["name"] for d in ss.datasets if d["uid"] == u))
active = get_active()
sb.text_input("Rename active dataset", value=active["name"], key=f"rename_{active['uid']}",
              on_change=cb_rename, args=(active["uid"],))
c1, c2 = sb.columns(2)
c1.button("Undo last point", on_click=cb_undo, use_container_width=True)
c2.button("Delete dataset", on_click=cb_delete, use_container_width=True)
sb.text_input("New dataset name", key="new_name", placeholder="optional")
sb.button("Add new dataset", on_click=cb_add, use_container_width=True)

sb.header("4. Zoom")
zoom = sb.slider("Zoom", 1.0, 8.0, 1.0, 0.5)
fx = sb.slider("Pan left / right", 0, 100, 50, disabled=zoom == 1.0) / 100
fy = sb.slider("Pan up / down", 0, 100, 50, disabled=zoom == 1.0) / 100

tf, err = build_transform(ss.cal, xv, yv, xlog, ylog)

sb.header("5. Export")
if tf:
    sb.download_button("Download CSV", make_csv(xlabel, ylabel, tf, xlog, ylog),
                       file_name="digitized_data.csv", mime="text/csv",
                       use_container_width=True)
else:
    sb.caption("Finish calibration to enable the download.")

# ------------------------------------------------------------------ main
if ss.pending_mode:
    ss.mode = ss.pending_mode
    ss.pending_mode = None

left_col, right_col = st.columns([3, 2])

with left_col:
    st.radio("Click mode", MODES, key="mode", horizontal=True)
    if ss.mode.startswith("Set"):
        st.caption(f"Click the image to place **{ss.mode[4:]}**, then enter its real value in the sidebar.")
    else:
        st.caption(f"Click on data points. They are added to **{active['name']}**.")
    if err:
        st.warning(err)

    view, box = make_view(img, zoom, fx, fy)
    click = streamlit_image_coordinates(
        view, key=f"img_{ss.counter}_{zoom}_{fx}_{fy}")

    if click:
        px = box[0] + click["x"] * (box[2] - box[0]) / click["width"]
        py = box[1] + click["y"] * (box[3] - box[1]) / click["height"]
        if ss.mode.startswith("Set"):
            key = ss.mode[-2:].lower()
            ss.cal[key] = (px, py)
            ss.pending_mode = NEXT_MODE.get(key)
        else:
            active["pts"].append((px, py))
        touch()
        st.rerun()

with right_col:
    st.subheader(f"Points: {active['name']}")
    if tf is None:
        st.caption("Calibrate the axes to see data values here.")
    else:
        df = pd.DataFrame([to_data(p, tf, xlog, ylog) for p in active["pts"]],
                          columns=["x", "y"], dtype=float)
        edited = st.data_editor(
            df, key=f"editor_{active['uid']}_{ss.ver}", num_rows="dynamic",
            use_container_width=True,
            column_config={"x": st.column_config.NumberColumn(xlabel, format="%.6g"),
                           "y": st.column_config.NumberColumn(ylabel, format="%.6g")})
        clean = edited.dropna()
        if len(clean) != len(df) or not np.allclose(clean.values, df.values, rtol=1e-9, atol=1e-12):
            new_pts = []
            for x, y in clean.values:
                if (xlog and x <= 0) or (ylog and y <= 0):
                    continue  # invalid on a log axis
                new_pts.append(to_pixel(x, y, tf, xlog, ylog))
            active["pts"] = new_pts
            touch()
            st.rerun()
        st.caption("Edit a value (or delete a row) and the mark on the image moves.")
