import glob
import hashlib
import io
import os
from argparse import Namespace

import cv2
import numpy as np
import streamlit as st
from PIL import Image

import re

import sympy as sp
from sympy.parsing.latex import parse_latex

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models", "mathwriting_ft50k")
CHECKPOINT = os.path.join(MODEL_DIR, "mathwriting_ft50k_cont_e05_step2319.pth")
EXAMPLE_DIR = os.path.join(BASE, "examples")

st.set_page_config(page_title="Handwritten Math Solver", layout="wide")

MODES = ["Auto", "Solve equation", "Differentiate", "Integrate", "Simplify"]

# solving section
def parse(latex_str: str):
    s = latex_str.strip().strip("$")
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\,", " ").replace(r"\;", " ").replace(r"\!", "")
    if r"\int" in s:                          # "d x" -> "dx" so the parser sees the differential
        s = re.sub(r"\bd\s+([a-zA-Z])\b", r"d\1", s)
    errors = []
    for kwargs in ({}, {"backend": "lark"}):
        try:
            return parse_latex(s, **kwargs)
        except Exception as e:
            errors.append(e)
    raise ValueError(f"Could not parse the LaTeX: {errors[0]}")

def solve_latex(latex_str: str, mode: str = "Auto") -> str:
    """Return the answer as a LaTeX string, computed by SymPy."""
    expr = parse(latex_str)
    syms = sorted(expr.free_symbols, key=str)
    x = sp.Symbol("x")
    var = x if (x in syms or not syms) else syms[0]

    if mode == "Solve equation" or (mode == "Auto" and isinstance(expr, sp.Equality)):
        if not isinstance(expr, sp.Equality):
            expr = sp.Eq(expr, 0)
        sols = sp.solve(expr, var)
        if not sols:
            return r"\text{No solution found}"
        return r",\quad ".join(sp.latex(sp.Eq(var, s)) for s in sols)

    if isinstance(expr, sp.Integral) and mode in ("Auto", "Integrate"):
        definite = len(expr.limits[0]) == 3
        return sp.latex(sp.simplify(expr.doit())) + ("" if definite else r" + C")

    if isinstance(expr, sp.Derivative) and mode in ("Auto", "Differentiate"):
        return sp.latex(sp.simplify(expr.doit()))

    if mode == "Differentiate":
        return sp.latex(sp.simplify(sp.diff(expr, var)))
    if mode == "Integrate":
        return sp.latex(sp.integrate(expr, var)) + r" + C"

    result = sp.simplify(expr)
    if result.is_number and not result.is_Integer:
        return sp.latex(result) + r" \approx " + sp.latex(sp.N(result, 6))
    return sp.latex(result)

# loading model section
@st.cache_resource(show_spinner="Loading model...")
def load_model():
    from pix2tex.cli import LatexOCR
    return LatexOCR(Namespace(config=os.path.join(MODEL_DIR, "config.yaml"),
                              checkpoint=CHECKPOINT,
                              no_cuda=False,
                              no_resize=True,
                              temperature=1e-4,))


# preprocess input image
def preprocess(pil: Image.Image, clean: bool) -> Image.Image:
    """Optional cleanup, then fit to pix2tex's size limits and pad to multiples of 32
    (unpadded sizes crash the encoder, as seen during training)."""
    gray = np.array(pil.convert("L"))
    if clean:
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        gray = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 31, 15)
        ys, xs = np.where(gray < 128)
        if len(xs) > 0:                                   # crop to the ink + margin
            m = 20
            y0, y1 = max(0, ys.min() - m), min(gray.shape[0], ys.max() + m)
            x0, x1 = max(0, xs.min() - m), min(gray.shape[1], xs.max() + m)
            gray = gray[y0:y1, x0:x1]
    h, w = gray.shape
    s = min(1.0, 672 / w, 192 / h)
    if s < 1:
        gray = cv2.resize(gray, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    h, w = gray.shape
    H, W = -(-h // 32) * 32, -(-w // 32) * 32
    canvas = np.full((H, W), 255, dtype=np.uint8)
    canvas[:h, :w] = gray
    return Image.fromarray(canvas)

def recenter(pil: Image.Image, cx: float, cy: float, zoom: float) -> Image.Image:
    """View window centered at (cx, cy) in % of the image, zoom 1x = whole image.
    Areas outside the photo are padded with the median paper color."""
    pil = pil.convert("RGB")
    w, h = pil.size
    cw, ch = max(8, int(w / zoom)), max(8, int(h / zoom))
    x0 = int(round(cx / 100 * w - cw / 2))
    y0 = int(round(cy / 100 * h - ch / 2))
    bg = tuple(int(v) for v in np.median(np.array(pil).reshape(-1, 3), axis=0))
    canvas = Image.new("RGB", (cw, ch), bg)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + cw, w), min(y0 + ch, h)
    if sx1 <= sx0 or sy1 <= sy0:                 # window is fully off the photo
        return pil
    canvas.paste(pil.crop((sx0, sy0, sx1, sy1)), (sx0 - x0, sy0 - y0))
    return canvas


# main app
st.title("Handwritten Math Solver")
st.caption("Upload a photo of handwritten math expression, and the app will convert it to LaTeX. Recognition can make mistakes, so manual verification may be required.")

left, right = st.columns([1, 1.15], gap="large")

with left:
    st.subheader("1. Input")
    input_source = st.radio(
        label="Input source",
        options= ["Upload photo", "Webcam", "Examples"], horizontal=True
    )
    source_bytes = None
    if input_source == "Upload photo":
        up = st.file_uploader("", type=["png", "jpg", "jpeg", "webp"])
        if up:
            source_bytes = up.getvalue()
    elif input_source == "Webcam":
        cam = st.camera_input("Take a photo")
        if cam:
            source_bytes = cam.getvalue()
    else:
        ex_files = sorted(glob.glob(os.path.join(EXAMPLE_DIR, "*.[pj][np]g")))
        if ex_files:
            pick = st.selectbox("Example image", ["(none)"] + [os.path.basename(f) for f in ex_files])
            if pick != "(none)":
                with open(os.path.join(EXAMPLE_DIR, pick), "rb") as fh:
                    source_bytes = fh.read()
        else:
            st.info("Put a few images in an `examples/` folder next to app.py.")

with st.sidebar:
    st.header("Recenter")
    cx = st.slider("Horizontal center (%)", 0, 100, 50)
    cy = st.slider("Vertical center (%)", 0, 100, 50)
    zoom = st.slider("Zoom", 1.0, 5.0, 1.0, 0.1)

# Run recognition whenever the image or settings change (before the text box is drawn).
if source_bytes:
    sig = hashlib.md5(source_bytes).hexdigest() + CHECKPOINT + f"|{cx}|{cy}|{zoom}"
    original = Image.open(io.BytesIO(source_bytes))
    framed = recenter(original, cx, cy, zoom)
    processed = preprocess(framed, clean=True)
    if st.session_state.get("sig") != sig:
        try:
            with st.spinner("Recognizing..."):
                model = load_model()
                st.session_state["latex"] = model(processed).strip()
        except Exception as e:
            st.session_state["latex"] = ""
            st.session_state["rec_error"] = str(e)
        else:
            st.session_state.pop("rec_error", None)
        st.session_state["sig"] = sig

with left:
    if source_bytes:
        c1, c2 = st.columns(2)
        c1.image(framed, caption="Original (framed)", use_container_width=True)
        c2.image(processed, caption="What the model sees", use_container_width=True)

with right:
    st.subheader("2. Recognized LaTeX (editable)")
    if st.session_state.get("rec_error"):
        st.error(f"Recognition failed: {st.session_state['rec_error']}")
    latex_text = st.text_area("Edit if the model made a mistake", key="latex", height=90)
    if latex_text.strip():
        st.latex(latex_text)

    st.subheader("3. Solve")
    mode = st.radio("Problem type", MODES, horizontal=True,
                    help="Auto detects equations, integrals and derivatives. Pick a type if it guesses wrong.")
    if st.button("Solve", type="primary", disabled=not latex_text.strip()):
        try:
            with st.spinner("Solving..."):
                answer = solve_latex(latex_text, mode)
        except Exception as e:
            st.error(f"Couldn't solve this: {e}")
        else:
            st.success("Answer")
            st.latex(answer)