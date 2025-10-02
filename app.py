import io
import numpy as np
from PIL import Image
import streamlit as st

st.set_page_config(page_title="Sobel Edge (Drag & Drop)", layout="wide")
st.title("🖼️ Drag & Drop → Sobel Edge Detection")

# --- Helpers ---
def to_gray_np(pil_img: Image.Image) -> np.ndarray:
    """PIL Image -> float32 [0,1] grayscale ndarray"""
    if pil_img.mode != "L":
        pil_img = pil_img.convert("L")
    arr = np.array(pil_img).astype(np.float32) / 255.0
    return arr

def reflect_pad(img: np.ndarray, pad: int) -> np.ndarray:
    return np.pad(img, ((pad, pad), (pad, pad)), mode="reflect")

def conv2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Manual 2D convolution (kernel flipped inside) with reflect padding."""
    k = np.flipud(np.fliplr(kernel))
    kh, kw = k.shape
    assert kh == kw and kh % 2 == 1, "Kernel must be odd square"
    pad = kh // 2
    padded = reflect_pad(img, pad)
    H, W = img.shape
    out = np.zeros_like(img, dtype=np.float32)
    for i in range(H):
        for j in range(W):
            region = padded[i:i+kh, j:j+kw]
            out[i, j] = np.sum(region * k, dtype=np.float32)
    return out

def sobel_edges(gray: np.ndarray):
    """Return Gx, Gy, |G| from grayscale image in [0,1]."""
    kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -2, -1],
                   [ 0,  0,  0],
                   [ 1,  2,  1]], dtype=np.float32)
    gx = conv2d(gray, kx)
    gy = conv2d(gray, ky)
    mag = np.hypot(gx, gy)
    # normalize magnitude into [0,1] robustly
    mmin, mmax = float(np.min(mag)), float(np.max(mag))
    if mmax > mmin:
        mag = (mag - mmin) / (mmax - mmin)
    else:
        mag = np.zeros_like(mag)
    return gx, gy, mag

def np_to_pil_gray01(arr01: np.ndarray) -> Image.Image:
    """float [0,1] -> PIL L(0..255)"""
    arr255 = (np.clip(arr01, 0, 1) * 255.0).astype(np.uint8)
    return Image.fromarray(arr255, mode="L")

# --- Sidebar controls ---
with st.sidebar:
    st.header("⚙️ Options")
    max_w = st.slider("Resize width (for speed)", 256, 2048, 1024, 64)
    strength = st.slider("Edge boost (display only)", 1.0, 5.0, 2.0, 0.1)
    thresh_on = st.checkbox("Binary threshold", value=False)
    threshold = st.slider("Threshold (0~1)", 0.0, 1.0, 0.3, 0.01, disabled=not thresh_on)
    show_components = st.checkbox("Show Gx / Gy", value=False)

# --- File uploader ---
file = st.file_uploader("이미지를 여기에 드래그하거나 클릭하여 업로드하세요 (png/jpg/webp)",
                        type=["png", "jpg", "jpeg", "webp"])

# --- Processing & Display ---
if file is None:
    st.info("샘플로 테스트하려면 아무 이미지나 드래그해 보세요.")
else:
    # Read image with PIL
    pil = Image.open(file).convert("RGB")
    # Resize (preserve aspect)
    w, h = pil.size
    if w > max_w:
        new_h = int(h * (max_w / w))
        pil_small = pil.resize((max_w, new_h), Image.BICUBIC)
    else:
        pil_small = pil

    gray = to_gray_np(pil_small)
    gx, gy, mag = sobel_edges(gray)

    # Display boost / threshold for visualization
    disp = np.clip(mag * strength, 0, 1)
    if thresh_on:
        disp = (disp >= threshold).astype(np.float32)

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.subheader("Original")
        st.image(pil_small, use_container_width=True)
    with col2:
        st.subheader("Sobel Edge")
        st.image(np_to_pil_gray01(disp), use_container_width=True, caption="|∇I| (normalized)")

    if show_components:
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Gx")
            # scale to 0..1 for display: center around 0
            gx_disp = (gx - gx.min()) / (gx.max() - gx.min() + 1e-8)
            st.image(np_to_pil_gray01(gx_disp), use_container_width=True)
        with c2:
            st.caption("Gy")
            gy_disp = (gy - gy.min()) / (gy.max() - gy.min() + 1e-8)
            st.image(np_to_pil_gray01(gy_disp), use_container_width=True)

    # Download button
    buf = io.BytesIO()
    np_to_pil_gray01(disp).save(buf, format="PNG")
    st.download_button("🔽 Download edge image (PNG)", data=buf.getvalue(), file_name="sobel_edges.png", mime="image/png")
