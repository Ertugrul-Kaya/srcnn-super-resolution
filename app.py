import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import streamlit as st

st.set_page_config(page_title="SRCNN (ECCV 2014) — Süper Çözünürlük", layout="wide")

SCALE = 3
device = torch.device("cpu")

class SRCNN(nn.Module):
    def __init__(self, n1=64, n2=32):
        super().__init__()
        self.conv1 = nn.Conv2d(1, n1, kernel_size=9, padding=4)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(n1, n2, kernel_size=1, padding=0)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv3 = nn.Conv2d(n2, 1, kernel_size=5, padding=2)

    def forward(self, x):
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        return self.conv3(x)

@st.cache_resource
def load_model():
    m = SRCNN(n1=64, n2=32).to(device)
    m.load_state_dict(torch.load("srcnn_915_n32.pth", map_location=device))
    m.eval()
    return m

model = load_model()

def rgb_to_ycbcr_channels(img: Image.Image):
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    y  = 16.0  + (65.481 * r + 128.553 * g + 24.966 * b) / 255.0
    cb = 128.0 + (-37.797 * r - 74.203 * g + 112.0 * b) / 255.0
    cr = 128.0 + (112.0 * r - 93.786 * g - 18.214 * b) / 255.0
    return y / 255.0, cb, cr

def ycbcr_to_rgb(y_norm: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> Image.Image:
    y = np.clip(y_norm * 255.0, 16.0, 235.0) - 16.0
    cb = cb - 128.0
    cr = cr - 128.0
    r = 1.164383 * y + 1.596027 * cr
    g = 1.164383 * y - 0.391762 * cb - 0.812968 * cr
    b = 1.164383 * y + 2.017232 * cb
    rgb = np.stack([r, g, b], axis=-1)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))

def super_resolve(input_img: Image.Image, simulate_downscale: bool):
    img = input_img.convert("RGB")
    if max(img.size) > 600:
        img.thumbnail((600, 600), Image.BICUBIC)
    w, h = img.size

    if simulate_downscale:
        w_crop, h_crop = w - (w % SCALE), h - (h % SCALE)
        img_hr = img.crop((0, 0, w_crop, h_crop))
        img_lr = img_hr.resize((w_crop // SCALE, h_crop // SCALE), Image.BICUBIC)
        bicubic_img = img_lr.resize((w_crop, h_crop), Image.BICUBIC)
    else:
        bicubic_img = img.resize((w * SCALE, h * SCALE), Image.BICUBIC)

    y_in, cb_in, cr_in = rgb_to_ycbcr_channels(bicubic_img)
    inp_tensor = torch.from_numpy(y_in).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        y_out = model(inp_tensor).squeeze().cpu().numpy()

    srcnn_img = ycbcr_to_rgb(y_out, cb_in, cr_in)
    return bicubic_img, srcnn_img

st.title("SRCNN (ECCV 2014) — Tek Görüntü Süper Çözünürlük (×3)")
st.markdown(
    "Dong ve diğ. (ECCV 2014) **SRCNN (9-1-5, n₂=32)** modelinin PyTorch yeniden üretimi. "
    "Yalnızca çıkarım (inference) modunda çalışır ve yüklenen görüntüler sunucuda saklanmaz."
)

uploaded_file = st.file_uploader("Girdi Görüntüsü Yükle (PNG, JPG, BMP)", type=["png", "jpg", "jpeg", "bmp"])
simulate_downscale = st.checkbox(
    "Önce ×3 küçültüp tekrar büyüt (Makale/Test simülasyonu)",
    value=True
)

if uploaded_file is not None:
    input_img = Image.open(uploaded_file)
    with st.spinner("Görüntü işleniyor..."):
        bicubic_img, srcnn_img = super_resolve(input_img, simulate_downscale)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Taban Çizgisi: Klasik Bikübik Ara Değerleme (×3)")
        st.image(bicubic_img, use_container_width=True)
    with col2:
        st.subheader("Model Çıktısı: SRCNN (9-1-5, ×3)")
        st.image(srcnn_img, use_container_width=True)

if __name__ == "__main__":
    demo.launch()
