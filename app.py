import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import gradio as gr

SCALE = 3
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

model = SRCNN(n1=64, n2=32).to(device)
model.load_state_dict(torch.load("srcnn_915_n32.pth", map_location=device))
model.eval()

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
    if input_img is None:
        return None, None
    
    img = input_img.convert("RGB")
    w, h = img.size

    if simulate_downscale:
        # Ödev değerlendirmesi için: önce x3 küçültüp sonra x3 büyütme simülasyonu
        w_crop, h_crop = w - (w % SCALE), h - (h % SCALE)
        img_hr = img.crop((0, 0, w_crop, h_crop))
        img_lr = img_hr.resize((w_crop // SCALE, h_crop // SCALE), Image.BICUBIC)
        bicubic_img = img_lr.resize((w_crop, h_crop), Image.BICUBIC)
    else:
        # Doğrudan x3 süper çözünürlük büyütme
        bicubic_img = img.resize((w * SCALE, h * SCALE), Image.BICUBIC)

    y_in, cb_in, cr_in = rgb_to_ycbcr_channels(bicubic_img)
    inp_tensor = torch.from_numpy(y_in).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        y_out = model(inp_tensor).squeeze().cpu().numpy()

    srcnn_img = ycbcr_to_rgb(y_out, cb_in, cr_in)
    return bicubic_img, srcnn_img

demo = gr.Interface(
    fn=super_resolve,
    inputs=[
        gr.Image(type="pil", label="Girdi Görüntüsü Yükle"),
        gr.Checkbox(
            value=True,
            label="Önce ×3 küçültüp tekrar büyüt (Makale/Test simülasyonu)"
        ),
    ],
    outputs=[
        gr.Image(type="pil", label="Taban Çizgisi: Klasik Bikübik Ara Değerleme (×3)"),
        gr.Image(type="pil", label="Model Çıktısı: SRCNN (9-1-5, ×3)"),
    ],
    title="SRCNN (ECCV 2014) — Tek Görüntü Süper Çözünürlük (×3)",
    description=(
        "Dong ve diğ. (ECCV 2014) SRCNN (9-1-5) modelinin PyTorch yeniden üretimi. "
        "Yalnızca çıkarım (inference) modunda çalışır ve yüklenen görüntüler sunucuda saklanmaz."
    ),
    flagging_mode="never"  # Yüklenen görüntülerin sunucuda saklanmasını engeller
)

if __name__ == "__main__":
    demo.launch()
