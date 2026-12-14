# SRCNN (ECCV 2014) — Makale Yeniden Üretimi ve Ablasyon Analizi

Bu depo, Dong ve diğ. (ECCV 2014) tarafından önerilen **Learning a Deep Convolutional Network for Image Super-Resolution (SRCNN)** çalışmasının **Set5** kıyaslama veri kümesi üzerindeki **$\times 3$ büyütme (upscaling)** başarım iddiasını yeniden üretmektedir. Çalışma kapsamında klasik bikübik ara değerleme taban çizgisi, standart SRCNN (`9-1-5, n2=32`) modeli, orta katman filtre sayısının yarıya indirildiği (`n2=16`) ablasyon deneyi ve etkileşimli Streamlit çıkarım arayüzü yer almaktadır.

- **Canlı Web Arayüzü (Streamlit):** https://srcnn-super-resolution.streamlit.app/
- **GitHub Deposu:** https://github.com/Ertugrul-Kaya/srcnn-super-resolution

---

## 1. Proje Yapısı

```text
srcnn-super-resolution/
├── README.md           # Kurulum, veri/ağırlık bağlantıları ve çalıştırma talimatları
├── srcnn_yeniden_uretim.py  # Taban çizgisi, SRCNN (n2=32) ve Ablasyon (n2=16) eğitim/değerlendirme betiği
├── app.py              # Streamlit web arayüzü (yalnızca çıkarım / inference)
└── requirements.txt    # Gerekli Python kütüphaneleri
```

*(Not: Teslim yönergesi gereği TRACDEX `.zip` arşivine veri setleri ve `.pth` ağırlık dosyaları dahil edilmemiştir.)*

---

## 2. Ortam Kurulumu

Python 3.10 veya üzeri bir ortamda gerekli kütüphaneleri kurmak için proje kök dizininde aşağıdaki komutu çalıştırın:

```bash
pip install -r requirements.txt
```

**Temel Bağımlılıklar (`requirements.txt`):**
- `torch`
- `numpy`
- `pillow`
- `scikit-image`
- `streamlit`

---

## 3. Veri Setlerinin ve Eğitilmiş Model Ağırlıklarının İndirilmesi

### A. Eğitim ve Test Veri Setleri (`T91` ve `Set5`)
Eğitim için **T91** (91 adet kayıpsız görüntü) ve değerlendirme için **Set5** (5 adet test görüntüsü) veri kümeleri kullanılmaktadır:
- **İndirme Bağlantısı:** [Google Drive Veri Seti Arşivi](https://drive.google.com/drive/folders/1pRmhEmmY-tPF7uH8DuVthfHoApZWJ1QU)
- İndirilen `T91.zip` ve `Set5.zip` dosyalarını proje kök dizinindeki `data/` klasörü altına aşağıdaki yapıda çıkarın:

```text
data/
├── T91/    # 91 adet eğitim görüntüsü (.png / .bmp)
└── Set5/   # baby.png, bird.png, butterfly.png, head.png, woman.png
```

### B. Eğitilmiş Model Ağırlıkları (`.pth`)
Sıfırdan yeniden eğitim yapmadan doğrudan değerlendirme veya web arayüzünü yerel ortamda çalıştırmak isterseniz önceden eğitilmiş ağırlık dosyalarını GitHub deposundan indirebilirsiniz:
- **Ana Model Ağırlığı (`srcnn_915_n32.pth`):** https://github.com/Ertugrul-Kaya/srcnn-super-resolution/blob/main/srcnn_915_n32.pth
- **Ablasyon Model Ağırlığı (`srcnn_915_n16.pth`):** https://github.com/Ertugrul-Kaya/srcnn-super-resolution/blob/main/srcnn_915_n16.pth

---

## 4. Ana Sonucu Üreten Tek Komut

Taban çizgisi (Bikübik $\times 3$), standart SRCNN (`9-1-5, n2=32`) ve ablasyon (`9-1-5, n2=16`) modellerini eğitip Set5 üzerindeki görüntü bazlı ve ortalama PSNR/SSIM karşılaştırma tablosunu tek komutla üretmek için:

```bash
python srcnn_yeniden_uretim.py
```

Web arayüzünü yerel bilgisayarda başlatmak için (kök dizinde `srcnn_915_n32.pth` bulunmalıdır):

```bash
streamlit run app.py
```

---

## 5. Özet Deneysel Sonuçlar (Set5, $\times 3$ Ölçeği)

| Yöntem | Set5 Ortalama PSNR (dB) | Set5 Ortalama SSIM | Bikübik Üzerine Kazanç |
| :--- | :---: | :---: | :---: |
| **Bikübik Taban Çizgisi ($\times 3$)** | 30.40 | 0.8806 | — |
| **SRCNN 9-1-5 ($n_2=32$)** | **31.40** | **0.8993** | **+1.00 dB** |
| **SRCNN Ablasyon ($n_2=16$)** | 31.11 | 0.8954 | +0.71 dB |

---

## 6. Kullanılan Kodların ve Ağırlıkların Kaynakları

- **Model Mimarisi ve Eğitim Akışı:** C. Dong, C. C. Loy, K. He ve X. Tang, *"Learning a Deep Convolutional Network for Image Super-Resolution"*, ECCV 2014 makalesindeki 9-1-5 SRCNN tanımına dayanılarak PyTorch ile sıfırdan uygulanmıştır.
- **Model Ağırlıkları (`srcnn_915_n32.pth`, `srcnn_915_n16.pth`):** Herhangi bir dış ön-eğitimli ağırlık kullanılmamış; ağırlıklar T91 veri kümesi üzerinde 200 epoch boyunca sıfırdan ($\mathcal{N}(0, 0.001^2)$ başlatma ile) eğitilmiştir.
- **Metrik Hesaplamaları:** PSNR ve SSIM ölçümleri `scikit-image` (`skimage.metrics`) kütüphanesinin `peak_signal_noise_ratio` ve `structural_similarity` fonksiyonları ile parlaklık (Y) kanalı ve `shave=3` kenar kırpma protokolü uygulanarak hesaplanmıştır.
