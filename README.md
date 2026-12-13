# 🌫️ Pekin Hava Kalitesi (PM2.5) ve AQI Tahmini: GRU, Bi-LSTM ve Attention-LSTM Karşılaştırması

Bu proje, Pekin'deki 12 farklı hava kalitesi gözlem istasyonundan elde edilen çok değişkenli meteorolojik ve kirletici zaman serisi verilerini kullanarak gelecek saatteki ince partikül madde (**PM2.5**) yoğunluğunu tahmin eden derin öğrenme tabanlı bir erken uyarı ve karar destek sistemidir.

Tahmin edilen PM2.5 değerleri, **US EPA** standartlarına göre **Hava Kalitesi İndeksi (AQI)** skoruna dönüştürülerek etkileşimli bir **Gradio** web arayüzü üzerinden gerçek zamanlı sağlık uyarılarıyla sunulmaktadır.

> **Geliştirme Ortamı:** Tüm veri indirme, ön işleme, GPU hızlandırmalı model eğitimi, hata analizleri ve canlı demo adımları **Google Colab** üzerinde geliştirilmiştir.

---

## 📋 İçindekiler
- [Proje Hakkında](#-proje-hakkında)
- [Veri Seti ve Öznitelikler](#-veri-seti-ve-öznitelikler)
- [Veri Ön İşleme Hattı](#-veri-ön-i̇şleme-hattı)
- [Model Mimarileri](#-model-mimarileri)
- [Google Drive & Proje Yapısı](#-google-drive--proje-yapısı)
- [Google Colab Üzerinde Çalıştırma](#-google-colab-üzerinde-çalıştırma)
- [Değerlendirme ve Karşılaştırma](#-değerlendirme-ve-karşılaştırma)
- [Gradio Canlı Tahmin Paneli](#-gradio-canlı-tahmin-paneli)
- [Proje Ekibi](#-proje-ekibi)

---

## 🎯 Proje Hakkında

Hava kirliliği; meteorolojik koşullar (sıcaklık, nem, basınç, yağış, rüzgar hızı ve yönü) ile diğer atmosferik kirleticilerin zamansal etkileşimi sonucunda şekillenir. Bu projede:
1. Geçmiş **24 saatlik** çok değişkenli sensör gözlemlerinden gelecek **1. saatin** PM2.5 konsantrasyonu tahmin edilmektedir.
2. Zaman serisi modellemesinde öne çıkan üç derin öğrenme mimarisi (**GRU**, **Bi-LSTM** ve **Attention-LSTM**) adil kıyaslama amacıyla aynı veri hattı ve hiperparametrelerle eğitilmiştir.
3. Modeller genel test doğruluğunun yanı sıra halk sağlığı açısından kritik olan **ekstrem kirlilik anlarında** gösterdikleri tahmin başarısına göre analiz edilmiştir.

---

## 📊 Veri Seti ve Öznitelikler

Projede **UCI Beijing Multi-Site Air-Quality Data (2013–2017)** veri seti kullanılmıştır. Veri seti, Pekin'in 12 farklı istasyonuna (*Dongsi, Aotizhongxin, Changping, Dingling, Guanyuan, Gucheng, Huairou, Nongzhanguan, Shunyi, Tiantan, Wanliu, Wanshouxigong*) ait saatlik ölçümleri içerir.

Ön işleme sonrasında modele **30 öznitelik** girdi olarak verilmektedir:

| Kategori | Değişkenler | Açıklama / Birim |
| :--- | :--- | :--- |
| **Hedef Değişken** | `PM2.5` | İnce partikül madde yoğunluğu |
| **Hava Kirleticileri** | `PM10`, `SO2`, `NO2`, `CO`, `O3` | Diğer atmosferik gaz ve partikül ölçümleri |
| **Meteorolojik Veriler** | `TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM` | Sıcaklık, Basınç, Çiy Noktası, Yağış, Rüzgar Hızı |
| **Rüzgar Yönü** | `wd` (16 yön) | One-Hot Encoding ile sayısallaştırılmış rüzgar yönü sütunları |
| **Döngüsel Zaman** | `hour_sin`, `hour_cos`, `month_sin`, `month_cos` | Saatlik ve mevsimsel periyodikliği koruyan sinüs/kosinüs dönüşümleri |

---

## ⚙️ Veri Ön İşleme Hattı

1. **İstasyon Bazlı Temizleme ve Enterpolasyon:** 12 istasyonun CSV dosyaları kronolojik sıraya dizilmiş; sayısal sensör sütunlarındaki kısa süreli kopukluklar zamansal sürekliliği bozmamak için `limit=6` sınırıyla **lineer enterpolasyon**, kategorik rüzgar yönü (`wd`) ise `ffill/bfill` ile doldurulmuştur.
2. **Öznitelik Mühendisliği:** Rüzgar yönü (`wd`) One-Hot Encoding ile kodlanmış; saat (`24`) ve ay (`12`) döngüleri sinüs-kosinüs bileşenlerine dönüştürülerek toplam **30 girdi özniteliği** oluşturulmuştur.
3. **Sızıntısız Kronolojik Bölme (Leakage-Free Split):** Her istasyon kendi içinde zaman sırası bozulmadan **%70 Eğitim (Train)**, **%15 Doğrulama (Validation)** ve **%15 Test** olarak ayrılmıştır. `MinMaxScaler` (girdiler ve hedef `PM2.5` için ayrı scaler) yalnızca eğitim setine `fit` edilmiştir.
4. **Kayan Pencere (Sliding Window):** Her istasyon için ayrı ayrı oluşturulan kayan pencerelerle geçmiş 24 saati kapsayan tensörleri ve takip eden saatin hedef değeri üretilmiştir.

---

## 🧠 Model Mimarileri

Tüm modeller **PyTorch** ile geliştirilmiş; `MSELoss`, `Adam (lr=1e-3)`, `ReduceLROnPlateau (factor=0.5, patience=2)` ve `EarlyStopping (patience=5)` ayarlarıyla 25 epoch boyunca eğitilmiştir:

- **GRU (`GRUModel`):** 2 katmanlı GRU (`hidden_dim=64`, `dropout=0.2`) + tam bağlantılı regresyon başlığı (`Linear(64 -> 32) -> ReLU -> Linear(32 -> 1)`).
- **Bi-LSTM (`BiLSTMModel`):** 24 saatlik pencere içindeki meteorolojik bağlamı hem ileri hem geri yönde işleyen çift yönlü 2 katmanlı LSTM (`hidden_dim=64`, `dropout=0.2`) + regresyon başlığı (`Linear(128 -> 32) -> ReLU -> Linear(32 -> 1)`).
- **Attention-LSTM (`AttentionLSTMModel`):** 2 katmanlı LSTM çıktıları üzerine eklenen özel **Temporal Attention** katmanı sayesinde, geçmiş 24 saatin her bir adımına dinamik önem ağırlığı atayan ve tahmin kararını görselleştirebilen açıklanabilir mimari.

---

## 📁 Google Drive & Proje Yapısı

```text
DerinOgrenme_HavaKalitesi/
├── data/
│   ├── raw/                             # UCI 12 istasyon ham CSV dosyaları (PRSA_Data_*.csv)
│   └── processed/
│       ├── processed_data.npz           # X_train, y_train, X_val, y_val, X_test, y_test, test_dates, test_stations
│       ├── feature_scaler.pkl           # Eğitim setine fit edilmiş girdi ölçekleyici
│       ├── target_scaler.pkl            # Eğitim setine fit edilmiş PM2.5 ölçekleyici
│       └── feature_cols.pkl             # 30 öznitelik isim listesi
├── models/
│   ├── best_gru.pt                      # En düşük val_loss değerine sahip GRU ağırlıkları
│   ├── best_bilstm.pt                   # En düşük val_loss değerine sahip Bi-LSTM ağırlıkları
│   └── best_attentionlstm.pt            # En düşük val_loss değerine sahip Attention-LSTM ağırlıkları
├── gru_bilstm_loss.png                  # GRU ve Bi-LSTM Train/Validation Loss grafikleri
├── attention_weights.png                # Pik kirlilik anlarında geçmiş 24 saat attention dağılımı
├── model_tahmin_karsilastirma.png       # Dongsi istasyonu 7 günlük Gerçek vs. Model tahmin grafiği
├── model_karsilastirma_tablosu.csv      # Üç modelin test metrikleri karşılaştırma tablosu
└── README.md                            # Proje dokümantasyonu
```

---

## 🚀 Google Colab Üzerinde Çalıştırma

1. **GPU Çalışma Zamanı:** Google Colab üzerinde `Çalışma Zamanı > Çalışma zamanı türünü değiştir > T4 GPU` seçeneğini aktif edin.
2. **Veri İndirme ve Ön İşleme:** İlk hücreyi çalıştırarak Google Drive'ı bağlayın (`drive.mount`), UCI veri setini otomatik indirin ve `processed_data.npz` dosyasını oluşturun.
3. **Model Eğitimleri:** Sırasıyla `GRUModel`, `BiLSTMModel` ve `AttentionLSTMModel` eğitim hücrelerini çalıştırarak en iyi model ağırlıklarını `models/` klasörüne kaydedin.
4. **Karşılaştırmalı Analiz:** Test değerlendirme hücresini çalıştırarak `model_karsilastirma_tablosu.csv` ve sunum grafiklerini üretin.
5. **Canlı Demo Başlatma:** Son hücredeki `demo.launch(share=True, debug=True)` komutu çalıştırıldığında etkileşimli Gradio arayüzü doğrudan Colab hücre çıktısı içinde açılır (isteğe bağlı olarak üretilen `*.gradio.live` bağlantısı üzerinden harici tarayıcıda da görüntülenebilir).

---

## 📈 Değerlendirme ve Karşılaştırma

Modeller test seti üzerinde gerçek ölçeğe geri dönüştürülmüş tahminler üzerinden **MAE**, **RMSE**, **R²** ve **Pik Kirlilik (PM2.5 > 150) RMSE** metrikleri ile değerlendirilmiştir:

| Model Mimarisi | Genel MAE (µg/m³) | Genel RMSE (µg/m³) | R² Skoru | Pik Kirlilik RMSE (>150) |
| :--- | :---: | :---: | :---: | :---: |
| **GRU** | **14.72** | **25.36** | **0.9266** | **43.74** |
| **Attention-LSTM** | 15.52 | 28.03 | 0.9103 | 51.01 |
| **Bi-LSTM** | 15.35 | 28.95 | 0.9043 | 54.75 |

> **Bulguların Değerlendirilmesi:** Deney sonuçlarına göre **GRU** mimarisi, daha az parametreye sahip sade geçit yapısı sayesinde 24 saatlik meteorolojik pencerelerde aşırı öğrenmeye (overfitting) karşı daha dirençli kalarak hem genel test setinde (**14.72 µg/m³ MAE**, **25.36 µg/m³ RMSE**, **0.9266 R²**) hem de ekstrem pik kirlilik dönemlerinde (**43.74 µg/m³ RMSE**) en yüksek tahmin başarısını elde etmiştir. **Attention-LSTM** ise RMSE (**28.03 µg/m³**), R² (**0.9103**) ve pik kirlilik (**51.01 µg/m³**) metriklerinde Bi-LSTM'i geride bırakarak 2. sıraya yerleşmiş, aynı zamanda geçmiş 24 saatin hangi adımlarının tahmine ağırlık verdiğini görselleştirerek modele **açıklanabilirlik (XAI)** kazandırmıştır.

---

## 🖥️ Gradio Canlı Tahmin Paneli

**Gradio** ve **Plotly** kullanılarak geliştirilen etkileşimli karar destek paneli şu işlevleri sunar:
- **İstasyon ve Model Seçimi:** Pekin'deki 12 istasyon ve 3 model mimarisi (`GRU`, `Bi-LSTM`, `Attention-LSTM`) arasında anlık geçiş.
- **Zaman Çizelgesi Kaydırıcısı:** Test veri seti üzerinde istenen tarih ve saate giderek anlık tahmin, gerçek ölçüm ve mutlak hata takibi.
- **US EPA AQI Sağlık Uyarı Kartı:** Tahmin edilen PM2.5 değerine göre dinamik renk değiştiren sağlık uyarı banner'ı (*0–50 İyi, 51–100 Orta, 101–150 Hassas Gruplar İçin Sağlıksız, 151–200 Sağlıksız, 201–300 Çok Sağlıksız, 301+ Tehlikeli*).
- **İnteraktif Grafikler:** Seçilen anın etrafındaki 48 saatlik Gerçek vs. Tahmin PM2.5 eğrisi ve `Attention-LSTM` seçiliyken geçmiş 24 saatin (`t-24` ... `t-1`) tahmine etki ağırlıkları.

---
