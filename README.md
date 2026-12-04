```
# 🍽️ Yelp Restoran Analizi: Müşteri Segmentasyonu ve ML Kapanma Riski Erken Uyarı Sistemi

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Google BigQuery](https://img.shields.io/badge/Google_BigQuery-Data_Warehouse-4285F4?style=for-the-badge&logo=google-cloud&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-ROC--AUC_0.90-2EA44F?style=for-the-badge)
![Looker Studio](https://img.shields.io/badge/Looker_Studio-BI_Dashboard-F9AB00?style=for-the-badge&logo=google-analytics&logoColor=white)

## 📌 Proje Özeti

Bu proje, **52.234 Yelp restoranının** operasyonel özelliklerini, kullanıcı etkileşim geçmişini (check-in ve yorumlar) ve kısa müşteri ipucu metinlerini (NLP) birleştirerek uçtan uca bir **Veri Bilimi ve İş Zekası (BI) Karar Destek Sistemi** sunar.

Proje iki temel analitik katman üzerine inşa edilmiştir:
1. **Davranışsal Segmentasyon (Unsupervised Learning — K-Means):** Restoranları operasyonel kimlikleri, fiyat seviyeleri ve dijital etkileşim yoğunluklarına göre **6 stratejik segmente** ayırır.
2. **Kapanma Riski ve Erken Uyarı Sistemi (Supervised Learning — LightGBM & SHAP):** Geçmişte kapanmış (`is_open = 0`) işletmelerin kapanma öncesi sinyallerini öğrenerek, şu an **aktif olan (`is_open = 1`)** işletmeler için %0–%100 arası kapanma olasılığı hesaplar ve **%70 üzeri risk taşıyan 4.128 aktif restoranı** erken uyarı listesine alır.

🔗 **Canlı İnteraktif Dashboard:** `[Looker Studio Rapor Linkini Buraya Ekleyin]`

---

## 🏗️ Uçtan Uca Veri Mimarisi ve Teknoloji Yığını

```text
[Yelp Open Dataset] ──▶ [Fivetran ETL] ──▶ [Google BigQuery (Data Warehouse)]
                                                    │
                    ┌───────────────────────────────┴───────────────────────────────┐
                    ▼                                                               ▼
      [Python / Google Colab (ML Pipeline)]                           [SQL Feature Engineering]
      ├── K-Means Clustering (6 Segment)                              ├── Active Check-in Years
      ├── LightGBM Classifier (0.90 ROC-AUC)                          ├── NLP Tip Sentiment Ratios
      └── SHAP Explainability Analysis                                └── City & Category Competition
                    │                                                               │
                    └───────────────────────────────┬───────────────────────────────┘
                                                    ▼
                                [BigQuery: restaurants_predicted_risk]
                                                    │
                                                    ▼
                            [Looker Studio 5 Sayfalık Yönetici Dashboard'u]

```

* **Veri Ambarı & ETL:** Google BigQuery, Fivetran, SQL
* **Veri İşleme & NLP:** Python (`Pandas`, `NumPy`, `Regex / Keyword Sentiment Mining`)
* **Makine Öğrenmesi:** `Scikit-Learn` (K-Means, Random Forest), `XGBoost`, `LightGBM`, `SHAP`
* **Görselleştirme & BI:** Google Looker Studio

---

## 🔍 Özellik Mühendisliği (Feature Engineering)

Modelin yalnızca yüzeysel yıldız puanına (`stars`) bağımlı kalmaması için ham tablolar birleştirilerek **4 ana boyutta** yeni öznitelikler türetilmiştir:

| Boyut | Türetilen Değişkenler | İş Mantığı ve Analitik Katkısı |
| --- | --- | --- |
| **Zamansal Etkileşim** | `active_checkin_years`, `weekend_checkin_ratio`, `night_checkin_ratio` | Birikimli check-in yanılsamasını aşarak işletmenin kaç farklı yıl boyunca kesintisiz müşteri trafiği çektiğini ölçer. |
| **NLP İpucu Madenciliği** | `negative_tip_ratio`, `positive_tip_ratio`, `total_tips` | Müşteri ipucu metinlerindeki şikayet sinyallerini (`slow`, `dirty`, `rude`, `expensive`, `cold`, `wait`) oranlar. |
| **Operasyonel Esneklik** | `has_delivery`, `has_takeout`, `accepts_reservations`, `has_free_wifi`, `is_good_for_kids` | Fiziksel masa satışına bağımlılık yerine çok kanallı gelir (teslimat/paket servis) dayanıklılığını ölçer. |
| **Pazar & Rekabet Baskısı** | `city_restaurant_count`, `category_freq`, `category_count` | İşletmenin bulunduğu şehirdeki rekabet yoğunluğunu ve ana kategorisinin tarihsel kapanma kırılganlığını yakalar. |

---

## 📊 Restoran Segmentasyonu: 6 Stratejik Profil (K-Means)

52.234 restoran üzerinde gerçekleştirilen kümeleme analizi sonucunda ortaya çıkan 6 işletme profili ve Yelp için geliştirilen aksiyon planları:

| Küme | Segment Adı | Restoran Sayısı (%) | Ort. Puan | Ort. Check-in | Temel Karakteristik | Stratejik Aksiyon Önerisi |
| --- | --- | --- | --- | --- | --- | --- |
| **Küme 0** | Ekonomik & Paket Servis Odaklı | 7.499 (%14,4) | 2,22 | 37,8 | %81,9 paket servis, %81,2 düşük fiyat seviyesi; düşük puan ama yüksek hayatta kalma oranı. | Olumsuz paket servis yorumlarına odaklanarak operasyonel kaliteyi artırmak. |
| **Küme 1** | Aile Dostu & Düşük Etkileşimli | 8.940 (%17,1) | 3,75 | 19,4 | %86,8 çocuk dostu; memnuniyet yüksek ancak dijital görünürlük zayıf. | Aile keşif listeleri ve düşük etkileşimli işletmelere özel görünürlük kampanyaları. |
| **Küme 2** | Yüksek Etkileşimli Sosyal Barlar | 7.728 (%14,8) | 3,82 | 680,3 | %70,9 full bar, %65,4 ücretsiz Wi-Fi; ekosistemin en yüksek etkileşimli grubu. | Sponsorlu listeleme, reklam modelleri ve etkinlik rezervasyon iş birlikleri. |
| **Küme 3** | Düşük Etkileşimli Spor Barları | 7.610 (%14,6) | 3,35 | 89,8 | %87 full bar, %61,8 rezervasyon; etkileşim kaybı yaşayan kırılgan bar segmenti. | Maç günleri ve özel etkinliklere yönelik hedefli keşif kampanyaları. |
| **Küme 4** | Aile Dostu & Yüksek Puanlı | 10.938 (%20,9) | 3,86 | 172,1 | En büyük segment ve en yüksek ortalama puan (%91,7 çocuk dostu). | Organik öneri algoritmalarında öne çıkararak benchmark profil olarak konumlandırmak. |
| **Küme 5** | Eksik Profilli & Yüksek Puanlı | 9.519 (%18,2) | 3,82 | 24,5 | Puan yüksek ancak Wi-Fi (%69,3), alkol (%90,8) ve fiyat (%67,9) bilgileri eksik. | Eksik profil tamamlama teşvikleri ile keşfedilebilirliği artırmak. |

---

## 🤖 Makine Öğrenmesi & SHAP Açıklanabilirlik Bulguları

Sınıf dengesizliği (`class_weight='balanced'`) dikkate alınarak **Random Forest**, **XGBoost** ve **LightGBM** algoritmaları karşılaştırılmış; en dengeli sınıflandırma başarısını sunan **LightGBM** modeli prodüksiyon tahminleri için seçilmiştir:

* **ROC-AUC Skoru:** `0.899` (~`0.90`)
* **F1-Skoru:** `0.751`
* **Risk Segmentasyonu (Aktif İşletmeler):**
* 🔴 **Yüksek Risk (`%70+`):** `4.128` aktif restoran *(Acil müdahale ve erken uyarı grubu)*
* 🟠 **Orta Risk (`%40–%70`):** İzleme gerektiren geçiş grubu
* 🟢 **Düşük Risk (`<%40`):** Operasyonel ve dijital olarak sağlıklı işletmeler



### 💡 Temel İş İçgörüleri (SHAP Analizi)

1. **Aktif Etkileşim Yılı (`active_checkin_years`) #1 Belirleyicidir:** Kümülatif yorum sayısından ziyade işletmenin kaç farklı yıl boyunca kesintisiz check-in aldığı hayatta kalmayı belirler. `3–4+` yıl aktif kalan işletmelerde kapanma riski dramatik biçimde düşer.
2. **Teslimat Kanalı (`has_delivery`) Hayat Kurtarır:** SHAP analizinde 2. sırada yer alan teslimat hizmeti, ortalama kapanma riskini yaklaşık **14 puan** aşağı çekmektedir.
3. **"Yüksek Puan Tuzağı":** *Fresh Healthy Cafe* (3,5 puan — `%99,1` risk) ve *Jalapeño's 2* (4,5 puan — `%97,7` risk) örneklerinde görüldüğü üzere; yüksek yıldız puanı tek başına yeterli değildir. Dijital etkileşimi duraksayan ve teslimat kanalı bulunmayan işletmeler sessizce kapanma riskine girmektedir.

---

## 📈 Looker Studio Dashboard Mimarisi (5 Sayfa)

Rapor, yöneticilerin makro görünümden işletme bazlı mikro aksiyonlara inebilmesi için **5 sayfa** olarak tasarlanmıştır:

1. **Genel Bakış & KPI Özeti:** Toplam restoran hacmi, aktif/kapalı oranları, puan ve yorum dağılımları.
2. **Coğrafi & Kategori Analizi:** Şehir bazlı yoğunluk haritaları ve kategori kırılımında performans kıyaslamaları.
3. **Müşteri Etkileşimi & NLP İpucu Analizi:** Check-in trendleri ve müşteri şikayet anahtar kelimelerinin puanlara etkisi.
4. **K-Means Restoran Segmentasyonu:** 6 kümenin karşılaştırmalı metrikleri ve küme bazlı strateji kartları.
5. **ML Kapanma Riski ve Erken Uyarı Sistemi:**
* LightGBM model performans kartları (`0,90` ROC-AUC, `4.128` yüksek riskli aktif işletme)
* Aktif restoranların risk segmenti dağılımı (Halka Grafik)
* Kategorilere göre ortalama kapanma riski (`Cafes`, `Barbeque`, `Bars` vb.)
* **Erken Uyarı Restoran İzleme Listesi:** Teslimat durumu, puan, check-in çubukları ve kırmızı ısı haritalı risk skorlarıyla sıralanmış müdahale tablosu
* **SHAP Karar Mekanizması Grafiği:** Kapanma riskini belirleyen en kritik 6 faktörün etki skorları



---

## 📁 Proje Klasör Yapısı

```text
yelp-restaurant-churn-segmentation/
├── notebooks/
│   ├── 01_eda_and_feature_engineering.ipynb   # BigQuery veri birleştirme ve NLP öznitelik çıkarımı
│   ├── 02_kmeans_restaurant_segmentation.ipynb # 6 kümeli segmentasyon ve profil analizi
│   └── 03_lightgbm_churn_prediction_shap.ipynb # Model eğitimi, hiperparametre ve SHAP analizi
├── sql/
│   ├── create_features_table.sql              # BigQuery özellik mühendisliği sorguları
│   └── merge_segments_and_risk.sql            # Segmentasyon ve tahmin tablolarını birleştirme
├── assets/
│   ├── dashboard_page5_churn_early_warning.png
│   └── shap_summary_plot.png
├── requirements.txt
└── README.md

```

---

## 🚀 Kurulum ve Çalıştırma

1. Depoyu klonlayın:
```bash
git clone [https://github.com/kullanici-adiniz/yelp-restaurant-churn-segmentation.git](https://github.com/kullanici-adiniz/yelp-restaurant-churn-segmentation.git)
cd yelp-restaurant-churn-segmentation

```


2. Gerekli Python kütüphanelerini yükleyin:
```bash
pip install -r requirements.txt

```


3. Google Cloud / BigQuery kimlik doğrulamanızı yapılandırarak `notebooks/` klasöründeki analiz adımlarını sırasıyla çalıştırın.

---

## 👤 Geliştirici

**Hasan Aydos**

*Computer Engineer | Data Scientist & AI Developer*

[LinkedIn](https://linkedin.com) • [GitHub](https://github.com)

```

---

### GitHub'a Yüklemeden Önce Küçük Bir Kontrol Listesi
* **`assets/` Klasörü:** Looker Studio'daki 5. sayfanın son halinin ekran görüntüsünü alıp **`assets/dashboard_page5_churn_early_warning.png`** adıyla repo içine yüklersen `README.md` açıldığında görsel doğrudan ekranda görünür.
* **`requirements.txt`:** Repoya `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `xgboost`, `shap`, `google-cloud-bigquery`, `matplotlib`, `seaborn` satırlarını içeren kısa bir `requirements.txt` dosyası eklemeyi unutma.

```
