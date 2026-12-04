<div align="center">

# Yelp Restoran Analitiği
### Davranışsal Segmentasyon ve Kapanma Riski Erken Uyarı Sistemi

52.234 restoranın operasyonel verileri, müşteri etkileşim geçmişi ve NLP sinyalleri kullanılarak geliştirilmiş uçtan uca veri ambarı, makine öğrenmesi ve iş zekası (BI) çözümü.

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/BigQuery-Data%20Warehouse-4285F4?style=flat-square&logo=googlebigquery&logoColor=white" alt="Google BigQuery" />
  <img src="https://img.shields.io/badge/LightGBM-ROC--AUC%200.90-2EA44F?style=flat-square" alt="LightGBM" />
  <img src="https://img.shields.io/badge/SHAP-Explainability-6E5494?style=flat-square" alt="SHAP" />
  <img src="https://img.shields.io/badge/Looker%20Studio-BI%20Dashboard-F9AB00?style=flat-square&logo=looker&logoColor=white" alt="Looker Studio" />
</p>

<p>
  <a href="https://lookerstudio.google.com/BURAYA_RAPOR_LINKINI_EKLEYIN"><strong>Canlı Dashboard</strong></a> &nbsp;·&nbsp;
  <a href="#temel-metrikler">Temel Metrikler</a> &nbsp;·&nbsp;
  <a href="#veri-mimarisi">Veri Mimarisi</a> &nbsp;·&nbsp;
  <a href="#analitik-metodoloji">Analitik Metodoloji</a> &nbsp;·&nbsp;
  <a href="#dashboard">Dashboard</a>
</p>

</div>

---

## Genel Bakış

Restoran sektöründe yüksek rekabet ve hızla değişen müşteri alışkanlıkları, kapanma riskinin erken tespit edilmesini kritik hâle getirir. Bu proje; **52.234 Yelp restoranına** ait işletme niteliklerini, check-in ve yorum geçmişini ve kısa müşteri ipucu (`tip`) metinlerini uçtan uca bir analitik mimaride birleştirerek karar vericilere iki temel çıktı sunar:

- **Davranışsal Segmentasyon (K-Means):** Restoranları operasyonel profil, fiyat seviyesi ve dijital etkileşim yoğunluğuna göre **6 stratejik segmente** ayırır.
- **Kapanma Riski Erken Uyarı Sistemi (LightGBM & SHAP):** Kapanmış işletmelerin (`is_open = 0`) geçmiş sinyallerini modelleyerek aktif işletmeler (`is_open = 1`) için %0–%100 aralığında kapanma olasılığı üretir ve **%70 üzeri risk taşıyan 4.128 aktif restoranı** öncelikli izleme listesine alır.

---

## Temel Metrikler

| Gösterge | Değer |
| :--- | :--- |
| Analiz Kapsamı | **52.234** Yelp restoranı |
| Segmentasyon Çıktısı | **6** stratejik restoran segmenti (K-Means) |
| Model Performansı | **0.90 ROC-AUC** (LightGBM) |
| Erken Uyarı Listesi (`Risk > %70`) | **4.128** aktif restoran |
| Raporlama Katmanı | **5 sayfalık** Looker Studio yönetici dashboard'u |

---

## Veri Mimarisi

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

### Teknoloji Yığını

| Katman | Araçlar | Görev |
| :--- | :--- | :--- |
| **Veri Aktarımı (ETL)** | Fivetran | Ham Yelp veri setinin veri ambarına aktarımı |
| **Veri Ambarı & SQL** | Google BigQuery | Özellik mühendisliği ve risk skorlarının saklanması |
| **Makine Öğrenmesi & NLP** | Python 3.10+, Google Colab, K-Means, LightGBM, SHAP | Segmentasyon, kapanma riski modelleme ve açıklanabilirlik |
| **İş Zekası (BI)** | Looker Studio | 5 sayfalık interaktif yönetici raporlaması |

---

## Analitik Metodoloji

### 1. Özellik Mühendisliği (SQL Feature Engineering)
BigQuery üzerinde ham işletme, yorum, check-in ve müşteri ipucu (`tip`) tablolarından aşağıdaki sinyal grupları üretilmiştir:
- **Active Check-in Years:** İşletmenin yıllara yayılan dijital etkileşim sürekliliği ve aktiflik geçmişi.
- **NLP Tip Sentiment Ratios:** Müşteri ipucu metinlerinden çıkarılan duygu oranları.
- **City & Category Competition:** Şehir ve kategori bazlı yerel rekabet yoğunluğu göstergeleri.

### 2. Davranışsal Segmentasyon (Unsupervised Learning)
Operasyonel özellikler, fiyat seviyeleri ve dijital etkileşim yoğunlukları kullanılarak **K-Means** ile **6 stratejik segment** oluşturulmuştur. Bu yapı, farklı olgunluk ve etkileşim düzeyindeki restoranların ayrı ayrı izlenmesini sağlar.

### 3. Kapanma Riski Modelleme ve Açıklanabilirlik (Supervised Learning)
- Kapanmış işletmelerin (`is_open = 0`) kapanma öncesi örüntüleri **LightGBM** ile modellenmiş ve **0.90 ROC-AUC** skoruna ulaşılmıştır.
- **SHAP** analizi ile model tahminlerini yönlendiren temel risk faktörleri şeffaf biçimde ortaya konulmuştur.
- Aktif işletmeler (`is_open = 1`) için hesaplanan olasılık skorları BigQuery'deki `restaurants_predicted_risk` tablosuna yazılmış, **%70 üzeri risk grubundaki 4.128 restoran** erken uyarı listesine alınmıştır.

---

## Dashboard

`restaurants_predicted_risk` tablosuna bağlı **5 sayfalık Looker Studio yönetici dashboard'u**, üst düzey KPI özetinden segment karşılaştırmalarına, SHAP risk sürücülerinden yüksek riskli aktif restoran listesine kadar etkileşimli analiz imkânı sunar.

<!-- Dashboard ekran görüntüsü eklemek için aşağıdaki satırı açıp görsel yolunu güncelleyebilirsiniz:
![Dashboard Önizleme](docs/images/dashboard_preview.png)
-->

---

## Veri Kaynağı

Bu çalışmada [Yelp Open Dataset](https://www.yelp.com/dataset) kullanılmıştır.

---

## İletişim

**Ad Soyad** — *Veri Analisti / Veri Bilimci*

Proje hakkında sorularınız, geri bildirimleriniz veya iş birliği teklifleriniz için aşağıdaki kanallardan ulaşabilirsiniz:

<p>
  <a href="https://WEB_SITENIZ.com" target="_blank">
    <img src="https://img.shields.io/badge/Website-WEB__SITENIZ.com-111827?style=flat-square&logo=googlechrome&logoColor=white" alt="Website" />
  </a>
  <a href="https://www.linkedin.com/in/KULLANICI_ADINIZ" target="_blank">
    <img src="https://img.shields.io/badge/LinkedIn-Profilim-0A66C2?style=flat-square" alt="LinkedIn" />
  </a>
  <a href="https://github.com/KULLANICI_ADINIZ" target="_blank">
    <img src="https://img.shields.io/badge/GitHub-KULLANICI__ADINIZ-181717?style=flat-square&logo=github&logoColor=white" alt="GitHub" />
  </a>
  <a href="https://www.kaggle.com/KULLANICI_ADINIZ" target="_blank">
    <img src="https://img.shields.io/badge/Kaggle-Profilim-20BEFF?style=flat-square&logo=kaggle&logoColor=white" alt="Kaggle" />
  </a>
  <a href="https://medium.com/@KULLANICI_ADINIZ" target="_blank">
    <img src="https://img.shields.io/badge/Medium-Yaz%C4%B1lar%C4%B1m-000000?style=flat-square&logo=medium&logoColor=white" alt="Medium" />
  </a>
  <a href="mailto:EPOSTA_ADRESINIZ@ornek.com">
    <img src="https://img.shields.io/badge/Email-EPOSTA__ADRESINIZ@ornek.com-EA4335?style=flat-square&logo=gmail&logoColor=white" alt="Email" />
  </a>
</p>
