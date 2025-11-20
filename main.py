import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 1. VERİ GİRİŞİ
try:
    data = pd.read_csv('cocuk_verisi.csv')
    data = data.sort_values(by='Age')

    # 2. MODELLEME (LMS Parametrelerinin Tahmini)
    # Gerçek LMSchartmaker karmaşık "Spline"lar kullanır.
    # Biz burada mantığı anlamak için "Hareketli Pencere" (Rolling) yöntemiyle tahmin edeceğiz.
    
    window_size = 3 # Komşu verileri kullanarak hesapla
    
    # M (Median): Ortanca değer (Eğilimin kendisi)
    data['M'] = data['Weight'].rolling(window=window_size, center=True).median()
    
    # S (Coefficient of Variation): Değişim katsayısı (Varyasyon / Ortalama)
    # Önce standart sapmayı (std) buluyoruz, sonra ortalamaya bölüyoruz.
    rolling_std = data['Weight'].rolling(window=window_size, center=True).std()
    rolling_mean = data['Weight'].rolling(window=window_size, center=True).mean()
    data['S'] = rolling_std / rolling_mean
    
    # L (Box-Cox Power): Çarpıklık. 
    # Şimdilik kılavuzdaki "Normal Dağılım" varsayımı için L=1 alıyoruz[cite: 2468].
    # İleride bunu değiştirebiliriz.
    data['L'] = 1.0

    # Veri başındaki/sonundaki boşlukları (NaN) dolduralım (basitçe en yakın değerle)
    data = data.bfill().ffill()

    # 3. Z-SKORU HESAPLAMA (Formül İmplementasyonu)
    # Formül: Z = ((Weight / M) ** L - 1) / (L * S)
    # Eğer L=0 ise logaritma kullanılır ama biz L=1 aldık.
    
    def calculate_z_score(row):
        y = row['Weight']
        M = row['M']
        L = row['L']
        S = row['S']
        
        if L != 0:
            z = ((y / M) ** L - 1) / (L * S)
        else:
            z = np.log(y / M) / S
        return z

    data['Z_Score'] = data.apply(calculate_z_score, axis=1)

    # 4. GRAFİKSEL GÖSTERİM (2 Grafik Yan Yana)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
    
    # Grafik 1: Veri ve M Eğrisi (Data Plot)
    ax1.scatter(data['Age'], data['Weight'], color='red', label='Ölçümler', alpha=0.7)
    ax1.plot(data['Age'], data['M'], color='blue', linewidth=2, label='M Eğrisi (Medyan)')
    ax1.set_title("Büyüme Eğrisi (M Curve)")
    ax1.set_xlabel("Yaş")
    ax1.set_ylabel("Kilo")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Grafik 2: Z-Skorları (Z Scores Plot)
    # Kılavuzda bu grafiğin aykırı değerleri (outliers) görmek için kullanıldığı yazar[cite: 483].
    ax2.scatter(data['Age'], data['Z_Score'], color='purple', marker='x')
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=1) # 0 Çizgisi (Tam ortalama)
    ax2.axhline(y=2, color='green', linestyle='--', label='+2 SD')
    ax2.axhline(y=-2, color='green', linestyle='--', label='-2 SD')
    ax2.set_title("Z-Skorları (Normallik Kontrolü)")
    ax2.set_xlabel("Yaş")
    ax2.set_ylabel("Z Skoru")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # Sonuçları terminale de basalım
    print(data[['Age', 'Weight', 'M', 'S', 'Z_Score']].head(10))

except Exception as e:
    print(f"Hata oluştu: {e}")