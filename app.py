import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.stats import norm, boxcox_normmax
from scipy.interpolate import PchipInterpolator 
from scipy.ndimage import gaussian_filter1d
from matplotlib.ticker import MultipleLocator, AutoMinorLocator

# --- SAYFA AYARLARI ---
st.set_page_config(page_title="LMS Pro: Medikal Analiz", layout="wide")

# --- 1. GİRİŞ VE BİLGİLENDİRME EKRANI ---
st.title("🏥 LMS Pro: Medikal Büyüme Analizi Platformu")

with st.expander("ℹ️ Program Hakkında ve Kullanım Kılavuzu (Okumak için Tıklayın)", expanded=True):
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("### 🛠️ Ne İşe Yarar?")
        st.write("""
        Bu yazılım, çocuk sağlığı izleminde kullanılan büyüme eğrilerini (Persentil) 
        kendi verilerinizle oluşturmanızı sağlar.
        
        **Kullanılan Bilimsel Yöntemler:**
        * **LMS Yöntemi (Cole & Green):** Veri dağılımını L (Çarpıklık), M (Ortanca) ve S (Varyasyon) parametreleriyle modeller.
        * **Box-Cox Transformasyonu:** Verinin normalliğe en uygun halini bulur.
        * **Pchip İnterpolasyonu:** Veri boşluklarını dalgalanma olmadan doldurur.
        """)
    with c2:
        st.markdown("### 📂 Dosya Formatı Nasıl Olmalı?")
        st.write("""
        Yükleyeceğiniz CSV dosyasında en az iki sütun olmalıdır:
        1.  **Yaş Sütunu:** (Örn: `Yas`, `Age`, `Ay`) -> Sayısal olmalı.
        2.  **Ölçüm Sütunu:** (Örn: `Boy`, `Kilo`, `BKI`) -> Sayısal olmalı.
        
        *Ondalık ayracı olarak virgül (,) değil nokta (.) kullanınız.*
        """)

# --- 2. VERİ GİRİŞİ ---
with st.sidebar:
    st.header("📂 Veri Yönetimi")
    
    # TOOLTIP EKLENDİ: Dosya yükleme
    uploaded_file = st.file_uploader(
        "Veri Dosyası Yükle (CSV)", 
        type=["csv"],
        help="Sadece .csv uzantılı dosyalar kabul edilir. Excel dosyalarını 'Farklı Kaydet > CSV' diyerek dönüştürebilirsiniz."
    )
    
    if not uploaded_file:
        try:
            data = pd.read_csv('test_cocuk_verisi.csv')
            st.info("⚠️ Demo veri kullanılıyor.")
        except:
            st.warning("Lütfen CSV yükleyin.")
            st.stop()
    else:
        data = pd.read_csv(uploaded_file)

    st.divider()
    st.header("⚙️ Eksen Ayarları")

    # Sütun Algılama
    all_cols = data.columns.tolist()
    age_candidates = [c for c in all_cols if "yas" in c.lower() or "age" in c.lower()]
    def_age = age_candidates[0] if age_candidates else all_cols[0]
    
    # TOOLTIP EKLENDİ: Eksen seçimleri
    age_col = st.selectbox(
        "X Ekseni (Yaş)", 
        all_cols, 
        index=all_cols.index(def_age),
        help="Grafiğin yatay ekseninde yer alacak zaman değişkeni (Genellikle Ay veya Yıl)."
    )
    
    num_cols = data.select_dtypes(include=np.number).columns.tolist()
    if age_col in num_cols: num_cols.remove(age_col)
    
    target_metric = st.selectbox(
        "Y Ekseni (Ölçüm)", 
        num_cols,
        help="Analiz etmek istediğiniz büyüme parametresi (Örn: Ağırlık, Boy, Baş Çevresi)."
    )
    
    st.divider()
    st.header("🧮 Hesaplama Ayarları")
    
    # TOOLTIP EKLENDİ: L Yöntemi Genel Açıklama
    l_method = st.radio(
        "L (Çarpıklık) Yöntemi",
        ("Otomatik (Box-Cox)", "Sabit (L=1)"),
        help="Verinin dağılım şekline göre matematiksel dönüşüm yöntemini belirler."
    )
    
    # --- DİNAMİK TEKNİK AÇIKLAMA (İstediğiniz Özellik) ---
    if l_method == "Sabit (L=1)":
        st.info("""
        💡 **Teknik Bilgi: Normal Dağılım Varsayımı**
        
        **L = 1** demek, verinin sağa veya sola yatık olmadığını, mükemmel bir çan eğrisi (Simetrik) oluşturduğunu varsaymaktır.
        * **Ne Zaman Kullanılır?** Genellikle **Boy Uzunluğu** ve **Baş Çevresi** gibi simetrik dağılan verilerde tercih edilir.
        """)
    else:
        st.info("""
        💡 **Teknik Bilgi: Box-Cox Transformasyonu**
        
        Verinin ne kadar çarpık (Skewed) olduğunu analiz eder ve onu en uygun hale getirecek **L** değerini matematiksel olarak hesaplar.
        * **Ne Zaman Kullanılır?** Genellikle **Vücut Ağırlığı** ve **BKI (BMI)** gibi sağa çarpık (aşırı kilolu bireylerin olduğu) verilerde şarttır.
        """)
    # -----------------------------------------------------
    
    # TOOLTIP EKLENDİ: Sigma
    sigma = st.slider(
        "Eğri Yumuşatma Gücü (Sigma)", 
        1.0, 20.0, 4.0, 0.5,
        help="Grafiğin ne kadar 'kıvrımlı' veya 'düz' olacağını belirler. Düşük değerler veriye daha sadık kalır (zikzaklı olabilir), yüksek değerler daha genel bir trend çizer."
    )
    
    st.divider()
    st.header("📏 Grafik Görünümü")
    
    # TOOLTIP EKLENDİ: Aralıklar
    x_tick_interval = st.number_input(
        "X Ekseni Çizgi Aralığı (Ay)", 
        value=6.0, min_value=1.0, step=1.0,
        help="Grafikteki dikey çizgilerin ne sıklıkla çizileceğini belirler. '1' yaparsanız her ay için bir çizgi olur."
    )
    
    y_tick_interval = st.number_input(
        "Y Ekseni Çizgi Aralığı (Birim)", 
        value=2.0, min_value=0.1, step=0.5,
        help="Grafikteki yatay çizgilerin sıklığı. Kilo için '1' veya '2' idealdir."
    )
    
    resolution = st.select_slider(
        "Tablo Hassasiyeti", 
        options=[0.1, 0.5, 1.0], 
        value=1.0,
        help="İndirilecek Excel/CSV tablosundaki satır aralığı. 0.1 seçerseniz her 0.1 ay için bir satır oluşturulur."
    )

# --- 3. VERİ HAZIRLIĞI ---
df = data.rename(columns={age_col: 'Age', target_metric: 'Metric'})
df = df.sort_values(by='Age')
df = df[df['Metric'] > 0] 

# --- 4. GELİŞMİŞ LMS MOTORU ---

df['Age_Int'] = df['Age'].round().astype(int)

def get_params(group):
    if len(group) < 3: 
        return pd.Series({'mean': np.nan, 'std': np.nan, 'lambda': np.nan})
    
    m = group.median()
    s = group.std() / group.mean()
    
    if l_method == "Sabit (L=1)":
        l = 1.0
    else:
        try:
            l = boxcox_normmax(group, method='mle')
        except:
            l = 1.0
            
    return pd.Series({'mean': m, 'std': s, 'lambda': l})

grouped = df.groupby('Age_Int')['Metric'].apply(get_params).unstack()

# Boşluk Doldurma
full_index = np.arange(df['Age_Int'].min(), df['Age_Int'].max() + 1)
grouped = grouped.reindex(full_index)
grouped = grouped.interpolate(method='linear', limit_direction='both')
grouped = grouped.bfill().ffill()

# Yumuşatma
m_smooth = gaussian_filter1d(grouped['mean'], sigma)
s_smooth = gaussian_filter1d(grouped['std'], sigma)
if l_method == "Sabit (L=1)":
    l_smooth = np.ones_like(m_smooth)
else:
    l_smooth = gaussian_filter1d(grouped['lambda'], sigma * 5)

s_smooth = np.maximum(s_smooth, 0.01) 

# Spline Oluşturma
f_m = PchipInterpolator(grouped.index, m_smooth)
f_s = PchipInterpolator(grouped.index, s_smooth)
f_l = PchipInterpolator(grouped.index, l_smooth)

x_new = np.arange(full_index.min(), full_index.max() + resolution, resolution)

M_final = f_m(x_new)
S_final = np.maximum(f_s(x_new), 0.01)
L_final = f_l(x_new)

# --- 5. SONUÇLAR VE GÖRSELLEŞTİRME ---

result_df = pd.DataFrame({age_col: x_new, 'L': L_final, 'M': M_final, 'S': S_final})

percentiles = {'P3': 0.03, 'P15': 0.15, 'P50': 0.50, 'P85': 0.85, 'P97': 0.97}
colors = {'P3':'#e74c3c', 'P15':'#f39c12', 'P50':'#27ae60', 'P85':'#f39c12', 'P97':'#e74c3c'}

for p_name, p_val in percentiles.items():
    z = norm.ppf(p_val)
    term = np.maximum(1 + result_df['L'] * result_df['S'] * z, 0.0001)
    res_nonzero = result_df['M'] * (term ** (1/result_df['L']))
    res_zero = result_df['M'] * np.exp(result_df['S'] * z)
    result_df[p_name] = np.where(np.abs(result_df['L']) < 0.01, res_zero, res_nonzero)

# Dosya İsmi Oluşturma
clean_x = age_col.replace(" ", "_")
clean_y = target_metric.replace(" ", "_")
file_name_dynamic = f"{clean_x}_gore_{clean_y}_Analiz.csv"

# --- GRAFİK ÇİZİMİ (MEDİKAL STİL) ---
col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("📈 Büyüme Grafiği")
    fig = go.Figure()

    # Veri Noktaları
    fig.add_trace(go.Scatter(
        x=df['Age'], y=df['Metric'], mode='markers', name='Veri',
        marker=dict(color='gray', size=5, opacity=0.4)
    ))

    # Eğriler
    for p_name in ['P3', 'P15', 'P50', 'P85', 'P97']:
        fig.add_trace(go.Scatter(
            x=result_df[age_col], y=result_df[p_name], mode='lines', name=p_name,
            line=dict(color=colors[p_name], width=3 if p_name=='P50' else 2),
            hovertemplate=f"{p_name}: %{{y:.2f}}<extra></extra>"
        ))

    # --- MEDİKAL GRAFİK AYARLARI (Izgara ve Eksenler) ---
    fig.update_layout(
        title=dict(text=f"{target_metric} vs {age_col}", font=dict(size=20)),
        xaxis=dict(
            title=f"<b>{age_col} (Ay)</b>",
            showline=True, linewidth=2, linecolor='black', # Kalın Siyah X Ekseni
            showgrid=True, gridwidth=1, gridcolor='lightgray', # Kareli defter ızgarası
            dtick=x_tick_interval, # Kullanıcının seçtiği sıklıkta çizgi
            mirror=True # Çerçeve içine al
        ),
        yaxis=dict(
            title=f"<b>{target_metric}</b>",
            showline=True, linewidth=2, linecolor='black', # Kalın Siyah Y Ekseni
            showgrid=True, gridwidth=1, gridcolor='lightgray',
            dtick=y_tick_interval, # Kullanıcının seçtiği sıklıkta çizgi
            mirror=True
        ),
        height=750,
        plot_bgcolor='white', # Arka planı bembeyaz yap (Tıbbi kağıt gibi)
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("💾 Veri ve İndirme")
    st.info(f"Oluşturulan Dosya: **{file_name_dynamic}**")
    
    st.write("Tablo Önizleme:")
    st.dataframe(result_df.round(4), height=500)
    
    csv = result_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Tabloyu İndir (CSV)",
        data=csv,
        file_name=file_name_dynamic,
        mime="text/csv",
        use_container_width=True,
        help="Hesaplanan tüm L, M, S ve Persentil değerlerini içeren dosyayı indirir."
    )