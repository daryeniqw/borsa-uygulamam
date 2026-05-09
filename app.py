import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import numpy as np
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
import plotly.graph_objects as go

# 1. Sayfa Yapısı
st.set_page_config(page_title="Borsa Analiz Paneli", layout="wide")
st.title("📈 Borsa İstanbul AI Analiz & Tahmin")

# 2. Seçim Paneli
ticker = st.sidebar.text_input("Hisse Kodu (Örn: THYAO.IS)", "THYAO.IS")
gun_sayisi = st.sidebar.slider("Tahmin Edilecek Gün Sayısı", 5, 30, 15)


# 3. Veri Çekme Fonksiyonu
@st.cache_data
def veri_indir(sembol):
    try:
        df = yf.download(sembol, period="1y", interval="1d")
        if df.empty:
            return None

        # Sütun isimlerini düzelt (yfinance MultiIndex hatası için)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df.columns = [str(col).strip() for col in df.columns]
        return df
    except Exception as e:
        return None


data = veri_indir(ticker)

if data is not None and not data.empty:
    data = data.copy()

    if 'Close' in data.columns:
        # Teknik Gösterge
        data['MA20'] = ta.sma(data['Close'], length=20)

        # Veri Temizliği
        data_clean = data.dropna(subset=['Close']).copy()

        # 4. Yapay Zeka Tahmini
        df_tahmin = data_clean.reset_index()
        # Tarih sütunu bazen 'Date' bazen 'index' gelir, onu garantiye alalım
        if 'Date' not in df_tahmin.columns:
            df_tahmin.rename(columns={df_tahmin.columns[0]: 'Date'}, inplace=True)

        df_tahmin['Gun_Indeks'] = np.arange(len(df_tahmin))

        X = df_tahmin[['Gun_Indeks']].values
        y = df_tahmin['Close'].values.reshape(-1, 1)

        model = LinearRegression()
        model.fit(X, y)

        # Gelecek Günler
        son_gun_indeks = df_tahmin['Gun_Indeks'].iloc[-1]
        gelecek_gunler = np.array([son_gun_indeks + i for i in range(1, gun_sayisi + 1)]).reshape(-1, 1)
        tahminler = model.predict(gelecek_gunler)

        son_tarih = df_tahmin['Date'].iloc[-1]
        tahmin_tarihleri = [son_tarih + timedelta(days=i) for i in range(1, gun_sayisi + 1)]

        # 5. Grafik Çizimi
        fig = go.Figure()

        # Mevcut Fiyat (HATA BURADAYDI - Düzeltildi)
        fig.add_trace(go.Scatter(
            x=df_tahmin['Date'],
            y=df_tahmin['Close'].values.reshape(-1),  # .flatten() yerine bu daha güvenli
            name='Güncel Fiyat',
            line=dict(color='#00ff00', width=2)
        ))

        # Ortalama
        fig.add_trace(go.Scatter(
            x=data.index,
            y=data['MA20'].values.reshape(-1),
            name='20 Günlük Ortalama',
            line=dict(color='orange', dash='dot')
        ))

        # Tahmin Çizgisi
        fig.add_trace(go.Scatter(
            x=tahmin_tarihleri,
            y=tahminler.reshape(-1),
            name='AI Gelecek Tahmini',
            line=dict(color='red', width=4, dash='dash')
        ))

        fig.update_layout(
            template="plotly_dark",
            title=f"{ticker} - Analiz ve Tahmin",
            xaxis_title="Tarih",
            yaxis_title="Fiyat"
        )

        st.plotly_chart(fig, use_container_width=True)

        # Metrikler
        c1, c2, c3 = st.columns(3)
        guncel_fiyat = float(df_tahmin['Close'].iloc[-1])
        tahmin_fiyat = float(tahminler[-1])
        degisim = ((tahmin_fiyat - guncel_fiyat) / guncel_fiyat) * 100

        c1.metric("Anlık Fiyat", f"{guncel_fiyat:.2f}")
        c2.metric("Hedef Tahmin", f"{tahmin_fiyat:.2f}")
        c3.metric("Beklenen Fark", f"%{degisim:.2f}", delta=f"{degisim:.2f}%")

    else:
        st.error(f"'Close' sütunu bulunamadı. Mevcut sütunlar: {list(data.columns)}")
else:
    st.error("Veri çekilemedi. Lütfen internetinizi veya hisse kodunu kontrol edin.")