# Stock Prediction Dashboard

以 **FastAPI** 為後端、**Streamlit** 為前端的股票時序分析與預測系統。
支援多種預測模型，所有圖表以 base64 即時回傳，不寫入磁碟，方便部署至雲端平台。

---

## 功能特色

- **股價分析**：價格走勢、ACF/PACF 自相關圖、FFT 頻譜
- **傅立葉降噪**：低通濾波去除 log return 的高頻雜訊
- **多模型預測**：ARIMA、XGBoost、LSTM、Seq2Seq、Attention
- **模型評估**：MAE、RMSE、MAPE、R²、方向準確率

---

## 技術架構

```
fastapi_stock/
├── app/
│   ├── main.py          # FastAPI 路由
│   ├── data.py          # 股價資料下載（yfinance）
│   ├── preprocess.py    # 特徵計算、傅立葉降噪
│   ├── visualize.py     # 圖表生成（回傳 base64）
│   └── models/
│       ├── arima.py
│       ├── xgboost.py
│       ├── lstm.py
│       ├── seq2seq.py
│       └── attention.py
├── fronted/
│   └── app.py           # Streamlit 前端
└── requirements.txt
```

---

## 安裝

```bash
pip install -r requirements.txt
```

---

## 啟動

**1. 啟動後端 API（開發模式）**

```bash
uvicorn app.main:app --reload
```

後端預設運行於 `http://127.0.0.1:8000`

**2. 啟動前端 Dashboard**

```bash
streamlit run fronted/app.py
```

前端預設開啟於 `http://localhost:8501`

---

## API 端點

### `GET /`
健康檢查。

```bash
curl http://127.0.0.1:8000/
# {"message": "Stock Prediction API"}
```

---

### `GET /analyze/{ticker}`
下載股票資料並回傳價格與 log return 的分析圖（含 ACF、PACF、FFT）。

```bash
curl http://127.0.0.1:8000/analyze/2330.TW
```

回傳：

```json
{
  "price_plot": "<base64 PNG>",
  "log_plot":   "<base64 PNG>"
}
```

---

### `GET /fourier/{ticker}?cutoff=0.3`
對 log return 進行傅立葉低通濾波並回傳降噪結果圖。

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `cutoff` | `0.3` | 保留頻率閾值，越小保留越少高頻（0~0.5） |

```bash
curl "http://127.0.0.1:8000/fourier/AAPL?cutoff=0.2"
```

回傳：

```json
{
  "denoise_plot": "<base64 PNG>"
}
```

---

### `GET /predict/{ticker}?forecast_days=5&cutoff=0.3`
以多個模型預測未來 N 天的 log return 與價格，並回傳圖表與數據表格。

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `forecast_days` | `5` | 預測天數（1~30） |
| `cutoff` | `0.3` | 傅立葉降噪閾值 |

```bash
curl "http://127.0.0.1:8000/predict/2330.TW?forecast_days=5"
```

回傳：

```json
{
  "plot_price":   "<base64 PNG>",
  "plot_log":     "<base64 PNG>",
  "arima_order":  [1, 0, 1],
  "table_price": [
    {
      "date": "2024-12-30",
      "actual_price": 1045.0,
      "arima(1, 0, 1)_price": 1038.2,
      "xgboost_price": 1051.7,
      "lstm_price": 1042.1,
      "seq2seq_price": 1039.8,
      "attention_price": 1044.5
    }
  ],
  "table_log": [ ... ]
}
```

---

## 使用 Dashboard

1. 在側邊欄輸入股票代碼（台股加 `.TW`，如 `2330.TW`；美股直接輸入，如 `AAPL`）
2. 點擊 **Run Analysis** 查看走勢與統計圖
3. 調整 **Frequency Cutoff** 後點擊 **Run Fourier Transform** 查看降噪效果
4. 設定 **Forecast Days** 後點擊 **Run Prediction** 執行多模型預測
5. 預測完成後可在頁面底部查看各模型的評估指標與最佳模型

---

## 部署注意事項

- 圖片以 **base64 字串**回傳，不寫入伺服器磁碟，可直接部署至 Render、Railway、Fly.io 等平台
- 首次預測因需訓練多個深度學習模型，約需 1~3 分鐘（視股票資料量與硬體）
- 建議 Python 版本：**3.10 以上**
