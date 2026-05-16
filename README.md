# Stock Prediction Dashboard

以 **FastAPI** 為後端、**Streamlit** 為前端的股票時序分析與預測系統。
支援多種預測模型，所有圖表以 base64 即時回傳，不寫入磁碟，方便部署至雲端或 Docker 環境。

---

## 功能特色

- **股價分析**：價格走勢、ACF/PACF 自相關圖、FFT 頻譜
- **傅立葉降噪**：低通濾波去除 log return 的高頻雜訊
- **三種預測模式**：
  - 🎯 **模式一**：手動指定頻率截斷點，多模型同時預測
  - ⭐ **模式二**：4-Fold 時序 CV 自動搜尋最優頻率，單模型預測
  - 🚀 **模式三**：上傳自訂模型（.py），支援手動或自動搜尋最優頻率
- **內建預測模型**：ARIMA、XGBoost、LSTM、Seq2Seq、Attention
- **非同步搜尋**：背景執行緒 + 輪詢進度，前端不阻塞

---

## 技術架構

```text
fastapi_stock/
├── app/
│   ├── main.py              # FastAPI 路由（10 個端點）
│   ├── data.py              # 股價資料下載（yfinance）
│   ├── preprocess.py        # 特徵計算、傅立葉降噪
│   ├── visualize.py         # 圖表生成（回傳 base64）
│   ├── search_cutoff.py     # 4-Fold CV + 頻率網格搜尋
│   ├── custom_model.py      # 自訂模型基類（ABC）
│   └── models/
│       ├── arima.py
│       ├── xgboost.py
│       ├── lstm.py
│       ├── seq2seq.py
│       └── attention.py
├── fronted/
│   └── app.py               # Streamlit 前端（三模式 UI）
├── example_custom_model.py  # Mode 3 測試用範例（Ridge AR(5)）
├── test_system.py           # 本地冒煙測試
├── Dockerfile               # 後端映像
├── Dockerfile.frontend      # 前端映像
├── docker-compose.yml
├── requirements.txt
├── README.md
└── MODES_GUIDE.md           # 三模式詳細使用指南
```

---

## 快速啟動

### Docker（推薦）

```bash
docker-compose up --build
```

| 服務           | 網址                          |
| -------------- | ----------------------------- |
| 前端 Dashboard | <http://localhost:8501>       |
| 後端 API       | <http://localhost:8000>       |

### 本地開發

```bash
pip install -r requirements.txt

# Terminal 1 — 後端
uvicorn app.main:app --reload

# Terminal 2 — 前端
streamlit run fronted/app.py
```

---

## API 端點

### `GET /`

健康檢查。

---

### `GET /analyze/{ticker}?start_date=2015-01-01`

價格走勢、ACF/PACF、FFT 頻譜圖。

回傳：`{ "price_plot": "<base64>", "log_plot": "<base64>" }`

---

### `GET /fourier/{ticker}?cutoff=0.3&start_date=2015-01-01`

傅立葉低通濾波，回傳降噪圖。

回傳：`{ "denoise_plot": "<base64>" }`

---

### `GET /predict/{ticker}?forecast_days=5&cutoff=0.3&start_date=2015-01-01`

🎯 **模式一**：五個內建模型同時預測，回傳圖表與逐日數據表。

| 參數            | 預設  | 說明                       |
| --------------- | ----- | -------------------------- |
| `forecast_days` | `5`   | 預測天數                   |
| `cutoff`        | `0.3` | 傅立葉截斷頻率（0 ~ 0.5）  |

回傳：`plot_price`、`plot_log`、`table_price`、`table_log`、`arima_order`

---

### `POST /predict/custom/{ticker}?forecast_days=5&cutoff=0.3&start_date=2015-01-01`

🚀 **模式三（手動）**：上傳自訂模型 .py 檔，以指定 cutoff 預測。

- Body：`multipart/form-data`，欄位 `file` 為 Python 原始碼
- 回傳：`model_name`、`plot_log`、`plot_price`、`table`

---

### `GET /search_optimal_cutoff/{ticker}?model_name=arima&forecast_days=5`

⭐ **模式二（同步）**：執行 4-Fold CV 網格搜尋，直到完成才回傳（阻塞）。

---

### `POST /search/start/{ticker}?model_name=arima&forecast_days=5`

⭐ **模式二（非同步）**：背景執行搜尋，即時回傳 `job_id`。

---

### `POST /search/custom/start/{ticker}?forecast_days=5`

🚀 **模式三（非同步搜尋）**：上傳自訂模型 + 背景執行 CV 搜尋。

- Body：`multipart/form-data`，欄位 `file`

---

### `GET /search/status/{job_id}`

查詢搜尋進度：`{ "status": "running"|"done"|"error", "current": N, "total": N, "message": "..." }`

---

### `DELETE /search/job/{job_id}`

清除已完成的 job 記錄。

---

## 使用 Dashboard

側邊欄選擇「Prediction Mode」切換三種模式：

### 模式一：手動截斷（Mode 1）

輸入代碼 → Run Analysis → 調 Cutoff → Run Prediction → 查看五模型對比圖表

### 模式二：自動搜尋（Mode 2）⭐

輸入代碼 → 選模型 → Search Optimal Cutoff（等 2~5 分鐘）→ 自動顯示最優頻率與預測結果

### 模式三：自訂模型（Mode 3）🚀

1. 依照介面內的**規格說明**撰寫 Python 檔（繼承 `BaseStockPredictionModel`）
2. 上傳 .py 檔
3. 點擊 **Search Optimal Cutoff** 或手動設定 Cutoff 後 **Run**

可參考專案根目錄的 `example_custom_model.py`（Ridge AR(5) 範例）。

---

## 詳細使用指南

三模式原理、4-Fold CV 細節、雙 MSE 機制、自訂模型規格說明等，請見：

📚 **[MODES_GUIDE.md](./MODES_GUIDE.md)**

Mode 3 自訂模型測試範例：[example_custom_model.py](./example_custom_model.py)（Ridge AR(5)）

---

## 本地測試

```bash
python test_system.py
```

8 項冒煙測試涵蓋：模組匯入、`start_date` 參數傳遞、模型訓練（5 模型）、視覺化、API 路由驗證、自訂模型介面、批次預測輔助函式、`custom_model_class` 搜尋整合。全部通過後即可放心部署。

---

## 部署注意事項

- 所有圖表以 **base64** 回傳，伺服器不寫入任何檔案
- 自訂模型上傳功能會在伺服器端動態執行 Python 程式碼，**僅建議本地或受信任環境使用**
- 首次預測需訓練多個深度學習模型，約需 1~3 分鐘（ARIMA/XGBoost 較快，Seq2Seq/Attention 較慢）
- 建議 Python 版本：**3.10 – 3.12**（TensorFlow 2.21 需要 3.10+）
