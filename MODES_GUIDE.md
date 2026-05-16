# 三模式預測系統 — 使用指南

## 概述

系統支援三種預測模式，滿足不同使用場景：

| 模式 | 適用場景 | 模型來源 | Cutoff 方式 |
| ---- | -------- | -------- | ----------- |
| 模式一 🎯 | 快速測試、已知截斷點 | 五個內建模型同時跑 | 手動指定 |
| 模式二 ⭐ | 自動找最優截斷點 | 單一內建模型 | 4-Fold CV 搜尋 |
| 模式三 🚀 | 自訂演算法 | 使用者上傳 .py | 手動或 CV 搜尋 |

---

## 模式一：手動截斷（Mode 1: Manual Cutoff）

**使用步驟**：

1. 側邊欄選擇 **"Mode 1: Manual Cutoff"**
2. 輸入股票代碼（台股加 `.TW`，如 `2330.TW`；美股如 `AAPL`）
3. 可選：點擊 **"Run Analysis"** 查看 ACF/PACF/FFT 統計特性
4. 可選：調整 **"Frequency Cutoff"** 後點擊 **"Run Fourier Transform"** 預覽降噪效果
5. 設定 **Forecast Days** 和 **Frequency Cutoff**
6. 點擊 **"Run Prediction"**

**輸出**：

- 價格與 log return 的預測對比圖（五模型同時顯示）
- 逐日數據表：實際值 vs 各模型預測值
- 模型評估指標（MAE、RMSE、MAPE、R²、方向準確率）

---

## 模式二：自動搜尋最優截斷（Mode 2: Auto Search Cutoff）⭐

**工作原理**：

使用 **4-Fold 擴張視窗時序 CV** 對網格 `[0.05, 0.10, ..., 0.50]`（共 10 個值）進行搜尋。
每個 (cutoff, fold) 組合計算兩種 MSE：

- **Denoised MSE**：預測值 vs 去噪 log return（繪圖用）
- **Original MSE**：預測值 vs 原始 log return（⚠️ 選擇最優 cutoff 的依據）

選 Original MSE 最小的 cutoff 作為最優頻率，避免過度擬合去噪信號。

**Fold 分割方式**：

```text
原始資料：[g1 | g2 | g3 | g4 | g5]  （各佔 20%）

Fold 1: 訓練 [g1],      測試 [g2]   （FFT 在 [g1+g2] 整段）
Fold 2: 訓練 [g1~g2],   測試 [g3]   （FFT 在 [g1~g3] 整段）
Fold 3: 訓練 [g1~g3],   測試 [g4]   （FFT 在 [g1~g4] 整段）
Fold 4: 訓練 [g1~g4],   測試 [g5]   （FFT 在全部資料）
```

每個 fold 只做一次 FFT，切換 cutoff 時只重複 O(N) 的遮罩運算，速度較快。

**使用步驟**：

1. 側邊欄選擇 **"Mode 2: Auto Search Cutoff"**
2. 輸入股票代碼
3. 選擇要使用的**模型**（ARIMA / XGBoost / LSTM / Seq2Seq / Attention）
4. 設定 **Forecast Days**
5. 點擊 **"Search Optimal Cutoff"**（耐心等待 2~5 分鐘）

**輸出**：

- 搜尋結果圖：藍色 = Denoised MSE，紅色 = Original MSE，星號 = 最優點
- 最優截斷頻率值
- 以最優頻率做出的完整滾動回測預測圖與數據表

---

## 模式三：自訂模型（Mode 3: Custom Model）🚀

**使用步驟**：

1. 側邊欄選擇 **"Mode 3: Custom Model"**
2. 依照下方規格撰寫 Python 檔
3. 上傳 .py 檔（側邊欄 File Uploader）
4. 設定 **Forecast Days**
5. 選擇操作：
   - **Search Optimal Cutoff**：自動 CV 搜尋最優頻率（同模式二，使用自訂模型）
   - **Run with Manual Cutoff**：直接以指定 cutoff 預測

可使用專案根目錄的 `example_custom_model.py`（Ridge AR(5)）測試上傳。

---

## 自訂模型規格

### 基本要求

上傳的 .py 檔需包含**一個**繼承 `BaseStockPredictionModel` 的類別，
並實作 `fit()` 與 `predict()` 兩個方法。

```python
from app.custom_model import BaseStockPredictionModel
import numpy as np

class MyModel(BaseStockPredictionModel):
    def __init__(self):
        super().__init__("my_model_name")  # 填入模型名稱

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MyModel":
        """
        X : shape (n_samples, 5)  — 5-lag 去噪 log return 特徵
        y : shape (n_samples,)    — 下一步去噪 log return（目標）
        必須回傳 self
        """
        ...
        return self

    def predict(self, X_last: np.ndarray, steps: int) -> np.ndarray:
        """
        X_last : shape (5,)    — 最後 5 個去噪值
        steps  : int           — 預測步數
        必須回傳 shape (steps,) 的 np.ndarray
        """
        ...
        return np.array(predictions)
```

### 規格彙整

| 項目 | 規格 |
| ---- | ---- |
| 繼承 | `BaseStockPredictionModel`（從 `app.custom_model` 匯入） |
| `__init__` | 呼叫 `super().__init__("名稱")` |
| `fit(X, y)` | X shape `(n, 5)`；y shape `(n,)`；回傳 `self` |
| `predict(X_last, steps)` | X_last shape `(5,)`；回傳 shape `(steps,)` 的 ndarray |
| 輸入數值意義 | 傅立葉去噪後的 log return（非原始價格） |
| 外部套件 | 可使用 requirements.txt 內已安裝的套件 |
| 多個類別 | 系統取第一個找到的 `BaseStockPredictionModel` 子類別 |

### 範例：Ridge AR(5)

```python
from app.custom_model import BaseStockPredictionModel
import numpy as np

class RidgeARModel(BaseStockPredictionModel):
    def __init__(self, alpha: float = 1e-3):
        super().__init__("ridge_ar5")
        self.alpha = alpha
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float).flatten()
        X_b = np.hstack([np.ones((len(X), 1)), X])
        A = X_b.T @ X_b + self.alpha * np.eye(X_b.shape[1])
        theta = np.linalg.solve(A, X_b.T @ y)
        self.intercept_ = float(theta[0])
        self.coef_ = theta[1:]
        return self

    def predict(self, X_last, steps):
        window = np.array(X_last, dtype=float).flatten()[-5:]
        preds = []
        for _ in range(steps):
            pred = float(np.dot(window, self.coef_) + self.intercept_)
            preds.append(pred)
            window = np.append(window[1:], pred)
        return np.array(preds)
```

---

## 雙 MSE 機制說明

```text
MSE_denoised = mean((r̃_t - ŷ_t)²)
  → 去噪 log return vs 預測值
  → 反映模型在「清潔信號」上的擬合程度（繪圖用）

MSE_original = mean((r_t - ŷ_t)²)   ← 選 cutoff 的依據
  → 原始 log return vs 預測值
  → 反映模型在真實資料上的表現
```

使用 Original MSE 選擇 cutoff 的原因：避免選出只對去噪信號好、
對真實報酬率卻差的截斷頻率。

---

## 常見問題

**Q：搜尋需要多久？**

A：取決於資料量、硬體與選擇的模型。ARIMA / XGBoost 約 2~3 分鐘，
LSTM / Seq2Seq / Attention 因需訓練神經網路，約 5~10 分鐘。

**Q：為什麼搜尋曲線呈 U 形？**

A：低 cutoff → 預測值近零 → 原始 MSE 高；高 cutoff → 輸入含大量雜訊 → 預測不穩；
中間存在甜蜜點，使 Original MSE 最小，即最優 cutoff。

**Q：cutoff 搜尋範圍能調整嗎？**

A：可以。呼叫 `search_optimal_cutoff()` 時傳入 `cutoff_values` 參數，
或在前端程式碼中修改 API 請求的參數。

**Q：自訂模型能使用 GPU 嗎？**

A：可以，只要伺服器環境有 GPU 且套件支援。Docker 部署時需額外設定 CUDA 映像。

**Q：自訂模型上傳後報錯「No BaseStockPredictionModel subclass found」？**

A：確認以下幾點：

1. 檔案中只能有**一個**繼承 `BaseStockPredictionModel` 的類別
2. 確認 import 路徑：`from app.custom_model import BaseStockPredictionModel`
3. 類別的 `__init__` 必須呼叫 `super().__init__("模型名稱")`
4. 可使用根目錄的 `example_custom_model.py` 作為上傳測試

**Q：自訂模型的 `predict()` 回傳什麼格式？**

A：必須回傳 `np.ndarray`，shape 為 `(steps,)`（1D 陣列）。
內部逐步預測時，每一步的輸出會被自動拼接到下一步的輸入視窗中（滾動預測）。

---

## 本地冒煙測試

```bash
python test_system.py
```

測試涵蓋 8 個項目，可在不啟動 API 伺服器的情況下驗證核心邏輯：

| 測試 | 說明 |
| ---- | ---- |
| Test 1 | 所有模組匯入 |
| Test 1b | `start_date` 參數存在且預設值正確 |
| Test 2 | 五個內建模型訓練 + 預測 |
| Test 3 | `plot_cutoff_search_results` 輸出 base64 |
| Test 4 | 10 個 API 路由 + 端點簽名驗證 |
| Test 5 | `BaseStockPredictionModel` 子類別介面 |
| Test 6 | `search_optimal_cutoff` 參數簽名 |
| Test 7 | `_apply_cutoff` / `_make_xy` / `_batch_predict` / `_train_model` |
| Test 8 | `custom_model_class` 支援 + `_batch_predict_custom` |
