# 三模式预测系统 - 使用指南

## 概述

升级后的系统现在支持三种预测模式，满足不同的使用场景：

---

## 模式一：手动选择频率截断（Mode 1: Manual Cutoff）

**适用场景**：快速测试，或已知合适的频率截断值

**使用步骤**：
1. 在侧边栏选择 **"Mode 1: Manual Cutoff"**
2. 输入股票代码（例如 `2330.TW` 或 `AAPL`）
3. 可选：点击 **"Run Analysis"** 查看价格、log return 的统计特性（ACF、PACF、FFT）
4. 可选：调整 **"Frequency Cutoff"** 滑块，点击 **"Run Fourier Transform"** 查看降噪效果
5. 设置 **"Forecast Days"** 和 **"Frequency Cutoff"**
6. 点击 **"Run Prediction"** 得到多模型预测结果

**输出**：
- 价格和 log return 的预测图表
- 各模型在 test 集上的预测结果表格
- 模型评估指标（MAE、RMSE、MAPE、R²、方向准确率）
- 最佳模型标注

---

## 模式二：自动搜索最优频率截断（Mode 2: Auto Search Cutoff）⭐

**适用场景**：找到最优的频率截断值，提升预测准确度

**工作原理**：
- 使用时间序列 **5-Fold CV** 交叉验证
- 在频率范围 `[0.01, 0.02, ..., 0.50]` 网格搜索（共 50 个值）
- 对每个频率和每个 fold，训练 5 个模型并计算两种 MSE：
  - **Denoised MSE**：降噪 log return 与预测的差异（训练目标）
  - **Original MSE**：原始 log return 与预测的差异（评估指标）⚠️
- 自动找到使 **Original MSE** 最小的最优频率
- 用该频率生成最终预测

**使用步骤**：
1. 在侧边栏选择 **"Mode 2: Auto Search Cutoff"**
2. 输入股票代码
3. 设置 **"Forecast Days"**
4. 点击 **"Search Optimal Cutoff"**（耐心等待 2-5 分钟）

**输出**：
- 搜索结果图表，显示：
  - 蓝色曲线：降噪 MSE 的平均值 + 4 个 fold 曲线（淡蓝）
  - 红色曲线：**原始 MSE 的平均值** + 4 个 fold 曲线（淡红）
  - 黄色星标：最优频率点及其 MSE 值
- 最优频率截断值
- 在该频率下的最终预测结果（格式同模式一）

**关键优势**：
- 自动化搜索，无需手动调试
- 基于 **原始信号** 评估（而非降噪信号），避免过度拟合
- 5-Fold CV 确保评估的稳健性

---

## 模式三：自定义模型（Mode 3: Custom Model）🚀

**适用场景**：使用自己开发的预测模型

**当前状态**：
- ✅ 模型接口已定义
- ✅ 文档已准备
- ⏳ 前端文件上传功能进行中

**如何定义自定义模型**：

创建一个 Python 文件（例如 `my_model.py`），继承 `BaseStockPredictionModel`：

```python
from app.custom_model import BaseStockPredictionModel
import numpy as np

class MyCustomModel(BaseStockPredictionModel):
    def __init__(self):
        super().__init__("my_model")
        self.coefficients = None
    
    def fit(self, X, y):
        """
        训练你的模型。
        X: 特征矩阵，shape (n_samples, n_features) 或 (n_samples, lag)
        y: 目标（log return），shape (n_samples,)
        """
        y = np.array(y).flatten()
        # 你的训练逻辑
        self.coefficients = np.linalg.lstsq(X, y, rcond=None)[0]
        return self
    
    def predict(self, X_last, steps):
        """
        进行多步预测。
        X_last: 最后一个特征窗口，shape (lag_size,)
        steps: 预测步数
        返回: 预测的 log return，shape (steps,)
        """
        predictions = []
        current = np.array(X_last).flatten()
        for _ in range(steps):
            next_pred = np.dot(current[-5:], self.coefficients[:5])
            predictions.append(next_pred)
            current = np.append(current[1:], next_pred)
        return np.array(predictions)
```

**使用**（待实现）：
1. 在侧边栏选择 **"Mode 3: Custom Model"**
2. 上传你的模型文件（包含上面的类定义）
3. 设置 **"Forecast Days"**
4. 点击 **"Search with Custom Model"**
5. 系统会在模式二的搜索中使用你的模型，找到最优频率

---

## 5-Fold 时间序列 CV 的细节

为确保时间序列的因果性（不使用未来数据），fold 分割方式如下：

```
原始数据：[g1 | g2 | g3 | g4 | g5]  （各占 20%）

Fold 1: 训练 [g1],      测试 [g2]   （傅立叶在 [g1, g2] 上进行）
Fold 2: 训练 [g1, g2],  测试 [g3]   （傅立叶在 [g1, g2, g3] 上进行）
Fold 3: 训练 [g1..g3],  测试 [g4]   （傅立叶在 [g1..g4] 上进行）
Fold 4: 训练 [g1..g4],  测试 [g5]   （傅立叶在全部数据上进行）
```

这样做的好处：
- 傅立叶变换在更完整的上下文中获得频率特性
- 严格保证时间序列的因果性（无未来数据泄露）

---

## 技术细节

### MSE 双计算方式

在模式二中，每个 fold 计算两种 MSE：

```
MSE_denoised = mean((r_t^{(f)} - ŷ_t)²)
  → 用降噪后的 log return 与预测的差异
  → 反映模型在"清洁信号"上的拟合程度

MSE_original = mean((r_t - ŷ_t)²)  ⚠️ 关键指标
  → 用原始 log return 与预测的差异
  → 反映模型在**真实数据**上的表现
  → 用于选择最优频率
```

选择基于 `MSE_original` 是因为：
- 避免模型过度适应"清洁"的降噪信号
- 确保在真实嘈杂数据上的实际性能
- 找到最优的降噪与预测准确度的平衡

### 集成预测

搜索过程中，对 5 个模型的预测进行**平均**：
```
ensemble_pred = mean([ARIMA, XGBoost, LSTM, Seq2Seq, Attention])
```

这样做的优点：
- 减少单个模型的极端预测
- 客观评估该频率下的整体性能

---

## 示例用法

### 快速上手

```bash
# 启动系统
docker-compose up --build

# 打开浏览器访问前端
http://localhost:8501
```

### API 直接调用

**模式一：手动预测**
```bash
curl "http://127.0.0.1:8000/predict/2330.TW?forecast_days=5&cutoff=0.3"
```

**模式二：自动搜索**
```bash
curl "http://127.0.0.1:8000/search_optimal_cutoff/2330.TW?forecast_days=5"
```

---

## 常见问题

**Q: 模式二需要多长时间？**
A: 取决于股票数据量和硬件。通常 2-5 分钟。

**Q: 为什么要用两种 MSE？**
A: 训练用降噪 MSE 可以减少噪声干扰，但评估用原始 MSE 确保模型在真实数据上有效。

**Q: 模式三什么时候发布？**
A: 前端文件上传功能进行中，预计近期完成。

**Q: 能否改变频率搜索范围？**
A: 可以。修改 `app/search_cutoff.py` 的 `cutoff_values` 参数即可。

---

## 文件结构

```
fastapi_stock/
├── app/
│   ├── search_cutoff.py      ⭐ 新建：5-Fold CV + grid search
│   ├── custom_model.py       ⭐ 新建：模型接口定义
│   ├── visualize.py          ✏️  修改：添加多曲线绘图
│   └── main.py               ✏️  修改：添加新 endpoint
├── fronted/
│   └── app.py                ✏️  修改：添加三模式 UI
└── ...
```

---

祝你使用愉快！如有问题，欢迎反馈 🚀
