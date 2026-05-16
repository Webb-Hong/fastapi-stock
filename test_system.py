"""
Local smoke tests for the three-mode prediction system.
Verifies imports, model training, visualization, API routes, custom-model API,
and Mode-2 single-model search signature.
"""
import warnings
warnings.filterwarnings('ignore')
import sys

print("=" * 80)
print("Local smoke tests: three-mode prediction system")
print("=" * 80)

# ----------------------------------------------------------------------------
# Test 1: imports
# ----------------------------------------------------------------------------
print("\n[Test 1] Module imports...")
try:
    from app.search_cutoff import search_optimal_cutoff
    from app.models.arima import train_arima, predict_arima
    from app.models.xgboost import train_xgb, predict_xgb
    from app.models.lstm import train_lstm, predict_lstm
    from app.models.seq2seq import train_seq2seq, predict_seq2seq
    from app.models.attention import train_attention, predict_attention
    from app.visualize import plot_cutoff_search_results
    from app.custom_model import BaseStockPredictionModel
    print("OK: all modules imported")
except Exception as e:
    print(f"FAIL: import error: {e}")
    sys.exit(1)

# ----------------------------------------------------------------------------
# Test 1b: start_date parameter propagation
# ----------------------------------------------------------------------------
print("\n[Test 1b] start_date parameter in function signatures...")
try:
    import inspect
    from app.data import get_stock_data
    from app.preprocess import compute_features
    from app.search_cutoff import search_optimal_cutoff

    assert 'start_date' in inspect.signature(get_stock_data).parameters, \
        "get_stock_data missing start_date"
    assert 'start_date' in inspect.signature(compute_features).parameters, \
        "compute_features missing start_date"
    assert 'start_date' in inspect.signature(search_optimal_cutoff).parameters, \
        "search_optimal_cutoff missing start_date"

    # Verify defaults are "2015-01-01"
    assert inspect.signature(get_stock_data).parameters['start_date'].default == "2015-01-01"
    assert inspect.signature(compute_features).parameters['start_date'].default == "2015-01-01"
    assert inspect.signature(search_optimal_cutoff).parameters['start_date'].default == "2015-01-01"

    print("OK: start_date present with correct default in all three functions")
except Exception as e:
    print(f"FAIL: start_date signature check: {e}")
    sys.exit(1)

# ----------------------------------------------------------------------------
# Test 2: model training
# ----------------------------------------------------------------------------
print("\n[Test 2] Model training on synthetic data...")
import numpy as np
np.random.seed(42)
dummy_series = np.sin(np.linspace(0, 4 * np.pi, 120)) * 0.02 + np.random.randn(120) * 0.01

test_results = {}
try:
    print("    ARIMA...", end=" ")
    model_arima = train_arima(dummy_series[:100])
    preds_arima, order = predict_arima(model_arima, 5)
    print(f"OK ({len(preds_arima)} preds, order={order})")
    test_results['arima'] = True

    print("    XGBoost...", end=" ")
    model_xgb = train_xgb(dummy_series[:100], lag=5)
    preds_xgb = predict_xgb(model_xgb, dummy_series[95:100], 5)
    print(f"OK ({len(preds_xgb)} preds)")
    test_results['xgboost'] = True

    print("    LSTM...", end=" ")
    model_lstm = train_lstm(dummy_series[:100], lag=5)
    preds_lstm = predict_lstm(model_lstm, dummy_series[95:100], 5)
    print(f"OK ({len(preds_lstm)} preds)")
    test_results['lstm'] = True

    print("    Seq2Seq...", end=" ")
    model_seq2seq = train_seq2seq(dummy_series[:100], lag=5, steps=5)
    preds_seq2seq = predict_seq2seq(model_seq2seq, dummy_series[95:100], steps=5)
    print(f"OK ({len(preds_seq2seq)} preds)")
    test_results['seq2seq'] = True

    print("    Attention...", end=" ")
    model_attention = train_attention(dummy_series[:100], lag=5)
    preds_attention = predict_attention(model_attention, dummy_series[95:100], 5)
    print(f"OK ({len(preds_attention)} preds)")
    test_results['attention'] = True
except Exception as e:
    print(f"\nFAIL: model training: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ----------------------------------------------------------------------------
# Test 3: visualization
# ----------------------------------------------------------------------------
print("\n[Test 3] Visualization...")
try:
    cutoff_values = [0.1, 0.2, 0.3, 0.4, 0.5]
    denoised_errors_avg = [0.50, 0.48, 0.46, 0.47, 0.48]
    denoised_errors_folds = [[0.52, 0.49, 0.45, 0.48]] * 5
    original_mse_avg = [0.60, 0.55, 0.52, 0.51, 0.52]
    original_mse_folds = [[0.62, 0.58, 0.51, 0.54]] * 5

    plot_b64 = plot_cutoff_search_results(
        cutoff_values, denoised_errors_avg, denoised_errors_folds,
        original_mse_avg, original_mse_folds, 0.2, "TEST", show_folds=False
    )

    if plot_b64 and len(plot_b64) > 100:
        print(f"OK: plot generated (base64 length={len(plot_b64)})")
    else:
        print("FAIL: plot generation")
        sys.exit(1)
except Exception as e:
    print(f"FAIL: visualization: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ----------------------------------------------------------------------------
# Test 4: API routes
# ----------------------------------------------------------------------------
print("\n[Test 4] API routes...")
try:
    from app.main import app
    routes = [route.path for route in app.routes]
    required = [
        "/",
        "/analyze/{ticker}",
        "/fourier/{ticker}",
        "/predict/{ticker}",
        "/predict/custom/{ticker}",
        "/search_optimal_cutoff/{ticker}",
        "/search/start/{ticker}",
        "/search/status/{job_id}",
        "/search/job/{job_id}",
        "/search/custom/start/{ticker}",
    ]
    for r in required:
        if r in routes:
            print(f"  OK  {r}")
        else:
            print(f"  MISSING  {r}")
            sys.exit(1)

    # Verify start_date query param present in endpoint signatures
    import inspect
    from app.main import (
        analyze_stock, fourier_transform, predict_stock,
        search_optimal_cutoff_endpoint, search_start,
    )
    for fn in (analyze_stock, fourier_transform, predict_stock,
               search_optimal_cutoff_endpoint, search_start):
        sig = inspect.signature(fn)
        assert 'start_date' in sig.parameters, f"{fn.__name__} missing start_date"
        assert sig.parameters['start_date'].default == "2015-01-01", \
            f"{fn.__name__} start_date default wrong"
        print(f"  OK  {fn.__name__} has start_date param")
except Exception as e:
    print(f"FAIL: API check: {e}")
    sys.exit(1)

# ----------------------------------------------------------------------------
# Test 5: custom model interface
# ----------------------------------------------------------------------------
print("\n[Test 5] Custom model interface...")
try:
    class SimpleTestModel(BaseStockPredictionModel):
        def __init__(self):
            super().__init__("test_model")

        def fit(self, X, y):
            self.mean = np.mean(y)
            return self

        def predict(self, X_last, steps):
            return np.full(steps, self.mean)

    test_model = SimpleTestModel()
    test_model.fit(np.random.randn(50, 5), np.random.randn(50))
    preds = test_model.predict(np.random.randn(5), 5)

    if len(preds) == 5:
        print("OK: custom model interface")
    else:
        print("FAIL: custom model prediction")
        sys.exit(1)
except Exception as e:
    print(f"FAIL: custom model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ----------------------------------------------------------------------------
# Test 6: Mode 2 search signature
# ----------------------------------------------------------------------------
print("\n[Test 6] Mode 2 search signature...")
try:
    import inspect
    sig = inspect.signature(search_optimal_cutoff)
    params = list(sig.parameters.keys())

    required_params = ['ticker', 'forecast_days', 'cutoff_values', 'model_name', 'progress_callback', 'start_date']
    if all(p in params for p in required_params):
        print(f"OK: search supports single-model + progress callback + start_date: {params}")
    else:
        print(f"WARN: search params: {params}")
except Exception as e:
    print(f"FAIL: Mode 2 test: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ----------------------------------------------------------------------------
# Test 7: batch prediction helpers (_apply_cutoff, _make_xy, _batch_predict, _train_model)
# ----------------------------------------------------------------------------
print("\n[Test 7] Batch prediction helpers (_apply_cutoff, _make_xy, _batch_predict, _train_model)...")
try:
    from app.search_cutoff import _apply_cutoff, _make_xy, _batch_predict, _train_model, _predict_one_step

    series = dummy_series  # 120-point synthetic series from Test 2
    cutoff = 0.1
    fft_vals = np.fft.fft(series)
    freqs    = np.fft.fftfreq(len(series))
    denoised = _apply_cutoff(fft_vals, freqs, cutoff)
    assert denoised.shape == series.shape, "denoised shape mismatch"
    print(f"  _apply_cutoff OK (shape {denoised.shape})")

    # Verify _make_xy produces correct shapes
    lag = 5
    x, y = _make_xy(denoised[:20], lag)
    assert x.shape == (15, lag), f"_make_xy x shape wrong: {x.shape}"
    assert y.shape == (15,), f"_make_xy y shape wrong: {y.shape}"
    print(f"  _make_xy OK (x={x.shape}, y={y.shape})")

    train = denoised[:100]
    test  = denoised[100:]
    for mname in ["xgboost", "lstm"]:
        model, loss = _train_model(mname, train)
        assert model is not None, f"{mname} model is None"
        assert loss is not None and np.isfinite(loss), f"{mname} loss not finite"

        # Verify batch prediction
        x_test, y_test = _make_xy(test, lag)
        preds = _batch_predict(mname, model, x_test, lag)
        assert preds.shape == y_test.shape, f"{mname} batch pred shape mismatch"
        assert all(np.isfinite(p) for p in preds), f"{mname} non-finite batch pred"
        print(f"  {mname.upper()} OK  training_loss={loss:.6f}  batch_preds={len(preds)} steps, all finite")

        # _predict_one_step still works
        pred = _predict_one_step(mname, model, train[-lag:])
        assert np.isfinite(pred), f"{mname} one-step pred not finite"
        print(f"  {mname.upper()} _predict_one_step OK  pred={pred:.6f}")

except Exception as e:
    print(f"FAIL: batch helpers: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ----------------------------------------------------------------------------
# Test 8: custom_model_class support in search_optimal_cutoff
# ----------------------------------------------------------------------------
print("\n[Test 8] custom_model_class support in search_optimal_cutoff + _batch_predict_custom...")
try:
    import inspect
    from app.search_cutoff import search_optimal_cutoff, _batch_predict_custom
    from app.custom_model import BaseStockPredictionModel

    # Verify custom_model_class param exists
    sig = inspect.signature(search_optimal_cutoff)
    assert 'custom_model_class' in sig.parameters, "search_optimal_cutoff missing custom_model_class param"
    print("  OK: search_optimal_cutoff has custom_model_class param")

    # Verify _batch_predict_custom with a simple model
    class _DummyCustomModel(BaseStockPredictionModel):
        def __init__(self):
            super().__init__("dummy")
            self.mean_ = 0.0
        def fit(self, X, y):
            self.mean_ = float(np.mean(y))
            return self
        def predict(self, X_last, steps):
            return np.full(steps, self.mean_)

    dummy = _DummyCustomModel()
    dummy.fit(np.random.randn(50, 5), np.random.randn(50) * 0.01)

    x_test = np.random.randn(10, 5)
    preds_batch = _batch_predict_custom(dummy, x_test)
    assert preds_batch.shape == (10,), f"_batch_predict_custom shape wrong: {preds_batch.shape}"
    assert all(np.isfinite(preds_batch)), "_batch_predict_custom non-finite values"
    print(f"  OK: _batch_predict_custom shape={preds_batch.shape}, all finite")

except Exception as e:
    print(f"FAIL: custom_model_class test: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------
print("\n" + "=" * 80)
print("All local tests passed.")
print("=" * 80)

print("\nModels:")
for model_name, passed in test_results.items():
    status = "OK" if passed else "FAIL"
    print(f"  [{status}] {model_name.upper()}")

print("\nStart the stack with:")
print("  Terminal 1 (backend):  uvicorn app.main:app --reload")
print("  Terminal 2 (frontend): streamlit run fronted/app.py")
print("  Browser:               http://localhost:8501")
print("=" * 80)
