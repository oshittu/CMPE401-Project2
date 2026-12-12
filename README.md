# CMPE 401 — Project 2: Time-Series Modelling Benchmark

## Overview: Classification vs. Forecasting & Model Architectures

* **Time-Series Classification vs. Forecasting**:
  * **Classification** takes an entire sequence and assigns it a single category label (like looking at an engine sensor recording and deciding whether it's normal or faulty).
  * **Forecasting** takes a rolling window of past measurements and predicts actual numerical values in the future (like using the last few days of weather data to predict the temperature 12 hours from now).
* **Transformer vs. LSTM**:
  * **Transformer** processes all time steps in parallel using multi-head self-attention (`O(1)` sequential operations), letting any time step connect directly to any other step without relying on recurrence.
  * **LSTM (Long Short-Term Memory)** works through sequences one step at a time (`h_t` depends on `h_{t-1}`), using gated memory pathways (cell state plus forget, input, and output gates) to keep track of important patterns over time.

---

## Task 1: Baseline Reproduction & Observations

For the baseline runs, I executed both official Keras examples end-to-end in Google Colab using an NVIDIA T4 GPU (`Runtime -> Run all`) so everything would train quickly.

### Baseline A — Time-Series Classification with Transformer (`FordA`)

* **Dataset & Preprocessing**: Univariate automotive engine sensor dataset (`FordA`) with **3,601 training sequences** and **1,320 test sequences**. Each sequence is **500 time steps** long (`shape: (3601, 500, 1)`) and maps to **2 classes** (`0` or `1`).
* **Model Architecture**: 4 stacked Transformer encoder blocks (`head_size=256`, `num_heads=4`, `ff_dim=4`, `dropout=0.25`) followed by `GlobalAveragePooling1D` and an MLP classification head (`mlp_units=[128]`, `mlp_dropout=0.4`), coming out to **29,258 trainable parameters**.
* **Training Setup**: Adam optimizer (`lr=1e-4`), `sparse_categorical_crossentropy` loss, `batch_size=64`, `validation_split=0.2`, and up to `150` epochs with `EarlyStopping(patience=10, restore_best_weights=True)`.

**Results & Takeaways:**
* **Epochs Completed**: Stopped early at **Epoch 11 / 150**
* **Test Loss**: `0.6931`
* **Test Accuracy**: `0.5159` (**51.59%**)
* **Observation**: Because the learning rate was fixed at a low `1e-4` without a warmup schedule, the validation loss immediately stalled around `~0.6932` (`ln(2)`, which is basically random guessing for a binary task). After 10 epochs with no real progress, `EarlyStopping` kicked in and ended the run.

---

### Baseline B — Time-Series Forecasting with LSTM (`Jena Climate`)

* **Dataset & Preprocessing**: Max Planck Institute Jena Climate dataset sampled once per hour (`step=6` from the raw 10-minute recordings), standardized using the training-set mean and standard deviation across **7 weather features** (pressure, temperature, saturation vapor pressure, vapor pressure deficit, specific humidity, airtightness, and wind speed).
* **Input / Output Structure**:
  * **Input (`past = 720` raw steps $\rightarrow$ `120` hourly steps)**: A rolling window covering 5 days of weather history (`shape: (batch_size, 120, 7)`).
  * **Output (`future = 72` raw steps $\rightarrow$ `+12` hours)**: A single future temperature value 12 hours ahead (`shape: (batch_size, 1)`).
* **Model Architecture**: A single recurrent `LSTM(32)` layer connected to a `Dense(1)` output layer.
* **Training Setup**: Adam optimizer (`learning_rate=0.001`), Mean Squared Error (`mse`) loss, `batch_size=256`, trained for **10 epochs** (`50` steps per epoch) with `EarlyStopping` and `ModelCheckpoint`.

**Results & Takeaways:**
* **Final Training Loss (MSE, Epoch 10)**: `[INSERT loss]`
* **Final Validation Loss (MSE, Epoch 10)**: `[INSERT val_loss]`
* **Observation**: Both training and validation MSE dropped smoothly across all 10 epochs without diverging, showing no signs of overfitting. Looking at the sample validation plots, the LSTM tracks multi-hour temperature trends pretty well overall, though it slightly lags behind on sharp temperature peaks.

<img src="loss.png" alt="LSTM Baseline Loss Curve" width="400">
<img src="prediction1.png" alt="LSTM Baseline Sample Prediction 1" width="200">
<img src="prediction2.png" alt="LSTM Baseline Sample Prediction 2" width="200">
<img src="prediction3.png" alt="LSTM Baseline Sample Prediction 3" width="200">
<img src="prediction4.png" alt="LSTM Baseline Sample Prediction 4" width="200">
<img src="prediction5.png" alt="LSTM Baseline Sample Prediction 5" width="200">
