# CMPE 401 — Project 2: Time-Series Modelling Benchmark
Through this project I aim to understand and organize time series modelling benchmarks for classification and forecasting, by exploring two Keras (Keras is a Python library for deep learning applications) time-series: 
1. Transformer Classification
2. LSTM Forecasting

The goal of this project isn't to develop a new dataset nor model, but rather to understand the two given ones by completing these objectives: 
* understand the datasets and code structure,
* reproduce the baseline results,
* organize the project clearly,
* make at least three meaningful improvements,
* run a small benchmark,
* and answer questions about the project

So! Before we get into the project, let us consolidate our understanding briefly, by recognizing some key concepts we will explore: 
* **First of all, what is even a time-series?** It is easily understand when contrasting a single photo with a movie, which is a series of photos mapped overtime; each photo belongs somewhere on the timeline. 

* In 2017, a Google research paper introduced **The Transformer**; the core architecture behind modern generative AI systems.
   * Before the transformer, deep learning architectures often fell victim to long short term memory issues and the forgetting problem.
   * With the introduction of transformers this problem is mitigated; transformers process entire sequences at once (as opposed to modularly, left-to-right as before), and it is able to reason how parts of the sequence relate to each other, regardless of how far apart they are. That means it can consider the beginning and ending of the movie at the same time.
* The **FordA dataset** is a classic benchmark dataset used to assess different ML model's abilities to diagnose mechanical issues from sensor readings. It has a binary pass/fail task; the model looks at the sensor data and has to classify whether the potentially-defective noise is indeed a noise of defection, or instead whether this is the sound of an engine running normally.
* The Jena Climate dataset, contrastingly recorded temperature data in Jena, Germany, every 10 minutes for nearly 8 years.
  * **What makes this time-series different from FordA?** Comparing the two examples highlights the two biggest distinctions in time-series data:
    Univariate vs. Multivariate (1 sensor vs. many sensors): FordA only tracked one measurement over time (engine vibration). Weather forecasting is multivariate—it tracks 7 different measurements simultaneously (temperature, pressure, humidity, wind speed, etc.) because knowing how air pressure and humidity are changing helps predict future temperature.
    Forecasting vs. Classification: Instead of outputting a category label ("broken" vs. "working"), the model outputs a continuous number (e.g., 14.2°C). It also relies heavily on natural daily and seasonal rhythms (day/night cycles, summer/winter trends).
    
Therefore, Time-series should not be confused with forecasting, which exercises prediction as opposed to analysis. Unlike seasonal data (like daily temperature swings), the faults in FordA aren't obvious spikes. The anomaly is buried in subtle patterns and relationships across the 500 readings—which makes it a great test for a Transformer's ability to spot connections across an entire sequence at once. 
  * **Transformer** processes all time steps in parallel using multi-head self-attention (`O(1)` sequential operations), letting any time step connect directly to any other step without relying on recurrence.
  * **LSTM (Long Short-Term Memory)** works through sequences one step at a time (`h_t` depends on `h_{t-1}`), using gated memory pathways (cell state plus forget, input, and output gates) to keep track of important patterns over time.

Now, let's begin! 

---

## Task 1: Baseline Reproduction & Observations

In this section I explored and execute both Keras examples and reproduce the baselines of the provided benchmark models. Then, I will record observations. I executed both Keras examples end-to-end in Google Colab, using the NVIDIA T4 GPU.

My findings are as follows:

### Baseline A — Time-Series Classification with Transformer (`FordA`)

* **Dataset & Preprocessing**: Univariate automotive engine sensor dataset (`FordA`) with **3,601 training sequences** and **1,320 test sequences**. Each sequence is **500 time steps** long (`shape: (3601, 500, 1)`) and maps to **2 classes** (`0` or `1`).
* **Model Architecture**: 4 stacked Transformer encoder blocks (`head_size=256`, `num_heads=4`, `ff_dim=4`, `dropout=0.25`) followed by `GlobalAveragePooling1D` and an MLP classification head (`mlp_units=[128]`, `mlp_dropout=0.4`), coming out to **29,258 trainable parameters**.
* **Training Setup**: Adam optimizer (`lr=1e-4`), `sparse_categorical_crossentropy` loss, `batch_size=64`, `validation_split=0.2`, and up to `150` epochs with `EarlyStopping(patience=10, restore_best_weights=True)`.

**Results & Takeaways:**
* **Epochs Completed**: Stopped early at **Epoch 11 / 150**
* **Test Loss**: `0.6931`
* **Test Accuracy**: `0.5159` (**51.59%**)
* **Observation**: Because the learning rate was fixed at a low `1e-4` without a warmup schedule, the validation loss immediately stalled around `~0.6932` (`ln(2)`, which is basically random guessing for a binary task). After 10 epochs with no real progress, `EarlyStopping` kicked in and ended the run.

Though my execution stopped early, at epoch 11 of 150, that should not be confused as a defective nor unanticipated outcome. When Keras notices a lack of validation_loss improvement after 10 consecutive epochs, it halts. Such was my case.

Because we are simply using the baseline that has yet to be tuned for success, such an outcome can be anticipated. Improving it? We will get to that in Task 2 (..◜ᴗ◝..)

---

### Baseline B — Time-Series Forecasting with LSTM (`Jena Climate`)

* **Dataset & Preprocessing**: Max Planck Institute Jena Climate dataset sampled once per hour (`step=6` from the raw 10-minute recordings), standardized using the training-set mean and standard deviation across **7 weather features** (pressure, temperature, saturation vapor pressure, vapor pressure deficit, specific humidity, airtightness, and wind speed).
* **Input / Output Structure**:
  * **Input (`past = 720` raw steps $\rightarrow$ `120` hourly steps)**: A rolling window covering 5 days of weather history (`shape: (batch_size, 120, 7)`).
  * **Output (`future = 72` raw steps $\rightarrow$ `+12` hours)**: A single future temperature value 12 hours ahead (`shape: (batch_size, 1)`).
* **Model Architecture**: A single recurrent `LSTM(32)` layer connected to a `Dense(1)` output layer.
* **Training Setup**: Adam optimizer (`learning_rate=0.001`), Mean Squared Error (`mse`) loss, `batch_size=256`, trained for **10 epochs** (`50` steps per epoch) with `EarlyStopping` and `ModelCheckpoint`.

**Results & Takeaways:**
* **Final Training Loss (MSE, Epoch 10)**: `0.6926 `
* **Final Validation Loss (MSE, Epoch 10)**: `0.6940 `
* **Observation**: Both training and validation MSE dropped smoothly across all 10 epochs without diverging, showing no signs of overfitting. Looking at the sample validation plots, the LSTM tracks multi-hour temperature trends pretty well overall, though it slightly lags behind on sharp temperature peaks.

<img src="loss.png" alt="LSTM Baseline Loss Curve" width="400">

<img src="prediction1.png" alt="LSTM Baseline Sample Prediction 1" width="260"> <img src="prediction2.png" alt="LSTM Baseline Sample Prediction 2" width="260"> <img src="prediction3.png" alt="LSTM Baseline Sample Prediction 3" width="260">
<img src="prediction4.png" alt="LSTM Baseline Sample Prediction 4" width="260"> <img src="prediction5.png" alt="LSTM Baseline Sample Prediction 5" width="260">

---

## Task 2: Baseline Reproduction & Observations
For this section I have to choose one of the two lovely models we've just explored and make three meaningful modifications towards their success. 

I will be choosing the FordA dataset, and I aim to apply the following modifications with the following anticipated outcomes: 
1. Increase the Learning Rate (1e-4 --> 1e-3)
   * With no learning-rate warmup schedule, `1e-4` was too small for Adam to move the attention weights off the initial `0.693` plateau before EarlyStopping triggered. Bumping it to `1e-3` lets the model actually start learning in the first few epochs.
2. Reduce the Number of Transformer Blocks (num_transformer_blocks: 4 --> 2)
   * Stacking 4 Transformer blocks on a small univariate dataset (3,601 examples) makes optimization harder without warmup. Cutting it to 2 blocks shortens the gradient path and speeds up convergence.
3. Reduce Attention Head Size (head_size: 256 --> 64) (or lower Dropout: dropout=0.1, mlp_dropout=0.2)
   * A head_size of 256 across 4 heads is oversized for a single-channel sensor signal (shape: (500, 1)). Shrinking head_size to 64 cuts unnecessary parameter bloat and helps the smaller network generalize faster.
  
So let's get into it! 

### Experimental Results Comparison
I ran my model (see Tomi timeseries_classification_transformer.ipynb)
<img src="forda_improved_curves.png" alt="FordA Improved Curvers" width="750">

| Experiment | Trainable Params | Epochs Run | Training Time | Test Loss | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Task 1)** | 29,258 | 11 | — | 0.6931 | 51.59% |
| **Mod 1: Higher LR (`1e-3`)** | 29,258 | 22 | 394.5 s | 0.6927 | 51.59% |
| **Mod 2: + Fewer Blocks (`2`)** | 14,886 | 18 | 165.1 s | 0.6927 | 51.59% |
| **Mod 3: + Smaller Head Size (`64`)** | **4,134** | 18 | **84.2 s** | **0.6927** | **51.59%** |

### Key Takeaways & Conclusion

* **Efficiency Improved Dramatically, But Accuracy Stayed Locked at Majority-Class Guessing**:
  * Cutting the encoder stack from 4 blocks to 2 and shrinking `head_size` from `256` to `64` reduced total trainable parameters by **85.9%** (`29,258` $\rightarrow$ `4,134`) and cut training runtime nearly **4.7×** (`394.5 s` $\rightarrow$ `84.2 s`) with zero degradation in test loss (`0.6927`).
  * However, test accuracy remained completely unchanged at **51.59%** across all three runs—meaning the classifier is still predicting the majority class (`51.59%` of the test set) rather than separating the two engine states.
* **What the Training Curves Show**:
  * Looking at the loss and accuracy curves for the final model (Mod 3), validation loss stays flat around `~0.6934` ($\approx \ln(2)$) while training loss fluctuates noisily within a tiny band (`0.6926–0.6931`), and validation accuracy stays flat at `50.2%` across all 18 epochs before `EarlyStopping` halts the run.
* **Why Hyperparameter Tuning Alone Didn't Fix Convergence**:
  * Even with a higher learning rate (`1e-3`), fewer blocks, and smaller heads, a pure Transformer trained from scratch on only 3,601 univariate sequences struggles without **learning-rate warmup** or **positional encoding** (since `GlobalAveragePooling1D` over self-attention without positional embeddings discards temporal order). Simply scaling down model width and depth made training much faster and lighter, but structural additions (such as positional encodings, a learning-rate warmup schedule, or convolutional feature extraction) are needed to actually push accuracy past the binary guessing threshold.

---
 
## Task 3: Master Benchmark Summary & Reflection

### Cross-Task Benchmark Comparison

| Task & Problem Type | Dataset | Model Variant | Trainable Params | Epochs / Runtime | Primary Test / Val Metric |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Task 1 — Classification** | `FordA` (Univariate) | Baseline Transformer (`4` blocks, `head=256`, `lr=1e-4`) | 29,258 | 11 / — | **51.59%** Test Acc (`0.6931` Loss) |
| **Task 2 — Classification** | `FordA` (Univariate) | Mod 1 Transformer (`lr=1e-3`) | 29,258 | 22 / 394.5 s | **51.59%** Test Acc (`0.6927` Loss) |
| **Task 2 — Classification** | `FordA` (Univariate) | Mod 2 Transformer (`2` blocks, `lr=1e-3`) | 14,886 | 18 / 165.1 s | **51.59%** Test Acc (`0.6927` Loss) |
| **Task 2 — Classification** | `FordA` (Univariate) | Mod 3 Transformer (`2` blocks, `head=64`, `lr=1e-3`) | **4,134** | **18 / 84.2 s** | **51.59%** Test Acc (`0.6927` Loss) |
| **Task 1 — Forecasting** | `Jena Climate` (Multivariate) | Baseline `LSTM(32)` (`120` steps $\rightarrow$ `+12h`) | ~5,153 | 10 / — | **`0.1313`** Val MSE (`0.0990 ` Train MSE) |

### Project Reflection: Transformer vs. LSTM on Time-Series Data

* **Inductive Bias Matters on Small Time-Series Datasets:**
  * Even after reducing the `FordA` Transformer by **85.9%** (`29,258` $\rightarrow$ `4,134` parameters) and cutting training time nearly **4.7×**, accuracy stayed locked at **51.59%** (majority-class guessing). Because self-attention lacks built-in recurrence or positional embeddings in the baseline architecture, training a pure Transformer from scratch on 3,601 univariate sequences without learning-rate warmup struggles to capture sequential order.
  * By contrast, the compact single-layer **`LSTM(32)`** on `Jena Climate` converged smoothly within 10 epochs. Recurrent gating naturally preserves step-by-step temporal ordering, making LSTMs much easier to optimize out of the box on moderate-sized continuous time-series data.
* **Efficiency vs. Convergence Trade-Off:**
  * Tuning depth (`4` $\rightarrow$ `2` blocks) and attention width (`head_size` `256` $\rightarrow$ `64`) solved the computational bloat of the baseline Transformer, bringing its parameter count down to roughly match the lightweight `LSTM(32)` (`4,134` vs. `~5,153` parameters).
  * However, fixing accuracy on `FordA` requires architectural changes—such as adding positional encodings, a learning-rate warmup schedule, or 1D convolutional front-ends—rather than hyperparameter scaling alone.
* **Task Formulation Differences:**
  * Classification (`FordA`) compresses an entire 500-step window into a single binary decision via global pooling, which is sensitive to class balance and optimization plateaus. Forecasting (`Jena Climate`) gets dense continuous feedback at every window step via MSE, resulting in smoother gradient updates and predictable convergence.
 
---

## Task 4: Project Questions & Takeaways

### 1. Which model did you find easier to understand and why?
Between the two, I found the **LSTM forecasting model** on the Jena Climate dataset much easier to understand. 

* **Intuitive flow:** The LSTM processes weather readings one hour at a time—passing forward what is worth remembering and forgetting what isn't—which matches how we naturally think about time moving forward. Plus, the code itself is super straightforward: just a single `LSTM(32)` layer feeding into one `Dense(1)` output to predict a single temperature number 12 hours ahead.
* **Why the Transformer felt trickier:** Even though the idea of looking at the whole sequence at once makes sense conceptually, the actual Keras implementation has a lot more moving parts stacked together (4 encoder blocks, multi-head self-attention, residual connections, layer normalization, global pooling, and an MLP head). Trying to trace how a 500-step sensor reading turns into a binary pass/fail label through all those projections is a bit less intuitive at first glance.

---

### 2. What improvement did you try, and what did you learn from it?
Since the baseline `FordA` Transformer got stuck at **51.59% accuracy** (`0.6931` loss) and stopped early at Epoch 11, I tried three incremental changes to help it train better and faster:
1. **Increased the learning rate** (`1e-4` --> `1e-3`) and bumped `EarlyStopping` patience from `10` to `15` so the model had more room to get past the starting plateau.
2. **Cut the number of Transformer blocks in half** (`4` --> `2`) since the dataset is relatively small (`3,601` training sequences).
3. **Shrunk the attention head size** (`256` --> `64`) so the model wasn't oversized for a single-sensor (`univariate`) signal.

**What I learned:**
* **Smaller models train way faster without losing performance:** Cutting the blocks and head size dropped the parameter count by nearly **86%** (`29,258` --> `4,134`) and sped up training almost **4.7×** (`394.5 s` --> `84.2 s`), while keeping the exact same test results (`0.6927` loss).
* **Hyperparameter tweaks alone don't always fix convergence:** Even with a higher learning rate and a lighter architecture, accuracy stayed flat at **51.59%** (basically guessing the majority class). That taught me that on a small time-series dataset, simply shrinking layers or raising the learning rate isn't enough—a Transformer needs structural help like **positional encodings** (so it doesn't lose track of time order) or a **learning-rate warmup schedule** to actually break out of a flat loss plateau.
