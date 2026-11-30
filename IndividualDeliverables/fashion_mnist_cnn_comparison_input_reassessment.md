# Fashion MNIST CNN Architecture Comparison & Input Preprocessing Reassessment

---

## 1. Intricate Comparison of All Models

The table below compares the three custom architectures alongside the three established baseline benchmarks evaluated under identical training conditions ($15$ epochs, batch size $64$, Adam optimizer with learning rate $10^{-3}$, $10\%$ validation split, and random seed $42$).

| Feature / Dimension | Model 1: Custom CNN | Model 2: DWSep + GroupNorm | Model 3: Multi-Scale SE CNN | Baseline 1: LeNet-5 | Baseline 2: VGG-Style | Baseline 3: Compact ResNet |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Role** | Custom Architecture 1 | Custom Architecture 2 | Custom Architecture 3 | Classical Baseline | Deep-Stack Baseline | Residual Baseline |
| **Framework** | TensorFlow / Keras | PyTorch | TensorFlow / Keras | Both (TF & PyTorch) | Both (TF & PyTorch) | Both (TF & PyTorch) |
| **Artifact / Weight Format** | `.weights.h5` (weights only; requires rebuilding architecture) | `.pt` (`state_dict` weights only; requires rebuilding class) | `.keras` (full serialized model: graph, weights, optimizer) | Matches host script | Matches host script | Matches host script |
| **Input Tensor Layout** | Channels-last: $(28, 28, 1)$ | Channels-first: $(1, 28, 28)$ | Channels-last: $(28, 28, 1)$ | Matches host framework | Matches host framework | Matches host framework |
| **Conv Block Count** | $2$ blocks | $3$ blocks | $3$ blocks | $2$ blocks | $2$ blocks ($2$ convs/block) | $1$ stem + $3$ residual blocks |
| **Convolution Type** | Standard $3 \times 3$ `Conv2D` | Block 1: Standard $3 \times 3$; Blocks 2–3: Depthwise $3 \times 3$ + Pointwise $1 \times 1$ | Parallel standard $3 \times 3$ ($d=1$) + dilated $3 \times 3$ ($d=2$) concatenated | Standard $5 \times 5$ `Conv2D` | Stacked $3 \times 3$ `Conv2D` pairs | Residual $3 \times 3$ pairs + $1 \times 1$ projection shortcut |
| **Channel Progression** | $32 \to 64$ | $32 \to 64 \to 128$ | $32 \to 64 \to 128$ | $6 \to 16$ | $32 \to 64$ | $32 \to 32 \to 64 \to 64$ |
| **Normalization Layer(s)** | `BatchNormalization` (after each conv) | `GroupNorm(8)` (after every depthwise & pointwise conv) + `LayerNorm` (head) | `LayerNormalization` (after multi-scale concat in every block) | None | `BatchNormalization` (after every conv) | `BatchNormalization` (after every conv & shortcut) |
| **Activation Function** | `ReLU` | `GELU` | `Swish` (SiLU) | `Tanh` | `ReLU` | `ReLU` |
| **Attention Mechanism** | None | None | Squeeze-and-Excitation (SE, reduction ratio $r=4$) | None | None | None |
| **Spatial Downsampling** | `MaxPooling2D` ($2 \times 2$) $\times 2$ | `MaxPool2d` ($2 \times 2$) $\times 2$ (Blocks 1–2) | `MaxPooling2D` ($2 \times 2$) $\times 2$ (Blocks 1–2) | `AveragePooling` ($2 \times 2$) $\times 2$ | `MaxPooling` ($2 \times 2$) $\times 2$ | Strided convolution ($s=2$) in ResBlock 2 |
| **Regularization** | `Dropout(0.25)` per block + `Dropout(0.5)` in head | `Dropout2d(0.15, 0.20, 0.25)` + `Dropout(0.3)` in head | `SpatialDropout2D(0.10, 0.15, 0.20)` + `Dropout(0.3)` in head | None | `Dropout(0.25)` per block + `Dropout(0.5)` in head | Implicit via BN + Global Avg Pooling |
| **Classification Head** | `Flatten` $\to$ `Dense(128)` $\to$ `Dense(10)` | `AdaptiveAvgPool2d(1)` $\to$ `Linear(64)` $\to$ `Linear(10)` | `GlobalAveragePooling2D` $\to$ `Dense(64)` $\to$ `Dense(10)` | `Flatten` $\to$ `Dense(120)` $\to$ `Dense(84)` $\to$ `Dense(10)` | `Flatten` $\to$ `Dense(128)` $\to$ `Dense(10)` | `GlobalAveragePooling` $\to$ `Dense(10)` |
| **Approx. Parameters** | $\approx 422\text{k}$ | $\approx 20\text{k}$ | $\approx 113\text{k}$ | $\approx 62\text{k}$ | $\approx 470\text{k}$ | $\approx 151\text{k}$ |
| **Grad-CAM Target Map** | Last `Conv2D` ($14 \times 14$ before 2nd pool) | `block3` output ($7 \times 7$) | `gradcam_target` in Block 3 ($7 \times 7$) | N/A (benchmark only) | N/A (benchmark only) | N/A (benchmark only) |
| **Primary Design Strength** | Simple, fast, strong baseline accuracy | Extreme parameter efficiency ($\sim 20\times$ smaller than Model 1), batch-size independent | Captures local textures & global silhouettes simultaneously; channel re-weighting | Historical low-capacity reference point | Deeper effective receptive field ($5 \times 5$ via stacked $3 \times 3$) | Smooth gradient flow via skip connections; no heavy `Flatten` layer |

### Key Architectural Takeaways
* **Parameter Bottleneck (`Flatten` vs. Global Pooling):** Model 1 and VGG-Style carry $>400\text{k}$ parameters largely because flattening a $7 \times 7 \times 64$ feature map into a $128$-unit dense layer alone costs $3{,}136 \times 128 \approx 401\text{k}$ parameters. Model 2, Model 3, and Compact ResNet replace `Flatten` with Global/Adaptive Average Pooling, drastically reducing overfitting risk and model size.
* **Batch-Dependent vs. Batch-Independent Normalization:** Model 1 uses `BatchNormalization`, which computes statistics across the mini-batch. Model 2 (`GroupNorm`) and Model 3 (`LayerNormalization`) compute statistics strictly per sample, making them invariant to batch size and identical between training and inference modes.
* **Spatial vs. Element-wise Dropout:** Model 1 applies standard `Dropout` to 2D feature maps, whereas Models 2 and 3 use `Dropout2d` / `SpatialDropout2D`, which drops entire feature channels—better suited to convolutional maps where adjacent pixels are strongly correlated.

---

## 2. Explaining the Input Requirement

> *"Proper input reshaping ($28 \times 28 \times 1$) and pixel intensity normalization."*

This requirement covers two foundational preprocessing steps that bridge raw image arrays and convolutional layers:

### A. Proper Input Reshaping ($28 \times 28 \times 1$)
* **The raw format:** Fashion MNIST loads as 2D grayscale matrices of shape $(N, 28, 28)$—containing $N$ images, each $28$ pixels high and $28$ pixels wide, with no explicit color-channel axis.
* **Why a 4D tensor is required:** 2D convolutional layers expect a 4D tensor that explicitly declares the number of input channels $C_{\text{in}}$ so the layer can initialize kernels of shape $(k_h, k_w, C_{\text{in}}, C_{\text{out}})$. For RGB images, $C_{\text{in}} = 3$; for grayscale Fashion MNIST images, $C_{\text{in}} = 1$.
* **Framework conventions:**
  * **TensorFlow / Keras (channels-last, `NHWC`):** Reshapes each sample to $(28, 28, 1)$, giving a dataset tensor of $(N, 28, 28, 1)$.
  * **PyTorch (channels-first, `NCHW`):** Reshapes each sample to $(1, 28, 28)$, giving a batch tensor of $(N, 1, 28, 28)$. Both represent the exact same single-channel $28 \times 28$ image; the axis order is dictated by the framework's convolution backend.

### B. Pixel Intensity Normalization
* **The raw range:** Raw Fashion MNIST pixels are 8-bit unsigned integers (`uint8`) in the range $[0, 255]$.
* **Why normalization is required:**
  1. **Gradient stability:** Large input magnitudes produce large initial pre-activations, which can cause exploding gradients or push saturating activations (`tanh` in LeNet-5, `sigmoid` in Model 3's SE gates) into flat regions where gradients vanish.
  2. **Consistent optimization:** Scaling inputs to a small, uniform range keeps the loss landscape well-conditioned so `Adam` with a standard learning rate ($10^{-3}$) converges smoothly and rapidly.
  3. **Floating-point compatibility:** Casting from `uint8` to `float32` is required for automatic differentiation.
* **Two valid forms of pixel normalization:**
  * **Min-Max Scaling to $[0, 1]$:**
    $$x_{\text{norm}} = \frac{x}{255.0}$$
  * **Z-Score Standardization (zero mean, unit variance):**
    $$x_{\text{std}} = \frac{x / 255.0 - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
    where for Fashion MNIST training data, $\mu_{\text{train}} \approx 0.2860$ and $\sigma_{\text{train}} \approx 0.3530$.

---

## 3. Reassessment of All Three Models

| Model | Current Reshaping Implementation | Current Normalization Implementation | Meets Requirement? | Needs Changes? |
| :--- | :--- | :--- | :--- | :--- |
| **Model 1** (TF `.weights.h5`) | `[..., np.newaxis]` $\to$ `(60000, 28, 28, 1)` | `.astype("float32") / 255.0` $\to$ $[0, 1]$ | **Yes** | **No mandatory changes.** |
| **Model 2** (PyTorch `.pt`) | `transforms.ToTensor()` $\to$ `(1, 28, 28)` (`CHW`) | `transforms.ToTensor()` $\to$ `float32` in $[0, 1]$ | **Yes** (framework-idiomatic) | **No mandatory changes** (optional explicit comment/assertion recommended). |
| **Model 3** (TF `.keras`) | `[..., np.newaxis]` $\to$ `(60000, 28, 28, 1)` | `.astype("float32") / 255.0` $\to$ $[0, 1]$ | **Yes** | **No mandatory changes.** |

### Detailed Audit & Optional Improvements

1. **Verdict: No Bug Fixes Required**
   All three models correctly add the singleton grayscale channel and convert pixel intensities from `uint8` $[0, 255]$ to `float32` $[0, 1]$. Training, evaluation, and Grad-CAM visualizations all operate on valid, normalized 4D tensors.

2. **Subtlety in Model 2 (PyTorch `ToTensor()` is Implicit)**
   * In PyTorch, `transforms.ToTensor()` performs **both** steps automatically: it converts a $28 \times 28$ PIL image into a `float32` tensor of shape $(1, 28, 28)$ and divides pixel values by $255.0$.
   * **Recommendation:** If your code is being graded visually against the rubric *"Proper input reshaping ($28 \times 28 \times 1$) and pixel intensity normalization,"* add a one-line comment or shape assertion (e.g., `assert train_ds[0][0].shape == (1, 28, 28)`) so it is immediately obvious that `ToTensor()` satisfies both requirements using PyTorch's channels-first convention.

3. **Optional Upgrade: Z-Score Standardization vs. $[0, 1]$ Scaling**
   * Because Models 1, 2, and 3 all use internal normalization (`BatchNorm`, `GroupNorm`, `LayerNorm`), scaling to $[0, 1]$ already produces strong, stable convergence.
   * Switching to z-score standardization ($\mu = 0.2860, \sigma = 0.3530$) is **optional** and primarily benefits **LeNet-5** (which has no internal normalization layers and uses `tanh`).
   * **Caution:** If you add `transforms.Normalize((0.2860,), (0.3530,))` in Model 2 or standardize `x_test` in Models 1 and 3, remember to **un-normalize** images before plotting them in the Grad-CAM `plt.imshow()` calls so the grayscale garment visuals remain crisp.

4. **Optional Upgrade for Model 3 (`.keras` Standalone Inference)**
   * Because `.keras` files are meant for standalone deployment without needing external preprocessing scripts, you can optionally embed `layers.Rescaling(1.0 / 255.0)` as the first layer inside `build_multiscale_se_cnn()` and feed raw $[0, 255]$ tensors. However, keeping preprocessing outside the model as currently written ensures 100% identical input pipelines across all benchmarked models.