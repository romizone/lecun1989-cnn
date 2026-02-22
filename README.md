<div align="center">

# 🧠 LeCun 1989 CNN

### Reproduction of One of the First Convolutional Neural Networks

[![Live Demo](https://img.shields.io/badge/🌐_Live_Demo-lecun1989--cnn.vercel.app-00C7B7?style=for-the-badge&logo=vercel&logoColor=white)](https://lecun1989-cnn.vercel.app)
[![Paper](https://img.shields.io/badge/📄_Paper-LeCun_et_al._1989-B31B1B?style=for-the-badge)](https://yann.lecun.com/exdb/publis/pdf/lecun-89e.pdf)
[![Based On](https://img.shields.io/badge/🔬_Based_On-karpathy/lecun1989--repro-181717?style=for-the-badge&logo=github)](https://github.com/karpathy/lecun1989-repro)

<br/>

![Node.js](https://img.shields.io/badge/Node.js-339933?style=flat-square&logo=nodedotjs&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=flat-square&logo=javascript&logoColor=black)
![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero-brightgreen?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)
![Parameters](https://img.shields.io/badge/Parameters-9,760-orange?style=flat-square)
![Test Error](https://img.shields.io/badge/Test_Error-4.19%25-purple?style=flat-square)

<br/>

<img src="lecun1989.png" alt="LeCun 1989 CNN — Architecture, Training Curves & Misclassified Digits" width="720"/>

*Left: Network architecture diagram | Center: Training loss & error curves | Right: Misclassified test samples*



</div>

---

## 📖 About

A **faithful reproduction** of the convolutional neural network described in:

> **Y. LeCun, B. Boser, J. S. Denker, D. Henderson, R. E. Howard, W. Hubbard, L. D. Jackel**
> *"Backpropagation Applied to Handwritten Zip Code Recognition"*
> Neural Computation, Vol. 1, pp. 541–551, 1989 — AT&T Bell Laboratories

This was one of the **earliest successful applications** of backpropagation to a real-world problem. The network was used by the **U.S. Postal Service** to automatically read handwritten zip codes on envelopes.

Built entirely in **pure Node.js** with **zero dependencies** — no PyTorch, no TensorFlow, no NumPy. Every operation (convolution, backpropagation, SGD) is implemented from scratch.

---

## ✨ Features

| | Feature | Description |
|---|---|---|
| 🔢 | **Complete CNN Implementation** | All 4 layers with manual forward & backward pass |
| 📉 | **Training from Scratch** | SGD optimizer, MSE loss, 23 epochs (~27 seconds) |
| 🌐 | **Interactive Web Demo** | Draw digits and get real-time predictions in browser |
| 📊 | **Kernel Visualization** | See what the 12 H1 convolutional filters learned |
| 📦 | **Zero Dependencies** | Pure Node.js — no ML frameworks needed |
| 🎯 | **4.19% Test Error** | Closely matches Karpathy's PyTorch reproduction (4.09%) |
| 📥 | **Auto MNIST Download** | Preprocessor downloads and prepares data automatically |
| 🧮 | **Exact 1989 Architecture** | Per-unit biases, sparse H2 connectivity, tanh activation |

---

## 🏗️ Network Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────┐     ┌────────┐
│   INPUT     │     │     H1      │     │     H2      │     │   H3    │     │ OUTPUT │
│  1×16×16    │────▶│  12×8×8     │────▶│  12×4×4     │────▶│   30    │────▶│   10   │
│   Image     │     │ Conv 5×5/2  │     │ Sparse 5×5/2│     │   FC    │     │   FC   │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────┘     └────────┘
                      1,068 params       2,592 params       5,790 params     310 params
```

| Layer | Type | Output | Params |
|:------|:-----|:------:|-------:|
| Input | Image | 1×16×16 | — |
| H1 | Conv 5×5, stride 2 | 12×8×8 | **1,068** |
| H2 | Sparse Conv 5×5, stride 2 | 12×4×4 | **2,592** |
| H3 | Fully Connected | 30 | **5,790** |
| Output | Fully Connected | 10 | **310** |
| | | **Total** | **9,760** |

### 🔑 Key Design Decisions (1989)

- **🔗 Weight Sharing** — Units in the same feature map share weights, drastically reducing parameters
- **🗺️ Feature Maps** — H1 has 12 feature maps, each detecting different patterns (edges, corners, etc.)
- **🕸️ Sparse Connectivity** — H2 filters connect to only 8 of 12 H1 maps (not all), improving generalization
- **📐 Per-Unit Biases** — Each spatial position has its own bias (shape [12,8,8]), unlike modern CNNs
- **➗ tanh Activation** — Used throughout (ReLU wasn't popular yet)
- **📏 MSE Loss** — Mean Squared Error with ±1 targets (cross-entropy wasn't standard)

---

## 📊 Results

| Metric | 📄 Paper (1989) | 🐍 Karpathy (PyTorch) | 💚 Ours (Node.js) |
|:-------|:---------------:|:---------------------:|:-----------------:|
| Train Loss | 2.5e-3 | 4.07e-3 | **4.85e-3** |
| Train Error | 0.14% | 0.62% | **0.86%** |
| Test Loss | 1.8e-2 | 2.84e-2 | **3.02e-2** |
| Test Error | 5.0% | 4.09% | **4.19%** |
| Test Misses | 102 | 82 | **84** |

> 💡 Small differences are expected due to different datasets (original USPS zip codes vs. MNIST) and PRNG implementations.

---

## 🚀 Quick Start

### Prerequisites

- **Node.js** 18+ (uses ESM modules, native `fetch`, `zlib`)

### 1️⃣ Clone

```bash
git clone https://github.com/romizone/lecun1989-cnn.git
cd lecun1989-cnn
```

### 2️⃣ Download & Preprocess MNIST

```bash
node prepro.js
```

This will:
- 📥 Download MNIST from Google Cloud Storage (~11MB)
- 🔄 Resize images from 28×28 → 16×16 (bilinear interpolation)
- 🎲 Select 7,291 training + 2,007 test samples (seed 1337)
- 💾 Save binary files to `data/`

### 3️⃣ Train the CNN

```bash
node repro.js
```

This will:
- 🏋️ Train for 23 epochs (~27 seconds on modern hardware)
- 📈 Print loss & error after each epoch
- 💾 Save trained weights to `data/weights.json`

### 4️⃣ Launch Web Demo

```bash
node server.js
```

Open **http://localhost:3000** — draw a digit and see real-time predictions!

---

## 📁 Project Structure

```
lecun1989-cnn/
├── 📄 prepro.js          # MNIST download & preprocessing
├── 📄 repro.js            # CNN training (forward + backward pass)
├── 📄 server.js           # Simple HTTP server for web demo
├── 📄 vercel.json         # Vercel deployment config
├── 📄 package.json        # Project metadata (zero deps)
├── 📂 lib/
│   ├── 📄 tensor.js       # N-dimensional tensor implementation
│   └── 📄 rng.js          # Seedable PRNG (Mulberry32)
├── 📂 web/
│   └── 📄 index.html      # Single-file web UI (HTML + CSS + JS)
├── 📂 data/
│   └── 📄 weights.json    # Trained model weights (~200KB)
├── 📄 lecun-89e.pdf       # Original 1989 paper
└── 📄 lecun1989.png       # Demo screenshot
```

---

## 🧪 How It Works

### Training Pipeline

```
MNIST (28×28) ──▶ Resize (16×16) ──▶ Normalize [-1,+1] ──▶ Forward Pass ──▶ MSE Loss
                                                                │
                                                                ▼
                                          SGD Update ◀── Backward Pass (Manual Gradients)
```

### Browser Inference

```
Canvas (280×280) ──▶ Resize (16×16) ──▶ Normalize [-1,+1] ──▶ Forward Pass ──▶ Softmax ──▶ Prediction
                                                                   │
                                                          weights.json (200KB)
```

The entire forward pass runs **client-side in JavaScript** — no server round-trip needed for predictions.

---

## 🔗 References

| | Resource | Link |
|---|---|---|
| 📄 | Original Paper | [LeCun et al., 1989](https://yann.lecun.com/exdb/publis/pdf/lecun-89e.pdf) |
| 🐍 | Karpathy's PyTorch Reproduction | [karpathy/lecun1989-repro](https://github.com/karpathy/lecun1989-repro) |
| 🗃️ | MNIST Dataset | [Yann LeCun's MNIST Page](http://yann.lecun.com/exdb/mnist/) |
| 🌐 | Live Demo | [lecun1989-cnn.vercel.app](https://lecun1989-cnn.vercel.app) |

---

## 🛠️ Tech Stack

<div align="center">

| Technology | Purpose |
|:---:|:---|
| ![Node.js](https://img.shields.io/badge/Node.js_18+-339933?style=for-the-badge&logo=nodedotjs&logoColor=white) | Runtime & training |
| ![JavaScript](https://img.shields.io/badge/Vanilla_JS-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black) | Browser inference |
| ![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white) | Web UI (single file) |
| ![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white) | Dark theme styling |
| ![Canvas](https://img.shields.io/badge/Canvas_API-FF6F00?style=for-the-badge&logo=html5&logoColor=white) | Drawing & visualization |
| ![Vercel](https://img.shields.io/badge/Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white) | Deployment |

</div>

---

<div align="center">

### ⭐ Star this repo if you find it interesting!

Built with ❤️ as a tribute to the pioneers of deep learning.

*"The most important thing is to keep the most important thing the most important thing."*

</div>
