# Deep Learning Architectures for Image and Text Analysis — Fashion-MNIST

**Integrative Activity** · Neural Network Design and Deep Learning · Tecnológico de Monterrey

Claudio Ahuatzi Quintana · Diego José Macedo Fuentes · Aldo Tolentino Luna

Three custom convolutional networks (one per team member) classify the 10 Fashion-MNIST garment classes from pixels.
A recurrent network (BiLSTM) classifies a text description of the same garments. Late fusion combines the two, and an
error-correlation analysis shows why text resolves the visual ambiguity between upper-body garments
(T-shirt/top, Pullover, Coat, Shirt).

## Results

| Model | Input | Parameters | Test accuracy | Macro F1 |
|---|---|---|---|---|
| Model 1 · Custom CNN (Diego) | image | 421,930 | 91.07 % | 91.08 % |
| Model 2 · DWSep + GroupNorm CNN (Aldo) | image | 21,066 | 88.65 % | 88.57 % |
| Model 3 · Multi-Scale SE CNN (Claudio) | image | 112,834 | 91.36 % | 91.27 % |
| Best baseline · VGG-style (Keras) | image | 468,394 | 92.85 % | 92.84 % |
| Best baseline · VGG-style (PyTorch) | image | 468,010 | 92.97 % | 92.92 % |
| BiLSTM text classifier (team) | text | 89,738 | 90.19 % | 90.22 % |
| **Model 1 + BiLSTM, late fusion (product)** | image + text | 511,668 | **98.65 %** | **98.65 %** |
| Model 3 + BiLSTM, late fusion (product) | image + text | 202,572 | 98.57 % | 98.57 % |
| Model 2 + BiLSTM, late fusion (product) | image + text | 110,804 | 98.10 % | 98.10 % |
| Ensemble of the 3 CNNs (no text) | image | 555,830 | 91.26 % | 91.19 % |

All values are on the 10,000-image test set; F1 is macro-averaged. The image and text models fail on almost unrelated
samples (φ = 0.015–0.019 for the three CNNs), so fusion fixes most of the CNNs' errors on upper-body garments: with
Model 3, Shirt recall rises from 68.4 % (CNN) to 93.2 % (fused), and upper-body accuracy from 82.75 % to 96.43 %.
Averaging the three CNNs with each other gains nothing, because they share the same confusions. The captions are synthetic,
generated from the class label, so the fusion gain is an upper bound for real product text (see the report's Limitations).

## Repository layout

```
IndividualDeliverables/            Part 1 · one custom CNN per member (individual work)
├── NeuralNetworkDiego/            Model 1 · Diego José Macedo Fuentes · TensorFlow/Keras
│   ├── NeuralNetwork1.ipynb
│   ├── fashion_cnn_best.weights.h5          custom CNN (weights only; rebuild with build_fashion_cnn)
│   └── lenet_5 / vgg_style / compact_resnet .weights.h5   baselines
├── NeuralNetwork2/                Model 2 · Aldo Tolentino Luna · PyTorch
│   ├── NeuralNetwork2.ipynb
│   ├── dwsep_groupnorm_best.pt              custom CNN (state_dict)
│   └── lenet_5 / vgg_style / compact_resnet .pt           baselines
└── NeuralNetwork3/                Model 3 · Claudio Ahuatzi Quintana · TensorFlow/Keras
    ├── NeuralNetwork3.ipynb
    ├── multiscale_se_best.h5                custom CNN (full model)
    └── lenet_5 / vgg_style / compact_resnet .h5           baselines

TeamDeliverables/                  Part 2 · team work
├── RNN_Text_Analysis/
│   ├── RNN_text_analysis.ipynb    text pipeline, LSTM/GRU tuning, evaluation, CNN + RNN fusion, live demo
│   └── artifacts/                 caption corpus, vocabulary, RNN weights, result tables (.csv), figures (.png)
├── Report_Integrative_Activity.docx   IEEE-style report (editable; export to Report_Integrative_Activity.pdf)
└── Presentation.pdf                   15-minute presentation (to add)
```

Each notebook covers, for its model: input reshaping (28 × 28 × 1) and pixel normalization, the architecture, training,
learning curves, a normalized confusion matrix, Grad-CAM, and a benchmark against LeNet-5, a VGG-style network and a
compact ResNet trained under identical hyperparameters (15 epochs, batch size 64, Adam with learning rate 1 × 10⁻³,
10 % validation split, seed 42), scored with accuracy, macro precision, recall and F1.

## How to run

Python 3.13 is recommended (TensorFlow does not support every newer Python release).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install tensorflow torch torchvision numpy pandas matplotlib seaborn scikit-learn ipykernel
```

* **Part 1:** open a notebook in `IndividualDeliverables/` and run all cells. Each one downloads Fashion-MNIST
  on first use (into a `data/` folder that git ignores) and retrains its models (about 40–60 min on a CPU).
* **Part 2:** run `TeamDeliverables/RNN_Text_Analysis/RNN_text_analysis.ipynb` from inside the repository. It loads the
  three CNNs from `IndividualDeliverables/` (PyTorch is needed for Model 2) and takes about 20 min on a CPU.
* **Live demo:** after Part 2 has run, `demo(i)` shows test garment `i` classified by the CNN, by the RNN from its caption,
  and by the fusion; `demo(i, cnn="CNN Model 1 (Custom CNN)")` uses another member's CNN; `classify_text("...")` classifies
  any description.

## Dataset

Fashion-MNIST: H. Xiao, K. Rasul and R. Vollgraf, "Fashion-MNIST: a novel image dataset for benchmarking machine
learning algorithms," arXiv:1708.07747, 2017. Downloaded automatically by Keras / torchvision; not stored in this
repository.

## Security

No API keys, tokens or credentials are needed or stored: all data is downloaded from public sources. `.gitignore`
excludes environment files (`.env*`), key and certificate files and the downloaded dataset.
