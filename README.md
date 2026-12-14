# Multi-Task Learning for Emotion and Hate Speech Detection

A single deep learning model that performs **two NLP classification tasks at once**: detecting the **emotion** in a sentence (6 classes) and detecting **hate speech or offensive language** (3 classes). Built with TensorFlow/Keras.

## How it works

```
 emotion text ─┐                                                   ┌─> Dense softmax (6) → emotion
               ├─> shared Embedding → shared LSTM(64) → shared ─────┤
 hate text ────┘     (128-dim)                    pooling+dropout   └─> Dense softmax (3) → hate / offensive / neither
```

- **Hard parameter sharing**: both tasks share the embedding, LSTM, pooling and dropout layers. Each task has its own output layer and loss, and the model minimises the sum of the two losses.
- **Data**: 12,000 examples per task from two public datasets (see `data/README.md`): 2,000 per emotion, and for toxicity all 1,430 hate speech and 4,163 neutral tweets plus 6,407 sampled offensive tweets.
- **Preprocessing**: NLTK stop-word removal, Keras tokenisation (fitted on training data only), padding to 50 tokens.
- **Evaluation**: stratified 80/20 train/test split per task; accuracy, per-class precision/recall/F1 and confusion matrices on the held-out test sets.
- **Demo**: a `classify_text()` function and an ipywidgets interface that give every new sentence both an emotion and a toxicity label, with confidence scores.

## Results

Held-out test sets of 2,400 examples per task (CPU training, early stopping kept the best epoch, epoch 3 of 5; fixed seeds, so the numbers repeat on every run):

| Task | Test accuracy | Macro F1 | Notes |
|---|---|---|---|
| Emotion (6 classes) | **78.1%** | 0.78 | best: surprise 0.94, love 0.87; weakest: sadness 0.59, joy 0.64 |
| Hate speech / offensive / neither | **82.5%** | 0.74 | offensive 0.88, neither 0.87, hate speech 0.45 |

**Limitations**
- Hate speech is the hardest class (F1 0.45): it has only 1,430 examples and is often confused with offensive language, as in the original Davidson et al. study.
- The toxicity head was trained only on tweets from the Davidson et al. (2017) dataset. On plain sentences unlike tweets it can be wrong with low confidence: in the demo, "I feel really lonely and lost today" gets *hate speech* at 63%. Treat its output on non-tweet text with caution.

## Project structure

```
multi-task-nlp-emotion-hate-speech/
├── data/README.md                          # where to download the two datasets
├── notebooks/multi_task_learning_nlp.ipynb # full pipeline: data → model → training → evaluation → demo
└── requirements.txt
```

## How to run

1. Download `emotions.csv` and `labeled_data.csv` into `data/` (links in `data/README.md`).
2. Install and launch:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook notebooks/multi_task_learning_nlp.ipynb
```

Training is much faster on a GPU. The notebook also runs in Google Colab: upload the two CSV files and set `DATA_DIR` to their folder.
