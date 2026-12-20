# Emotion Detection from Text (NLP)

A multi-class text classification project that predicts the **emotion** behind a sentence using classic NLP preprocessing, **TF-IDF** features and a **Support Vector Machine (SVM)**.

## Overview

Given a short piece of text such as *"i didnt feel humiliated"*, the model classifies it into one of six emotions:

`joy` · `sadness` · `anger` · `fear` · `love` · `surprise`

## Dataset

| File | Samples | Format |
|---|---|---|
| `train.txt` | 16,000 | `text;emotion` |
| `test.txt` | 2,000 | `text;emotion` |

Class distribution in the training set:

| Emotion | Count |
|---|---|
| joy | 5,362 |
| sadness | 4,666 |
| anger | 2,159 |
| fear | 1,937 |
| love | 1,304 |
| surprise | 572 |

## Workflow

1. **Load data** with Pandas (`;` separated) and check for missing values (none found).
2. **Encode labels**: map each emotion to an integer.
3. **Clean text**
   - convert to lowercase
   - remove punctuation
   - remove digits
   - remove non-ASCII characters / emojis
   - tokenize with NLTK
   - remove English stop words
4. **Split** the data 80/20 (`random_state=42`).
5. **Vectorize** with `TfidfVectorizer` (13,359 features learned from the training split).
6. **Train** an `SVC` model.
7. **Evaluate** on the held-out 20% split.

## Result

| Model | Features | Accuracy (held-out 20%) |
|---|---|---|
| SVM (`SVC`, default RBF kernel) | TF-IDF | **85.16%** |

## Tech Stack

- **Language:** Python
- **Libraries:** Pandas, NumPy, NLTK, Scikit-learn, Matplotlib, Seaborn
- **Tools:** Jupyter Notebook

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/ns4390037-debug/emotion-detection-nlp.git
cd emotion-detection-nlp

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn nltk scikit-learn jupyter

# 3. Download NLTK data (run once in Python)
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"

# 4. Open the notebook
jupyter notebook emotion_detection.ipynb
```

## Project Structure

```
emotion-detection-nlp/
├── emotion_detection.ipynb
├── train.txt
├── test.txt
└── README.md
```

## Future Improvements

- Evaluate on `test.txt` and add a classification report / confusion matrix
- Handle class imbalance (e.g. `class_weight='balanced'`)
- Try Logistic Regression, Naive Bayes and hyperparameter tuning
- Try lemmatization and n-gram TF-IDF features
- Wrap the model in a small Flask/Streamlit demo app

## Author

**Nishant Sharma** · [GitHub](https://github.com/ns4390037-debug) · [LinkedIn](https://www.linkedin.com/in/nishant-sharma-412984338/)
