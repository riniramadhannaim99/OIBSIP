# Task 4: SMS Spam Detection with Machine Learning

**Oasis Infobyte Internship Program, Data Science track**
Author: Rini Ramadhan Naim

## Objective
Build a Natural Language Processing (NLP) classifier that tells spam messages from legitimate ones (ham), compare two classifiers with accuracy, precision, recall, F1 and the confusion matrix, and explain why recall matters for spam detection.

## Dataset
`SMSSpamCollection` (UCI / Kaggle *SMS Spam Collection*): 5,572 English text messages, 5,156 after cleaning.

| Column | Meaning |
|---|---|
| label | `ham` (normal message) or `spam` |
| message | The text of the SMS |

The file is tab-separated and has no header row.

## Approach
1. **Class distribution:** 4,825 ham (86.6%) and 747 spam (13.4%), so the data is imbalanced and accuracy alone is misleading
2. **Duplicates:** removed 403 duplicated rows (309 ham, 94 spam) before the split, so the same message cannot be in both train and test (5,169 left)
3. **Text preprocessing:** lowercase, remove punctuation, remove stop words, Porter stemming; 13 messages that became empty were dropped (5,156 left)
4. **Train/test split:** 80/20 and stratified (4,124 and 1,032 messages, 12.7% spam in both)
5. **TF-IDF features:** vocabulary learned from the training set only (2,685 words), with an explanation of TF and IDF in the notebook
6. **Models:** Multinomial Naive Bayes, Logistic Regression and Logistic Regression with `class_weight="balanced"` (to answer the class imbalance)
7. **Evaluation:** accuracy, precision, recall, F1 and confusion matrix on the test set, plus 5-fold cross-validation to check the result is stable
8. **Discussion:** why recall is important for spam detection, and a look at the spam that gets through

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.969 | 0.981 | 0.771 | 0.863 |
| Logistic Regression (balanced) | 0.980 | 0.910 | 0.931 | 0.921 |
| Multinomial Naive Bayes | 0.979 | 1.000 | 0.832 | 0.908 |

5-fold cross-validation (mean ± standard deviation):

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Logistic Regression | 0.983 ± 0.016 | 0.741 ± 0.041 | 0.845 ± 0.032 |
| Logistic Regression (balanced) | 0.918 ± 0.022 | 0.911 ± 0.018 | 0.915 ± 0.017 |
| Multinomial Naive Bayes | 0.993 ± 0.007 | 0.805 ± 0.027 | 0.889 ± 0.015 |

![Confusion matrices](confusion_matrices.png)

## Key findings
- **The class imbalance was handled** with a stratified split, metrics that fit imbalanced data (precision, recall, F1) and `class_weight="balanced"`. The last step raised the recall of Logistic Regression from 0.771 to 0.931 (spam that got through: 30 to 9).
- **Balanced Logistic Regression is the best model by F1** (0.921 on the test set, 0.915 in cross-validation). The price is 12 normal messages wrongly flagged as spam.
- **Multinomial Naive Bayes is the safest choice** if a blocked normal message is the worse mistake: it flagged none of the 901 normal messages (precision 1.00) but let 22 of the 131 spam messages through.
- **Accuracy is misleading:** 86.6% of the messages are ham, so a model that always says "ham" would already score about 0.87 and catch no spam.
- **Recall is important** because spam that reaches the inbox means the filter fails, and scam or premium-rate messages can cost people money. But raising recall costs precision, so both must be balanced (F1).
- **The missed spam** in the examples I checked is mostly adult chat and ringtone offers written in a personal style, with few of the usual spam words such as `free`, `claim` or `prize`.
- **Spam uses offer and action words** (`free`, `txt`, `claim`, `prize`, `cash`, `www`); ham uses everyday conversation words (`come`, `ok`, `love`, `good`).

![Class distribution](class_distribution.png)

![Top 15 words in spam and ham](top_words.png)

## What I learned
- With imbalanced classes, accuracy hides the real problem. Precision, recall, F1 and the confusion matrix show how many spam messages get through and how many normal messages are blocked.
- Duplicates must be removed before the train/test split, otherwise the same message can be in both sets and the score looks better than it is.
- TF-IDF must be fitted on the training set only and then applied to the test set, otherwise information leaks from the test set.
- The data was small, so one 80/20 split can be lucky. Cross-validation gave a slightly lower and more honest F1 for Naive Bayes (0.889 instead of 0.908).
- Handling imbalance is a trade-off: giving spam more weight caught many more spam messages but also blocked some normal ones.
- Looking at the messages the model gets wrong gives ideas for improving it.

## Limitations
- Small and old dataset (about 5,000 English SMS messages), so the model may not work well on modern spam, emails or other languages.
- Only 653 spam messages; the test set has 131, so one message changes the recall by almost 1%.
- No hyperparameter tuning was done (default settings, except the class weight), to keep the comparison simple.
- Replacing apostrophes with spaces leaves tokens such as `don` and `t`, and stemming sometimes creates non-words.
- The bonus WordCloud was replaced by bar charts of the most frequent words.

## Files
- `SpamDetection.ipynb`: the full notebook
- `SMSSpamCollection`: the dataset
- `class_distribution.png`, `confusion_matrices.png`, `top_words.png`: charts used in this README

## How to run
```bash
pip install numpy pandas matplotlib seaborn scikit-learn nltk jupyter
jupyter notebook SpamDetection.ipynb
```
Keep the `SMSSpamCollection` file in the same folder as the notebook. The notebook needs no NLTK download.

## Source
SMS Spam Collection Dataset (UCI Machine Learning Repository / Kaggle).
