# News_article_classification
News article classification using NLP and machine learning. Implements and compares five classifiers using Bag of Words and TF-IDF features on the 20 Newsgroups and AG News datasets.
# News Article Classification Using Machine Learning

## Overview
This project focuses on classifying news articles into predefined categories using Natural Language Processing (NLP) and machine learning. It uses the 20 Newsgroups and AG News datasets to explore different text representation techniques and compare the performance of multiple classification algorithms.

## Objectives
- Perform text preprocessing and feature extraction.
- Implement and compare five machine learning classifiers.
- Evaluate model performance using standard classification metrics.
- Explore the effectiveness of Bag of Words and TF-IDF representations.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Bag of Words (BoW)
- TF-IDF

## Methodology
1. **Dataset Preparation:** Loaded the 20 Newsgroups and AG News datasets.
2. **Preprocessing:** Cleaned text, tokenized words, removed stop words, and applied lemmatization.
3. **Feature Extraction:** Used Bag of Words and TF-IDF.
4. **Model Development:** Implemented Multinomial Naive Bayes, Logistic Regression, Decision Tree, Random Forest, and Support Vector Machine (SVM).
5. **Hyperparameter Tuning:** Used parameter search to improve model performance.
6. **Evaluation:** Compared models using accuracy, precision, recall, F1-score, and training time.

## Results

Experiments were conducted on two datasets: 20 Newsgroups and AG News. Five machine learning classifiers were evaluated using TF-IDF features. Models were compared using accuracy, precision, recall, macro F1-score, and weighted F1-score.

### 1. 20 Newsgroups

The dataset contains 18,846 documents across 20 categories, with 11,314 training samples and 7,532 testing samples.

| Model | Best Parameters | Accuracy | Precision | Recall | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes | α = 0.095 | 68.51% | 69.01% | 68.51% | 66.63% | 67.86% |
| Logistic Regression | C = 1 | 67.49% | 68.13% | 67.49% | 66.13% | 67.26% |
| Decision Tree | Depth = None, Split = 20 | 43.65% | 44.63% | 43.65% | 42.84% | 43.79% |
| Random Forest | 100 estimators, Split = 10 | 60.38% | 60.01% | 60.38% | 58.23% | 59.59% |
| Linear SVM | C = 0.1 | 68.12% | 68.38% | 68.12% | 66.38% | 67.61% |

### 2. AG News

The dataset contains 127,600 articles across four categories: World, Sports, Business, and Sci/Tech. It uses 120,000 training samples and 7,600 testing samples.

| Model | Best Parameters | Accuracy | Precision | Recall | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes | α = 1.0 | 89.82% | 89.77% | 89.82% | 89.78% | 89.78% |
| Logistic Regression | C = 2.0 | 91.37% | 91.35% | 91.37% | 91.35% | 91.35% |
| Decision Tree | Depth = 100 | 77.54% | 78.37% | 77.54% | 77.52% | 77.52% |
| Random Forest | 3 estimators, Depth = 40, Split = 10 | 72.09% | 74.47% | 72.09% | 72.58% | 72.58% |
| Linear SVM | C = 0.5 | 91.71% | 91.70% | 91.71% | 91.69% | 91.69% |

### Key Observations
- Linear SVM achieved the highest accuracy on AG News at 91.71%.
- Multinomial Naive Bayes achieved the highest accuracy on 20 Newsgroups at 68.51%.
- Logistic Regression and Linear SVM performed better than Decision Tree and Random Forest on AG News.
- Overall, model performance varied across datasets, highlighting the impact of dataset characteristics on classification results.


## How to Run
1. Clone or download this repository.
2. Open the project notebook in Google Colab or Jupyter Notebook.
3. Install the required dependencies.
4. Run the notebook cells in sequence.

## Future Improvements
- Experiment with word embeddings.
- Improve classification performance through feature selection and model optimization.
- Compare traditional machine learning models with deep learning approaches.

## Project Status
Completed as part of an NLP and Machine Learning assignment. Further experiments and comparisons are ongoing.
