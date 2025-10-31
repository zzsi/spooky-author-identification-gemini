## Model Prototype Plan

### Goal
Beat the previous best multi-class logarithmic loss of 0.4299.

### Hypotheses

1.  **Hypothesis 1: Optimized TF-IDF Parameters.**
    -   **Expected Impact:** Medium. Fine-tuning TF-IDF parameters (e.g., `sublinear_tf`, `use_idf`, `ngram_range`, `max_features`, `min_df`, `max_df`) for both word and character n-grams could lead to a better representation of the text data, improving model performance.
    -   **Time Cost:** Low to Medium. Requires running several experiments with different TF-IDF configurations.

2.  **Hypothesis 2: LightGBM with Tuned TF-IDF Features.**
    -   **Expected Impact:** High. LightGBM is a powerful gradient boosting framework known for its speed and accuracy. Using it with well-tuned TF-IDF features could significantly outperform Logistic Regression.
    -   **Time Cost:** Medium. Involves training and tuning a LightGBM model, which can be more computationally intensive than Logistic Regression.

3.  **Hypothesis 3: Ensemble of Logistic Regression and LightGBM.**
    -   **Expected Impact:** High. Combining the strengths of a linear model (Logistic Regression) and a tree-based model (LightGBM) through ensembling (e.g., weighted averaging of probabilities) often leads to more robust and accurate predictions.
    -   **Time Cost:** Medium. Requires training both models and implementing an ensembling strategy.
