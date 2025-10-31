
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
import numpy as np
import re
import datetime
import os

# Configuration
N_SPLITS = 5
RANDOM_STATE = 42

# Load Data
try:
    train_df = pd.read_csv('./data/train.csv')
    test_df = pd.read_csv('./data/test.csv')
    sample_submission_df = pd.read_csv('./data/sample_submission.csv')
except FileNotFoundError as e:
    print(f"Error loading data: {e}. Make sure train.csv, test.csv, and sample_submission.csv are in the ./data directory.")
    exit()

# Preprocessing Function
def preprocess_text(text):
    text = text.lower()  # Lowercasing
    text = re.sub(r'[^a-z\s]', '', text)  # Remove punctuation and numbers
    return text

train_df['processed_text'] = train_df['text'].apply(preprocess_text)
test_df['processed_text'] = test_df['text'].apply(preprocess_text)

# Define features (X) and target (y)
X = train_df['processed_text']
y = train_df['author']
X_test = test_df['processed_text']

# Map author names to numerical labels
author_mapping = {author: i for i, author in enumerate(y.unique())}
y_encoded = y.map(author_mapping)

# TF-IDF Vectorization
# Using ngram_range (1,2) to capture single words and bigrams
# max_features to limit the vocabulary size
vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=10000)
X_vectorized = vectorizer.fit_transform(X)
X_test_vectorized = vectorizer.transform(X_test)

# Model Training and Cross-Validation
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

log_losses = []
oof_preds = np.zeros((len(train_df), len(y.unique())))
test_preds = np.zeros((len(test_df), len(y.unique())))
fit_times = []

for fold, (train_idx, val_idx) in enumerate(skf.split(X_vectorized, y_encoded)):
    print(f"\n--- Fold {fold+1}/{N_SPLITS} ---")
    X_train, X_val = X_vectorized[train_idx], X_vectorized[val_idx]
    y_train, y_val = y_encoded.iloc[train_idx], y_encoded.iloc[val_idx]

    model = LogisticRegression(solver='saga', multi_class='multinomial', random_state=RANDOM_STATE, n_jobs=-1, C=1.0) 
    
    start_time = datetime.datetime.now()
    model.fit(X_train, y_train)
    end_time = datetime.datetime.now()
    fit_time = (end_time - start_time).total_seconds()
    fit_times.append(fit_time)
    print(f"Fold {fold+1} fit time: {fit_time:.2f} seconds")

    val_preds = model.predict_proba(X_val)
    oof_preds[val_idx] = val_preds
    fold_log_loss = log_loss(y_val, val_preds)
    log_losses.append(fold_log_loss)
    print(f"Fold {fold+1} Log Loss: {fold_log_loss:.4f}")

    test_preds += model.predict_proba(X_test_vectorized) / N_SPLITS

# Overall CV Results
cv_mean_log_loss = np.mean(log_losses)
cv_std_log_loss = np.std(log_losses)
ci_95_low, ci_95_high = np.percentile(log_losses, [2.5, 97.5])
mean_fit_time = np.mean(fit_times)

print(f"\n--- Overall CV Results ---")
print(f"Mean Log Loss: {cv_mean_log_loss:.4f}")
print(f"Std Log Loss: {cv_std_log_loss:.4f}")
print(f"95% CI Log Loss: [{ci_95_low:.4f}, {ci_95_high:.4f}]")
print(f"Mean Fit Time: {mean_fit_time:.2f} seconds")

# Create Submission File
submission_df = pd.DataFrame({'id': test_df['id']})
# Inverse map numerical labels back to author names for submission columns
author_cols = [author for author, i in sorted(author_mapping.items(), key=lambda item: item[1])]
submission_df[author_cols] = test_preds

# Ensure the order of columns matches sample_submission.csv
submission_df = submission_df[sample_submission_df.columns]

# Save submission
submission_filename = f"submission_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
submission_path = os.path.join('submissions', submission_filename)
os.makedirs('submissions', exist_ok=True)
submission_df.to_csv(submission_path, index=False)
submission_df.to_csv('submission.csv', index=False) # Overwrite main submission.csv
print(f"Submission file saved to {submission_path} and submission.csv")

# Log Experiment to experiments.csv
experiment_id = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
experiment_data = {
    'id': experiment_id,
    'description': 'TF-IDF + Logistic Regression Baseline',
    'task_type': 'classification',
    'model_family': 'LogisticRegression',
    'params': "ngram_range=(1,2), max_features=10000, solver='saga', C=1.0",
    'features': 'TF-IDF on processed text',
    'metric_name': 'multi-class logarithmic loss',
    'higher_is_better': False,
    'fold_scheme': f'{N_SPLITS}-fold StratifiedKFold',
    'cv_mean': cv_mean_log_loss,
    'cv_std': cv_std_log_loss,
    'ci_low': ci_95_low,
    'ci_high': ci_95_high,
    'fit_time_s': mean_fit_time,
    'seeds': RANDOM_STATE
}

experiments_df = pd.DataFrame([experiment_data])
experiments_df.to_csv('experiments.csv', mode='a', header=False, index=False)
print("Experiment logged to experiments.csv")

# Update agent_status.md
# Read current agent_status.md
with open('agent_status.md', 'r') as f:
    status_content = f.read()

# Parse current best metric
current_best_cv_mean = float(re.search(r'cv_mean: (\d+\.\d+)', status_content).group(1))

if cv_mean_log_loss < current_best_cv_mean:
    print("New best model found! Updating agent_status.md")
    new_best_block = f"best:\n  metric_name: multi-class logarithmic loss\n  cv_mean: {cv_mean_log_loss:.4f}\n  ci_95: [{ci_95_low:.4f}, {ci_95_high:.4f}]\n  approach: \"TF-IDF + Logistic Regression Baseline\"\n  updated_at: {datetime.datetime.utcnow().isoformat(timespec='seconds')}Z"
    status_content = re.sub(r'best:.*?updated_at:.*?Z', new_best_block, status_content, flags=re.DOTALL)
    status_content = re.sub(r'next_actions:.*?', 'next_actions:\n  - "Analyze baseline model results and plan next experiments"', status_content, flags=re.DOTALL)
else:
    print("Baseline model did not beat previous best. Keeping existing best metric.")
    # Update next actions to reflect no improvement
    status_content = re.sub(r'next_actions:.*?', 'next_actions:\n  - "Analyze baseline model results and plan next experiments"\n  - "Consider alternative TF-IDF parameters or different models"', status_content, flags=re.DOTALL)

with open('agent_status.md', 'w') as f:
    f.write(status_content)
print("agent_status.md updated.")

# Create Journal Entry
journal_filename = f"journal/journal_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
journal_content = f"""
# Journal Entry - {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Context
- Initial run, no previous best model.
- EDA completed, identified class imbalance and text length variations.

## Goal
Establish a TF-IDF + Logistic Regression baseline model and evaluate its performance using multi-class logarithmic loss.

## Plan
- Preprocess text (lowercasing, punctuation removal).
- Apply TF-IDF Vectorization (ngram_range=(1,2), max_features=10000).
- Train Logistic Regression with 5-fold StratifiedKFold cross-validation.
- Evaluate with log loss and generate submission.

## Experiments
| Experiment ID | Description | Model Family | Params | Features | Metric Name | CV Mean | CV Std | CI 95 Low | CI 95 High | Fit Time (s) | Seeds |
|---------------|-------------|--------------|--------|----------|-------------|---------|--------|-----------|------------|--------------|-------|
| {experiment_id} | TF-IDF + Logistic Regression Baseline | LogisticRegression | ngram_range=(1,2), max_features=10000, solver='saga', C=1.0 | TF-IDF on processed text | multi-class logarithmic loss | {cv_mean_log_loss:.4f} | {cv_std_log_loss:.4f} | {ci_95_low:.4f} | {ci_95_high:.4f} | {mean_fit_time:.2f} | {RANDOM_STATE} |

## Results
- Mean CV Log Loss: {cv_mean_log_loss:.4f}
- Standard Deviation of CV Log Loss: {cv_std_log_loss:.4f}
- 95% Confidence Interval for Log Loss: [{ci_95_low:.4f}, {ci_95_high:.4f}]
- Mean Fit Time per fold: {mean_fit_time:.2f} seconds

## Self-critique
- The baseline model provides a solid starting point. The log loss indicates room for improvement.
- The class imbalance might be affecting the model, though StratifiedKFold helps mitigate this during CV.
- The choice of `max_features` and `ngram_range` for TF-IDF could be further optimized.

## Decision
- This model serves as the initial baseline. The submission file has been generated.

## Next actions
- Analyze baseline model results and plan next experiments.
- Consider alternative TF-IDF parameters (e.g., different `ngram_range`, `max_features`, `min_df`, `max_df`).
- Explore other NLP techniques (e.g., word embeddings, pre-trained models).
- Investigate more advanced classification models (e.g., LightGBM, RandomForest).
"""
with open(journal_filename, 'w') as f:
    f.write(journal_content)
print(f"Journal entry saved to {journal_filename}")
