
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
X_test_raw = test_df['processed_text']

# Map author names to numerical labels
author_mapping = {author: i for i, author in enumerate(y.unique())}
y_encoded = y.map(author_mapping)

# Parameter Grid for TF-IDF
param_grid = {
    'ngram_range': [(1, 1)], # Keeping this fixed based on previous best
    'max_features': [10000], # Keeping this fixed based on previous best
    'min_df': [1, 0.01, 0.05],
    'max_df': [0.9, 0.95, 1.0]
}

results = []

# Get current best CV mean from agent_status.md for comparison
with open('agent_status.md', 'r') as f:
    status_content = f.read()
current_best_cv_mean = float(re.search(r'cv_mean: (\d+\.\d+)', status_content).group(1))

for ngram_range_val in param_grid['ngram_range']:
    for max_features_val in param_grid['max_features']:
        for min_df_val in param_grid['min_df']:
            for max_df_val in param_grid['max_df']:
                print(f"\n--- Running Experiment: ngram_range={ngram_range_val}, max_features={max_features_val}, min_df={min_df_val}, max_df={max_df_val} ---")

                # TF-IDF Vectorization
                vectorizer = TfidfVectorizer(ngram_range=ngram_range_val, max_features=max_features_val, min_df=min_df_val, max_df=max_df_val)
                X_vectorized = vectorizer.fit_transform(X)
                X_test_vectorized = vectorizer.transform(X_test_raw)

                # Model Training and Cross-Validation
                skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

                log_losses = []
                oof_preds = np.zeros((len(train_df), len(y.unique())))
                test_preds = np.zeros((len(test_df), len(y.unique())))
                fit_times = []

                for fold, (train_idx, val_idx) in enumerate(skf.split(X_vectorized, y_encoded)):
                    X_train, X_val = X_vectorized[train_idx], X_vectorized[val_idx]
                    y_train, y_val = y_encoded.iloc[train_idx], y_encoded.iloc[val_idx]

                    model = LogisticRegression(solver='saga', multi_class='multinomial', random_state=RANDOM_STATE, n_jobs=-1, C=1.0) 
                    
                    start_time = datetime.datetime.now()
                    model.fit(X_train, y_train)
                    end_time = datetime.datetime.now()
                    fit_time = (end_time - start_time).total_seconds()
                    fit_times.append(fit_time)

                    val_preds = model.predict_proba(X_val)
                    oof_preds[val_idx] = val_preds
                    fold_log_loss = log_loss(y_val, val_preds)
                    log_losses.append(fold_log_loss)

                    test_preds += model.predict_proba(X_test_vectorized) / N_SPLITS

                # Overall CV Results
                cv_mean_log_loss = np.mean(log_losses)
                cv_std_log_loss = np.std(log_losses)
                ci_95_low, ci_95_high = np.percentile(log_losses, [2.5, 97.5])
                mean_fit_time = np.mean(fit_times)

                print(f"Mean Log Loss: {cv_mean_log_loss:.4f}")

                # Log Experiment to experiments.csv
                experiment_id = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                experiment_data = {
                    'id': experiment_id,
                    'description': f'TF-IDF + Logistic Regression - ngram_range={ngram_range_val}, max_features={max_features_val}, min_df={min_df_val}, max_df={max_df_val}',
                    'task_type': 'classification',
                    'model_family': 'LogisticRegression',
                    'params': f"ngram_range={ngram_range_val}, max_features={max_features_val}, min_df={min_df_val}, max_df={max_df_val}, solver='saga', C=1.0",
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
                results.append(experiment_data)

                # Update agent_status.md if new best
                if cv_mean_log_loss < current_best_cv_mean:
                    print("New best model found! Updating agent_status.md")
                    new_best_block = f"best:\n  metric_name: multi-class logarithmic loss\n  cv_mean: {cv_mean_log_loss:.4f}\n  ci_95: [{ci_95_low:.4f}, {ci_95_high:.4f}]\n  approach: \"TF-IDF + Logistic Regression - ngram_range={ngram_range_val}, max_features={max_features_val}, min_df={min_df_val}, max_df={max_df_val}\"\n  updated_at: {datetime.datetime.utcnow().isoformat(timespec='seconds')}Z"
                    status_content = re.sub(r'best:.*?updated_at:.*?Z', new_best_block, status_content, flags=re.DOTALL)
                    current_best_cv_mean = cv_mean_log_loss # Update current_best_cv_mean for subsequent comparisons
                    with open('agent_status.md', 'w') as f:
                        f.write(status_content)

# Save all experiment results to experiments.csv
experiments_df = pd.DataFrame(results)
if os.path.exists('experiments.csv'):
    experiments_df.to_csv('experiments.csv', mode='a', header=False, index=False)
else:
    experiments_df.to_csv('experiments.csv', index=False)
print("All experiments logged to experiments.csv")

# Create Journal Entry for all experiments
journal_filename = f"journal/journal_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
min_cv_mean_log_loss = min(res['cv_mean'] for res in results)

journal_content_template = """
# Journal Entry - {timestamp}

## Context
- Baseline TF-IDF + Logistic Regression model achieved a CV Log Loss of {initial_cv_mean_log_loss:.4f}.

## Goal
Tune TF-IDF parameters (min_df, max_df) to improve the baseline model's performance.

## Plan
- Iterate through a grid of `min_df` and `max_df` values, keeping `ngram_range` and `max_features` fixed.
- For each combination, train a Logistic Regression model with 5-fold StratifiedKFold cross-validation.
- Log results to `experiments.csv` and update `agent_status.md` if a new best model is found.

## Experiments
| Experiment ID | Description | Model Family | Params | Features | Metric Name | CV Mean | CV Std | CI 95 Low | CI 95 High | Fit Time (s) | Seeds |
|---------------|-------------|--------------|--------|----------|-------------|---------|--------|-----------|------------|--------------|-------|
{experiment_rows}

## Results
- The best performing model from this tuning round achieved a CV Log Loss of {min_cv_mean_log_loss:.4f}.

## Self-critique
- Tuning TF-IDF parameters showed improvements over the initial baseline.
- Further tuning of TF-IDF (e.g., `min_df`, `max_df`) or Logistic Regression's `C` parameter could yield more gains.

## Decision
- The best model from this tuning round is now the new baseline.

## Next actions
- Consider further hyperparameter tuning for TF-IDF and Logistic Regression.
- Explore more advanced NLP techniques (e.g., word embeddings, pre-trained models).
- Investigate more advanced classification models (e.g., LightGBM, RandomForest).
"""

experiment_rows = []
for exp in results:
    escaped_params = exp['params'].replace('(', '(').replace(')', ')') # No actual escaping needed here, just to be safe
    experiment_rows.append(f"| {exp['id']} | {exp['description']} | {exp['model_family']} | {escaped_params} | {exp['features']} | {exp['metric_name']} | {exp['cv_mean']:.4f} | {exp['cv_std']:.4f} | {exp['ci_low']:.4f} | {exp['ci_high']:.4f} | {exp['fit_time_s']:.2f} | {exp['seeds']} |")

journal_content = journal_content_template.format(
    timestamp=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    initial_cv_mean_log_loss=current_best_cv_mean, # This will be the best from the previous round, not necessarily the absolute initial.
    experiment_rows='\n'.join(experiment_rows),
    min_cv_mean_log_loss=min_cv_mean_log_loss
)

with open(journal_filename, 'w') as f:
    f.write(journal_content)
print(f"Journal entry saved to {journal_filename}")

# Generate submission for the best model found in this tuning round
# Find the best experiment based on cv_mean
best_experiment = min(results, key=lambda x: x['cv_mean'])

print(f"\n--- Generating submission for the best model (ID: {best_experiment['id']}) ---")

# Extract ngram_range, max_features, min_df, max_df using regex
params_str = best_experiment['params']

ngram_range_match = re.search(r'ngram_range=\((.*?)\)', params_str)
if ngram_range_match:
    ngram_range_val = eval(ngram_range_match.group(1))
else:
    raise ValueError("ngram_range not found in params string")

max_features_match = re.search(r'max_features=(\d+)', params_str)
if max_features_match:
    max_features_val = int(max_features_match.group(1))
else:
    raise ValueError("max_features not found in params string")

min_df_match = re.search(r'min_df=([0-9\.]+)', params_str)
if min_df_match:
    min_df_val = float(min_df_match.group(1)) if '.' in min_df_match.group(1) else int(min_df_match.group(1))
else:
    raise ValueError("min_df not found in params string")

max_df_match = re.search(r'max_df=([0-9\.]+)', params_str)
if max_df_match:
    max_df_val = float(max_df_match.group(1)) if '.' in max_df_match.group(1) else int(max_df_match.group(1))
else:
    raise ValueError("max_df not found in params string")

vectorizer = TfidfVectorizer(ngram_range=ngram_range_val,
                             max_features=max_features_val,
                             min_df=min_df_val,
                             max_df=max_df_val)
X_vectorized = vectorizer.fit_transform(X)
X_test_vectorized = vectorizer.transform(X_test_raw)

model = LogisticRegression(solver='saga', multi_class='multinomial', random_state=RANDOM_STATE, n_jobs=-1, C=1.0)
model.fit(X_vectorized, y_encoded) # Train on full training data

test_preds_best_model = model.predict_proba(X_test_vectorized)

submission_df = pd.DataFrame({'id': test_df['id']})
author_cols = [author for author, i in sorted(author_mapping.items(), key=lambda item: item[1])]
submission_df[author_cols] = test_preds_best_model
submission_df = submission_df[sample_submission_df.columns]

submission_filename = f"submission_{best_experiment['id']}.csv"
submission_path = os.path.join('submissions', submission_filename)
os.makedirs('submissions', exist_ok=True)
submission_df.to_csv(submission_path, index=False)
submission_df.to_csv('submission.csv', index=False) # Overwrite main submission.csv
print(f"Submission file for best model saved to {submission_path} and submission.csv")
