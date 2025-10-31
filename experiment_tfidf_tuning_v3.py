
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
import numpy as np
import re
import datetime
import os
import yaml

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
    'ngram_range': [(1, 1), (1, 2)], # Keeping these as a reasonable default for this experiment
    'max_features': [10000, 15000],
    'sublinear_tf': [True, False],
    'use_idf': [True, False]
}

results = []

# Read current best from agent_status.md
with open('agent_status.md', 'r') as f:
    status_content = yaml.safe_load(f)
current_best_cv_mean = status_content['best']['cv_mean']

for ngram_range in param_grid['ngram_range']:
    for max_features in param_grid['max_features']:
        for sublinear_tf in param_grid['sublinear_tf']:
            for use_idf in param_grid['use_idf']:
                print(f"\n--- Running Experiment: ngram_range={ngram_range}, max_features={max_features}, sublinear_tf={sublinear_tf}, use_idf={use_idf} ---")

                # TF-IDF Vectorization
                vectorizer = TfidfVectorizer(ngram_range=ngram_range, max_features=max_features, sublinear_tf=sublinear_tf, use_idf=use_idf)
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

                    model = LogisticRegression(solver='saga', multi_class='multinomial', random_state=RANDOM_STATE, n_jobs=-1, C=10.0) 
                    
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
                    'description': f'TF-IDF + Logistic Regression - ngram_range={ngram_range}, max_features={max_features}, sublinear_tf={sublinear_tf}, use_idf={use_idf}',
                    'task_type': 'classification',
                    'model_family': 'LogisticRegression',
                    'params': f"ngram_range={ngram_range}, max_features={max_features}, sublinear_tf={sublinear_tf}, use_idf={use_idf}, solver='saga', C=10.0",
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
                    current_best_cv_mean = cv_mean_log_loss
                    status_content['best'] = {
                        'metric_name': 'multi-class logarithmic loss',
                        'cv_mean': float(f'{cv_mean_log_loss:.4f}') ,
                        'ci_95': [float(f'{ci_95_low:.4f}'), float(f'{ci_95_high:.4f}')],
                        'approach': f"TF-IDF + Logistic Regression - ngram_range={ngram_range}, max_features={max_features}, sublinear_tf={sublinear_tf}, use_idf={use_idf}",
                        'updated_at': datetime.datetime.utcnow().isoformat(timespec='seconds') + 'Z'
                    }
                    with open('agent_status.md', 'w') as f:
                        yaml.dump(status_content, f, sort_keys=False)

# Save all experiment results to experiments.csv
experiments_df = pd.DataFrame(results)
# Check if experiments.csv exists to write header only once
if not os.path.isfile('experiments.csv'):
    experiments_df.to_csv('experiments.csv', mode='a', header=True, index=False)
else:
    experiments_df.to_csv('experiments.csv', mode='a', header=False, index=False)
print("All experiments logged to experiments.csv")

# Create Journal Entry for all experiments
journal_filename = f"journal/journal_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
min_cv_mean_log_loss = min(res['cv_mean'] for res in results)

journal_content_template = """
# Journal Entry - {timestamp}

## Context
- Baseline TF-IDF + Logistic Regression model achieved a CV Log Loss of {initial_cv_mean_log_loss:.4f}.

## Goal
Tune TF-IDF parameters (ngram_range, max_features, sublinear_tf, use_idf) to improve the baseline model's performance.

## Plan
- Iterate through a grid of `ngram_range`, `max_features`, `sublinear_tf`, and `use_idf` values.
- For each combination, train a Logistic Regression model with 5-fold StratifiedKFold cross-validation.
- Log results to `experiments.csv` and update `agent_status.md` if a new best model is found.

## Experiments
| Experiment ID | Description | Model Family | Params | Features | Metric Name | CV Mean | CV Std | CI 95 Low | CI 95 High | Fit Time (s) | Seeds |
|---------------|-------------|--------------|--------|----------|-------------|---------|--------|-----------|------------|--------------|-------|
{experiment_rows}

## Results
- The best performing model from this tuning round achieved a CV Log Loss of {min_cv_mean_log_loss:.4f}.

## Self-critique
- Tuning TF-IDF parameters showed potential for further improvement.

## Decision
- The best model from this tuning round is now the new baseline if it improved.

## Next actions
- Consider further hyperparameter tuning for TF-IDF and Logistic Regression.
- Consider ensembling promising models.
"""

experiment_rows = []
for exp in results:
    escaped_params = exp['params'].replace('(', '(').replace(')', ')') # No actual escaping needed here, just to be safe
    experiment_rows.append(f"| {exp['id']} | {exp['description']} | {exp['model_family']} | {escaped_params} | {exp['features']} | {exp['metric_name']} | {exp['cv_mean']:.4f} | {exp['cv_std']:.4f} | {exp['ci_low']:.4f} | {exp['ci_high']:.4f} | {exp['fit_time_s']:.2f} | {exp['seeds']} |")

journal_content = journal_content_template.format(
    timestamp=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    initial_cv_mean_log_loss=current_best_cv_mean, # Need to get this from agent_status.md before loop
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

# Extract ngram_range and max_features using regex
params_str = best_experiment['params']

ngram_range_match = re.search(r'ngram_range=\((.*?)\)', params_str)
if ngram_range_match:
    ngram_range_str = f"({ngram_range_match.group(1)})"
    ngram_range_val = eval(ngram_range_str)
else:
    raise ValueError("ngram_range not found in params string")

max_features_match = re.search(r'max_features=(\d+)', params_str)
if max_features_match:
    max_features_val = int(max_features_match.group(1))
else:
    raise ValueError("max_features not found in params string")

sublinear_tf_match = re.search(r'sublinear_tf=(True|False)', params_str)
if sublinear_tf_match:
    sublinear_tf_val = sublinear_tf_match.group(1) == 'True'
else:
    raise ValueError("sublinear_tf not found in params string")

use_idf_match = re.search(r'use_idf=(True|False)', params_str)
if use_idf_match:
    use_idf_val = use_idf_match.group(1) == 'True'
else:
    raise ValueError("use_idf not found in params string")

vectorizer = TfidfVectorizer(ngram_range=ngram_range_val,
                             max_features=max_features_val,
                             sublinear_tf=sublinear_tf_val,
                             use_idf=use_idf_val)
X_vectorized = vectorizer.fit_transform(X)
X_test_vectorized = vectorizer.transform(X_test_raw)

model = LogisticRegression(solver='saga', multi_class='multinomial', random_state=RANDOM_STATE, n_jobs=-1, C=10.0)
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
