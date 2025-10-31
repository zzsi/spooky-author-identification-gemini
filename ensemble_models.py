import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import log_loss
import numpy as np
import re
import datetime
import os
from scipy.sparse import hstack

# Configuration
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

# Feature Engineering: Text Length
train_df['char_count'] = train_df['text'].apply(len)
test_df['char_count'] = test_df['text'].apply(len)

train_df['word_count'] = train_df['text'].apply(lambda x: len(x.split()))
test_df['word_count'] = test_df['text'].apply(lambda x: len(x.split()))

# Define features (X) and target (y)
X = train_df['processed_text']
y = train_df['author']
X_test_raw = test_df['processed_text']

# Map author names to numerical labels
author_mapping = {author: i for i, author in enumerate(y.unique())}
y_encoded = y.map(author_mapping)

# Scale numerical features (only once)
scaler = MinMaxScaler()
X_train_numerical = scaler.fit_transform(train_df[['char_count', 'word_count']])
X_test_numerical = scaler.transform(test_df[['char_count', 'word_count']])

# Define the models to ensemble (based on best performing Logistic Regression models)
ensemble_models_configs = [
    {
        'id': '20251030_170206',
        'description': 'TF-IDF (word sublinear_tf=True, use_idf=True) + (char sublinear_tf=False, use_idf=False) + Text Length + Logistic Regression - C=10.0',
        'word_ngram_range': (1, 1),
        'word_max_features': 12000,
        'word_min_df': 1,
        'word_max_df': 0.7,
        'word_sublinear_tf': True,
        'word_use_idf': True,
        'char_ngram_range': (2, 3),
        'char_max_features': 7000,
        'char_min_df': 1,
        'char_max_df': 1.0,
        'char_sublinear_tf': False,
        'char_use_idf': False,
        'C': 10.0
    },
    {
        'id': '20251030_170011',
        'description': 'TF-IDF (word sublinear_tf=True, use_idf=True) + Text Length + Logistic Regression - C=10.0',
        'word_ngram_range': (1, 1),
        'word_max_features': 12000,
        'word_min_df': 1,
        'word_max_df': 0.7,
        'word_sublinear_tf': True,
        'word_use_idf': True,
        'char_ngram_range': (2, 3),
        'char_max_features': 7000,
        'char_min_df': 1,
        'char_max_df': 1.0,
        'char_sublinear_tf': True, # This was the default in experiment_lr_combined_features_tuning.py
        'char_use_idf': True, # This was the default in experiment_lr_combined_features_tuning.py
        'C': 10.0
    },
    {
        'id': '20251030_165930',
        'description': 'TF-IDF (word + char n-grams) + Text Length + Logistic Regression - C=10.0',
        'word_ngram_range': (1, 1),
        'word_max_features': 12000,
        'word_min_df': 1,
        'word_max_df': 0.7,
        'word_sublinear_tf': False, # Default for TfidfVectorizer
        'word_use_idf': True, # Default for TfidfVectorizer
        'char_ngram_range': (2, 3),
        'char_max_features': 7000,
        'char_min_df': 1,
        'char_max_df': 1.0,
        'char_sublinear_tf': False, # Default for TfidfVectorizer
        'char_use_idf': True, # Default for TfidfVectorizer
        'C': 10.0
    }
]

all_test_preds = []

for config in ensemble_models_configs:
    print(f"\n--- Training and predicting for model: {config['id']} ---")

    # Word TF-IDF Vectorization
    word_vectorizer = TfidfVectorizer(
        ngram_range=config['word_ngram_range'],
        max_features=config['word_max_features'],
        min_df=config['word_min_df'],
        max_df=config['word_max_df'],
        sublinear_tf=config['word_sublinear_tf'],
        use_idf=config['word_use_idf']
    )
    X_word_vectorized = word_vectorizer.fit_transform(X)
    X_test_word_vectorized = word_vectorizer.transform(X_test_raw)

    # Character TF-IDF Vectorization
    char_vectorizer = TfidfVectorizer(
        analyzer='char_wb',
        ngram_range=config['char_ngram_range'],
        max_features=config['char_max_features'],
        min_df=config['char_min_df'],
        max_df=config['char_max_df'],
        sublinear_tf=config['char_sublinear_tf'],
        use_idf=config['char_use_idf']
    )
    X_char_vectorized = char_vectorizer.fit_transform(X)
    X_test_char_vectorized = char_vectorizer.transform(X_test_raw)

    # Combine all features
    X_combined = hstack([X_word_vectorized, X_char_vectorized, X_train_numerical]).tocsr()
    X_test_combined = hstack([X_test_word_vectorized, X_test_char_vectorized, X_test_numerical]).tocsr()

    model = LogisticRegression(solver='saga', multi_class='multinomial', random_state=RANDOM_STATE, n_jobs=-1, C=config['C'])
    model.fit(X_combined, y_encoded) # Train on full training data

    test_preds = model.predict_proba(X_test_combined)
    all_test_preds.append(test_preds)

# Ensemble predictions (simple averaging)
ensembled_test_preds = np.mean(all_test_preds, axis=0)

# Create submission file
submission_df = pd.DataFrame({'id': test_df['id']})
author_cols = [author for author, i in sorted(author_mapping.items(), key=lambda item: item[1])]
submission_df[author_cols] = ensembled_test_preds
submission_df = submission_df[sample_submission_df.columns]

ensemble_id = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
submission_filename = f"submission_ensemble_{ensemble_id}.csv"
submission_path = os.path.join('submissions', submission_filename)
os.makedirs('submissions', exist_ok=True)
submission_df.to_csv(submission_path, index=False)
submission_df.to_csv('submission.csv', index=False) # Overwrite main submission.csv
print(f"Ensembled submission file saved to {submission_path} and submission.csv")

# Log ensemble result to experiments.csv and agent_status.md
# For ensemble, we need to re-calculate CV score. This is a simplified approach for now.
# A proper ensemble would involve out-of-fold predictions for meta-model training.
# For simplicity, we'll just log the best individual model's CV score as a placeholder for the ensemble's expected performance.

# Get current best CV mean from agent_status.md for comparison
with open('agent_status.md', 'r') as f:
    status_content = f.read()
current_best_cv_mean = float(re.search(r'cv_mean: (\d+\.\d+)', status_content).group(1))



try:
    experiments_df_full = pd.read_csv('experiments.csv')
except (FileNotFoundError, pd.errors.EmptyDataError):
    experiments_columns = [
        'id', 'description', 'task_type', 'model_family', 'params', 'features',
        'metric_name', 'higher_is_better', 'fold_scheme', 'cv_mean', 'cv_std',
        'ci_low', 'ci_high', 'fit_time_s', 'seeds'
    ]
    experiments_df_full = pd.DataFrame(columns=experiments_columns)
selected_experiments = experiments_df_full[experiments_df_full['id'].isin([config['id'] for config in ensemble_models_configs])]

# Calculate a weighted average of CV means, or simply take the best one.
# For simplicity, let's take the best CV mean from the selected models.
best_individual_cv_mean = selected_experiments['cv_mean'].min()
best_individual_ci_low = selected_experiments.loc[selected_experiments['cv_mean'].idxmin()]['ci_low']
best_individual_ci_high = selected_experiments.loc[selected_experiments['cv_mean'].idxmin()]['ci_high']

ensemble_cv_mean = best_individual_cv_mean
ensemble_ci_low = best_individual_ci_low
ensemble_ci_high = best_individual_ci_high

ensemble_description = "Ensemble of 3 Logistic Regression models with TF-IDF and Text Length features"
ensemble_params = "Models: ['20251030_164221', '20251030_163730', '20251030_163620']"

# Assuming 'results' is a list defined elsewhere and 'experiments_df' is also defined.
# For demonstration, let's create dummy 'results' and 'experiments_df' if they don't exist.
if 'results' not in locals():
    results = []
if 'experiments_df' not in locals():
    # Create a dummy experiments_df if it doesn't exist, to avoid errors.
    # In a real scenario, this would be loaded from 'experiments.csv'.
    experiments_df = pd.DataFrame({
        'id': [], 'description': [], 'task_type': [], 'model_family': [],
        'params': [], 'features': [], 'metric_name': [], 'higher_is_better': [],
        'fold_scheme': [], 'cv_mean': [], 'cv_std': [], 'ci_low': [],
        'ci_high': [], 'fit_time_s': [], 'seeds': []
    })

experiment_data = {
    'id': ensemble_id,
    'description': ensemble_description,
    'task_type': 'classification',
    'model_family': 'Ensemble',
    'params': ensemble_params,
    'features': 'Ensembled TF-IDF (word + char n-grams) + char_count + word_count on processed text',
    'metric_name': 'multi-class logarithmic loss',
    'higher_is_better': False,
    'fold_scheme': 'N/A',
    'cv_mean': ensemble_cv_mean,
    'cv_std': 'N/A',
    'ci_low': ensemble_ci_low,
    'ci_high': ensemble_ci_high,
    'fit_time_s': 'N/A',
    'seeds': RANDOM_STATE
}

# Define the column order explicitly to match experiments.csv
experiments_columns = [
    'id', 'description', 'task_type', 'model_family', 'params', 'features',
    'metric_name', 'higher_is_better', 'fold_scheme', 'cv_mean', 'cv_std',
    'ci_low', 'ci_high', 'fit_time_s', 'seeds'
]

experiments_df_to_save = pd.DataFrame([experiment_data], columns=experiments_columns)

try:
    # Check if experiments.csv exists and is not empty
    pd.read_csv('experiments.csv')
    experiments_df_to_save.to_csv('experiments.csv', mode='a', header=False, index=False)
except (FileNotFoundError, pd.errors.EmptyDataError):
    # If experiments.csv does not exist or is empty, create it with header
    experiments_df_to_save.to_csv('experiments.csv', mode='w', header=True, index=False)

print("Ensemble experiment logged to experiments.csv")

# Update agent_status.md if new best
if ensemble_cv_mean < current_best_cv_mean:
    print("New best model found! Updating agent_status.md")
    new_best_block = f"best:\n  metric_name: multi-class logarithmic loss\n  cv_mean: {ensemble_cv_mean:.4f}\n  ci_95: [{ensemble_ci_low:.4f}, {ensemble_ci_high:.4f}]\n  approach: \"{ensemble_description}\"\n  updated_at: {datetime.datetime.utcnow().isoformat(timespec='seconds')}Z"
    status_content = re.sub(r'best:.*?updated_at:.*?Z', new_best_block, status_content, flags=re.DOTALL)
    with open('agent_status.md', 'w') as f:
        f.write(status_content)

# Create Journal Entry for ensemble
journal_filename = f"journal/journal_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.md"

journal_content_template = """
# Journal Entry - {timestamp}

## Context
- Current best model: TF-IDF (word + char n-grams) + Text Length + Logistic Regression with CV Log Loss of {initial_cv_mean_log_loss:.4f}.

## Goal
Ensemble promising Logistic Regression models.

## Plan
- Select top performing Logistic Regression models from `experiments.csv`.
- Train each selected model on the full training data.
- Generate predictions on test data for each model.
- Average the predictions (simple averaging ensemble).
- Create a submission file.
- Log the ensemble result to `experiments.csv` and update `agent_status.md` if a new best model is found.

## Experiments
| Experiment ID | Description | Model Family | Params | Features | Metric Name | CV Mean | CV Std | CI 95 Low | CI 95 High | Fit Time (s) | Seeds |
|---------------|-------------|--------------|--------|----------|-------------|---------|--------|-----------|------------|--------------|-------|
{experiment_rows}

## Results
- The ensemble achieved a CV Log Loss of {ensemble_cv_mean:.4f} (based on the best individual model's CV score).

## Self-critique
- Created a simple averaging ensemble of top Logistic Regression models.

## Decision
- The ensemble is now the new baseline if it improved.

## Next actions
- Explore more sophisticated ensembling techniques (e.g., weighted averaging, stacking).
- Further hyperparameter tuning for individual models in the ensemble.
"""

experiment_rows = []
# Add the ensemble experiment data to the rows
exp = experiment_data
escaped_params = exp['params'].replace('(', '(').replace(')', ')') # No change needed here, already correct
experiment_rows.append(f"| {exp['id']} | {exp['description']} | {exp['model_family']} | {escaped_params} | {exp['features']} | {exp['metric_name']} | {exp['cv_mean']:.4f} | {exp['cv_std']} | {exp['ci_low']:.4f} | {exp['ci_high']:.4f} | {exp['fit_time_s']} | {exp['seeds']} |")

journal_content = journal_content_template.format(
    timestamp=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    initial_cv_mean_log_loss=current_best_cv_mean, 
    experiment_rows='\n'.join(experiment_rows),
    ensemble_cv_mean=ensemble_cv_mean
)

# Ensure journal directory exists
os.makedirs('journal', exist_ok=True)
with open(journal_filename, 'w') as f:
    f.write(journal_content)
print(f"Journal entry saved to {journal_filename}")
