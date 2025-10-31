import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.metrics import log_loss
import numpy as np
import datetime
import json
import re
import csv

# Load data
train_df = pd.read_csv("./data/train.csv")
test_df = pd.read_csv("./data/test.csv")

# Prepare data
X = train_df['text']
y = train_df['author']

# Label mapping for consistent log loss calculation
label_mapping = {'EAP': 0, 'HPL': 1, 'MWS': 2}
y_encoded = y.map(label_mapping)

# --- Configuration --- #
N_SPLITS = 5
RANDOM_STATE = 42

# TF-IDF and Model Parameters to tune
param_grid = {
    'word_ngram_range': [(1, 1), (1, 2)],
    'word_max_features': [10000, 15000],
    'word_min_df': [1], # Changed to only 1
    'word_max_df': [0.7, 0.9, 1.0],
    'char_ngram_range': [(2, 3), (2, 4)],
    'char_max_features': [5000, 10000],
    'char_min_df': [1], # Changed to only 1
    'char_max_df': [0.9, 1.0],
    'sublinear_tf': [True, False],
    'use_idf': [True, False],
    'C': [1.0, 10.0]
}

# --- Experiment Loop --- #
results = []

# Fixed parameters for character TF-IDF for initial word tuning, and vice-versa
fixed_char_params = {
    'ngram_range': (2, 3),
    'max_features': 7000,
    'min_df': 1,
    'max_df': 1.0,
    'sublinear_tf': True,
    'use_idf': True
}

fixed_word_params = {
    'ngram_range': (1, 1),
    'max_features': 12000,
    'min_df': 1,
    'max_df': 0.7,
    'sublinear_tf': True,
    'use_idf': True
}

# Helper function to save results
def save_results(experiment_id, description, model_family, params, features, metric_name, higher_is_better, cv_mean, cv_std, ci_low, ci_high, fit_time_s, seeds):
    file_exists = False
    try:
        with open('experiments.csv', 'r') as f:
            file_exists = True
    except FileNotFoundError:
        pass

    with open('experiments.csv', 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["id", "description", "task_type", "model_family", "params", "features", "metric_name", "higher_is_better", "fold_scheme", "cv_mean", "cv_std", "ci_low", "ci_high", "fit_time_s", "seeds"])
        writer.writerow([experiment_id, description, "classification", model_family, json.dumps(params), features, metric_name, higher_is_better, "5-fold StratifiedKFold", cv_mean, cv_std, ci_low, ci_high, fit_time_s, seeds])

def update_agent_status(new_cv_mean, new_ci_95, new_approach, current_best_cv_mean):
    if new_cv_mean < current_best_cv_mean:
        status_content = f"best:\n  metric_name: multi-class logarithmic loss\n  cv_mean: {new_cv_mean}\n  ci_95: {new_ci_95}\n  approach: \"{new_approach}\"\n  updated_at: {datetime.datetime.utcnow().isoformat(timespec='seconds')}Z\nnext_actions:\n  - \"Analyze baseline model results and plan next experiments.\"\n  - \"Consider alternative TF-IDF parameters (e.g., sublinear_tf, idf_weights).\"\n  - \"Explore other NLP techniques (e.g., word embeddings, pre-trained models).\"\n  - \"Investigate more advanced classification models (e.g., LightGBM, RandomForest) with optimized TF-IDF features.\""
        with open('agent_status.md', 'w') as f:
            f.write(status_content)

# Read current best from agent_status.md
try:
    with open('agent_status.md', 'r') as f:
        status_content = f.read()
        cv_mean_match = re.search(r'cv_mean: (\d+\.?\d*)', status_content)
        if cv_mean_match:
            current_best_cv_mean = float(cv_mean_match.group(1))
        else:
            current_best_cv_mean = np.inf # Initialize with infinity if not found
except FileNotFoundError:
    current_best_cv_mean = np.inf # Initialize with infinity if not found

# Experiment 1: Tune word TF-IDF parameters
print("\n--- Tuning Word TF-IDF Parameters ---")
for word_ngram_range in param_grid['word_ngram_range']:
    for word_max_features in param_grid['word_max_features']:
        for word_min_df in param_grid['word_min_df']:
            for word_max_df in param_grid['word_max_df']:
                for sublinear_tf in param_grid['sublinear_tf']:
                    for use_idf in param_grid['use_idf']:
                        for C in param_grid['C']:
                            experiment_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                            description = f"TF-IDF (word + char n-grams) + Logistic Regression - word_ngram_range={word_ngram_range}, word_max_features={word_max_features}, word_min_df={word_min_df}, word_max_df={word_max_df}, sublinear_tf={sublinear_tf}, use_idf={use_idf}, C={C}"
                            print(f"Running experiment: {description}")

                            word_vectorizer = TfidfVectorizer(
                                sublinear_tf=sublinear_tf,
                                strip_accents='unicode',
                                analyzer='word',
                                # Removed stop_words='english'
                                ngram_range=word_ngram_range,
                                max_features=word_max_features,
                                min_df=word_min_df,
                                max_df=word_max_df,
                                use_idf=use_idf
                            )
                            char_vectorizer = TfidfVectorizer(
                                sublinear_tf=fixed_char_params['sublinear_tf'],
                                strip_accents='unicode',
                                analyzer='char',
                                # Removed stop_words='english'
                                ngram_range=fixed_char_params['ngram_range'],
                                max_features=fixed_char_params['max_features'],
                                min_df=fixed_char_params['min_df'],
                                max_df=fixed_char_params['max_df'],
                                use_idf=fixed_char_params['use_idf']
                            )

                            vectorizer = FeatureUnion([
                                ('word_vectorizer', word_vectorizer),
                                ('char_vectorizer', char_vectorizer),
                            ])

                            model = Pipeline([
                                ('vectorizer', vectorizer),
                                ('classifier', LogisticRegression(solver='saga', C=C, random_state=RANDOM_STATE, multi_class='multinomial'))
                            ])

                            cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
                            cv_scores = []
                            fit_times = []

                            for fold, (train_idx, val_idx) in enumerate(cv.split(X, y_encoded)):
                                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                                y_train, y_val = y_encoded.iloc[train_idx], y_encoded.iloc[val_idx]

                                start_time = datetime.datetime.now()
                                model.fit(X_train, y_train)
                                end_time = datetime.datetime.now()
                                fit_times.append((end_time - start_time).total_seconds())

                                y_pred_proba = model.predict_proba(X_val)
                                cv_scores.append(log_loss(y_val, y_pred_proba))

                            cv_mean = np.mean(cv_scores)
                            cv_std = np.std(cv_scores)
                            ci_95_low, ci_95_high = cv_mean - 1.96 * cv_std, cv_mean + 1.96 * cv_std
                            avg_fit_time = np.mean(fit_times)

                            # Extract only serializable parameters for logging
                            experiment_params = {
                                'word_ngram_range': word_ngram_range,
                                'word_max_features': word_max_features,
                                'word_min_df': word_min_df,
                                'word_max_df': word_max_df,
                                'char_ngram_range': fixed_char_params['ngram_range'],
                                'char_max_features': fixed_char_params['max_features'],
                                'char_min_df': fixed_char_params['min_df'],
                                'char_max_df': fixed_char_params['max_df'],
                                'sublinear_tf': sublinear_tf,
                                'use_idf': use_idf,
                                'C': C
                            }
                            save_results(experiment_id, description, "LogisticRegression", experiment_params, "TF-IDF (word + char n-grams) on processed text", True, cv_mean, cv_std, ci_95_low, ci_95_high, avg_fit_time, RANDOM_STATE)

                            if cv_mean < current_best_cv_mean:
                                current_best_cv_mean = cv_mean
                                update_agent_status(current_best_cv_mean, [ci_95_low, ci_95_high], description, current_best_cv_mean)

# Experiment 2: Tune character TF-IDF parameters (keeping best word params fixed)
print("\n--- Tuning Character TF-IDF Parameters ---")
# Re-read current best from agent_status.md to ensure we have the latest best_cv_mean
try:
    with open('agent_status.md', 'r') as f:
        status_content = f.read()
        cv_mean_match = re.search(r'cv_mean: (\d+\.?\d*)', status_content)
        if cv_mean_match:
            current_best_cv_mean = float(cv_mean_match.group(1))
        else:
            current_best_cv_mean = np.inf # Initialize with infinity if not found
except FileNotFoundError:
    current_best_cv_mean = np.inf # Initialize with infinity if not found

for char_ngram_range in param_grid['char_ngram_range']:
    for char_max_features in param_grid['char_max_features']:
        for char_min_df in param_grid['char_min_df']:
            for char_max_df in param_grid['char_max_df']:
                for sublinear_tf in param_grid['sublinear_tf']:
                    for use_idf in param_grid['use_idf']:
                        for C in param_grid['C']:
                            experiment_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                            description = f"TF-IDF (word + char n-grams) + Logistic Regression - char_ngram_range={char_ngram_range}, char_max_features={char_max_features}, char_min_df={char_min_df}, char_max_df={char_max_df}, sublinear_tf={sublinear_tf}, use_idf={use_idf}, C={C}"
                            print(f"Running experiment: {description}")

                            word_vectorizer = TfidfVectorizer(
                                sublinear_tf=fixed_word_params['sublinear_tf'],
                                strip_accents='unicode',
                                analyzer='word',
                                # Removed stop_words='english'
                                ngram_range=fixed_word_params['ngram_range'],
                                max_features=fixed_word_params['max_features'],
                                min_df=fixed_word_params['min_df'],
                                max_df=fixed_word_params['max_df'],
                                use_idf=fixed_word_params['use_idf']
                            )
                            char_vectorizer = TfidfVectorizer(
                                sublinear_tf=sublinear_tf,
                                strip_accents='unicode',
                                analyzer='char',
                                # Removed stop_words='english'
                                ngram_range=char_ngram_range,
                                max_features=char_max_features,
                                min_df=char_min_df,
                                max_df=char_max_df,
                                use_idf=use_idf
                            )

                            vectorizer = FeatureUnion([
                                ('word_vectorizer', word_vectorizer),
                                ('char_vectorizer', char_vectorizer),
                            ])

                            model = Pipeline([
                                ('vectorizer', vectorizer),
                                ('classifier', LogisticRegression(solver='saga', C=C, random_state=RANDOM_STATE, multi_class='multinomial'))
                            ])

                            cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
                            cv_scores = []
                            fit_times = []

                            for fold, (train_idx, val_idx) in enumerate(cv.split(X, y_encoded)):
                                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                                y_train, y_val = y_encoded.iloc[train_idx], y_encoded.iloc[val_idx]

                                start_time = datetime.datetime.now()
                                model.fit(X_train, y_train)
                                end_time = datetime.datetime.now()
                                fit_times.append((end_time - start_time).total_seconds())

                                y_pred_proba = model.predict_proba(X_val)
                                cv_scores.append(log_loss(y_val, y_pred_proba))

                            cv_mean = np.mean(cv_scores)
                            cv_std = np.std(cv_scores)
                            ci_95_low, ci_95_high = cv_mean - 1.96 * cv_std, cv_mean + 1.96 * cv_std
                            avg_fit_time = np.mean(fit_times)

                            # Extract only serializable parameters for logging
                            experiment_params = {
                                'word_ngram_range': fixed_word_params['ngram_range'],
                                'word_max_features': fixed_word_params['max_features'],
                                'word_min_df': fixed_word_params['min_df'],
                                'word_max_df': fixed_word_params['max_df'],
                                'char_ngram_range': char_ngram_range,
                                'char_max_features': char_max_features,
                                'char_min_df': char_min_df,
                                'char_max_df': char_max_df,
                                'sublinear_tf': sublinear_tf,
                                'use_idf': use_idf,
                                'C': C
                            }
                            save_results(experiment_id, description, "LogisticRegression", experiment_params, "TF-IDF (word + char n-grams) on processed text", True, cv_mean, cv_std, ci_95_low, ci_95_high, avg_fit_time, RANDOM_STATE)

                            if cv_mean < current_best_cv_mean:
                                current_best_cv_mean = cv_mean
                                update_agent_status(current_best_cv_mean, [ci_95_low, ci_95_high], description, current_best_cv_mean)

print("TF-IDF tuning experiments completed.")
