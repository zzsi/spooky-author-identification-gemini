
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
import lightgbm as lgb
import re
import datetime
import yaml
import os
from scipy.sparse import hstack

# Configuration
N_SPLITS = 5
RANDOM_SEED = 42
N_ITER_SEARCH = 10 # Number of parameter settings that are sampled

# Paths
TRAIN_FILE = './data/train.csv'
AGENT_STATUS_FILE = './agent_status.md'
EXPERIMENTS_FILE = './experiments.csv'

# --- Helper Functions ---
def load_data(file_path):
    return pd.read_csv(file_path)

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text) # Remove punctuation and numbers
    return text

def calculate_text_length_features(df):
    df['char_count'] = df['text'].apply(len)
    df['word_count'] = df['text'].apply(lambda x: len(x.split()))
    return df

def update_agent_status(new_best_metric, new_approach, current_best_metric_name, current_best_cv_mean, current_best_ci_95):
    timestamp = datetime.datetime.utcnow().isoformat() + 'Z'
    
    # Read current status
    with open(AGENT_STATUS_FILE, 'r') as f:
        status = yaml.safe_load(f)

    # Update if new model is better
    if new_best_metric < current_best_cv_mean:
        status['best']['cv_mean'] = new_best_metric
        status['best']['approach'] = new_approach
        status['best']['updated_at'] = timestamp
        status['best']['metric_name'] = current_best_metric_name # Ensure metric name is consistent
        # CI 95 will be updated with the new best model's CI
        status['best']['ci_95'] = [0.0, 0.0] # Placeholder, will be updated with actual CI from LightGBM

    # Write updated status
    with open(AGENT_STATUS_FILE, 'w') as f:
        yaml.safe_dump(status, f, default_flow_style=False)

def log_experiment(experiment_id, description, model_family, params, features, metric_name,
                   higher_is_better, fold_scheme, cv_mean, cv_std, ci_low, ci_high, fit_time_s, seeds):
    
    new_experiment = pd.DataFrame([{
        'id': experiment_id,
        'description': description,
        'task_type': 'classification',
        'model_family': model_family,
        'params': str(params),
        'features': features,
        'metric_name': metric_name,
        'higher_is_better': higher_is_better,
        'fold_scheme': fold_scheme,
        'cv_mean': cv_mean,
        'cv_std': cv_std,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'fit_time_s': fit_time_s,
        'seeds': str(seeds)
    }])

    if os.path.exists(EXPERIMENTS_FILE):
        experiments_df = pd.read_csv(EXPERIMENTS_FILE)
        experiments_df = pd.concat([experiments_df, new_experiment], ignore_index=True)
    else:
        experiments_df = new_experiment
    
    experiments_df.to_csv(EXPERIMENTS_FILE, index=False)

# --- Main Experiment Logic ---
def run_experiment():
    # Load data
    train_df = load_data(TRAIN_FILE)
    train_df['processed_text'] = train_df['text'].apply(preprocess_text)
    train_df = calculate_text_length_features(train_df)

    X = train_df['processed_text']
    y = train_df['author']

    # Map author names to numerical labels
    author_mapping = {author: i for i, author in enumerate(y.unique())}
    y_encoded = y.map(author_mapping)
    
    # TF-IDF Vectorizers (using parameters from best previous model)
    word_vectorizer = TfidfVectorizer(
        ngram_range=(1, 1),
        max_features=12000,
        min_df=1,
        max_df=0.7,
        sublinear_tf=True,
        use_idf=True
    )
    char_vectorizer = TfidfVectorizer(
        ngram_range=(2, 3),
        max_features=7000,
        min_df=1,
        max_df=1.0,
        analyzer='char',
        sublinear_tf=False,
        use_idf=False
    )

    X_word_tfidf = word_vectorizer.fit_transform(X)
    X_char_tfidf = char_vectorizer.fit_transform(X)

    # Combine TF-IDF features
    X_tfidf = hstack([X_word_tfidf, X_char_tfidf])

    # Scale text length features
    scaler = StandardScaler()
    X_length_features = scaler.fit_transform(train_df[['char_count', 'word_count']])

    # Combine all features
    X_combined = hstack([X_tfidf, X_length_features]).tocsr()

    # LightGBM Parameter Distribution for Randomized Search
    param_dist = {
        'n_estimators': [100, 200, 500, 1000, 2000],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'num_leaves': [20, 31, 40, 50],
        'max_depth': [-1, 5, 10, 15],
        'reg_alpha': [0, 0.1, 0.5, 1],
        'reg_lambda': [0, 0.1, 0.5, 1],
        'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
        'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    }

    lgb_estimator = lgb.LGBMClassifier(
        objective='multiclass',
        num_class=len(y.unique()),
        metric='multi_logloss',
        boosting_type='gbdt',
        n_jobs=-1,
        random_state=RANDOM_SEED,
        verbose=-1 # Suppress verbose output
    )

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)

    random_search = RandomizedSearchCV(
        estimator=lgb_estimator,
        param_distributions=param_dist,
        n_iter=N_ITER_SEARCH,
        scoring='neg_log_loss',
        cv=skf,
        verbose=1,
        random_state=RANDOM_SEED,
        n_jobs=-1
    )

    print("Starting RandomizedSearchCV for LightGBM...")
    random_search.fit(X_combined, y_encoded)

    print("RandomizedSearchCV complete.")
    print(f"Best parameters found: {random_search.best_params_}")
    print(f"Best CV Log Loss: {-random_search.best_score_:.4f}")

    best_lgbm = random_search.best_estimator_

    # Evaluate the best model with cross-validation to get fold-wise metrics and CI
    oof_preds = np.zeros((len(train_df), len(y.unique())))
    fold_log_losses = []
    fit_times = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_combined, y_encoded)):
        print(f"--- Fold {fold+1}/{N_SPLITS} (Final Evaluation) ---")
        X_train, X_val = X_combined[train_idx], X_combined[val_idx]
        y_train, y_val = y_encoded.iloc[train_idx], y_encoded.iloc[val_idx]

        start_time = datetime.datetime.now()
        best_lgbm.fit(X_train, y_train,
                      eval_set=[(X_val, y_val)],
                      eval_metric='multi_logloss',
                      callbacks=[lgb.early_stopping(50, verbose=False)]) # Using 50 early stopping rounds
        end_time = datetime.datetime.now()
        fit_times.append((end_time - start_time).total_seconds())

        fold_preds = best_lgbm.predict_proba(X_val)
        oof_preds[val_idx] = fold_preds
        fold_log_loss = log_loss(y_val, fold_preds)
        fold_log_losses.append(fold_log_loss)
        print(f"Fold {fold+1} Log Loss: {fold_log_loss:.4f}")

    cv_mean_log_loss = np.mean(fold_log_losses)
    cv_std_log_loss = np.std(fold_log_losses)
    ci_95_low, ci_95_high = (cv_mean_log_loss - 1.96 * cv_std_log_loss / np.sqrt(N_SPLITS),
                              cv_mean_log_loss + 1.96 * cv_std_log_loss / np.sqrt(N_SPLITS))
    avg_fit_time = np.mean(fit_times)

    print(f"Final CV Mean Log Loss: {cv_mean_log_loss:.4f}")
    print(f"Final CV Std Log Loss: {cv_std_log_loss:.4f}")
    print(f"Final 95% CI: [{ci_95_low:.4f}, {ci_95_high:.4f}]")
    print(f"Average Fit Time (Final Eval): {avg_fit_time:.2f}s")

    # Read current best from agent_status.md
    with open(AGENT_STATUS_FILE, 'r') as f:
        status = yaml.safe_load(f)
    current_best_cv_mean = status['best']['cv_mean']
    current_best_metric_name = status['best']['metric_name']
    current_best_ci_95 = status['best']['ci_95']

    # Log experiment
    experiment_id = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    description = "LightGBM with TF-IDF (word + char n-grams) + Text Length features - Tuned Hyperparameters"
    model_family = "LightGBM"
    params = random_search.best_params_
    features = "TF-IDF (word + char n-grams) + char_count + word_count on processed text"
    metric_name = "multi-class logarithmic loss"
    higher_is_better = False
    fold_scheme = f"{N_SPLITS}-fold StratifiedKFold"
    
    log_experiment(experiment_id, description, model_family, params, features, metric_name,
                   higher_is_better, fold_scheme, cv_mean_log_loss, cv_std_log_loss,
                   ci_95_low, ci_95_high, avg_fit_time, [RANDOM_SEED])

    # Update agent status if better
    if cv_mean_log_loss < current_best_cv_mean:
        update_agent_status(cv_mean_log_loss, description, metric_name, current_best_cv_mean, current_best_ci_95)
        print("Agent status updated with new best model!")
    else:
        print("Current model did not beat the best existing model.")

if __name__ == "__main__":
    run_experiment()
