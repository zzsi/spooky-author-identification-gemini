import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
import lightgbm as lgb
import datetime
import json
import re
import os

# Configuration
N_SPLITS = 5
RANDOM_STATE = 42
SEEDS = [42, 123, 456] # Using only 42 for now as per prompt, but keeping list for future expansion
EXPERIMENTS_FILE = 'experiments.csv'
AGENT_STATUS_FILE = 'agent_status.md'
SUBMISSION_DIR = 'submissions'
DATA_DIR = 'data'

# Ensure submission directory exists
os.makedirs(SUBMISSION_DIR, exist_ok=True)

def load_data():
    train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
    test_df = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))
    sample_submission_df = pd.read_csv(os.path.join(DATA_DIR, 'sample_submission.csv'))
    return train_df, test_df, sample_submission_df

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text) # Remove punctuation and numbers
    return text

def extract_features(train_df, test_df):
    # Preprocess text
    train_df['processed_text'] = train_df['text'].apply(preprocess_text)
    test_df['processed_text'] = test_df['text'].apply(preprocess_text)

    # TF-IDF Word Features (from best Logistic Regression model)
    word_vectorizer = TfidfVectorizer(
        ngram_range=(1, 1),
        max_features=12000,
        min_df=1,
        max_df=0.7,
        sublinear_tf=True,
        use_idf=True
    )
    X_train_word = word_vectorizer.fit_transform(train_df['processed_text'])
    X_test_word = word_vectorizer.transform(test_df['processed_text'])

    # TF-IDF Char Features (from best Logistic Regression model)
    char_vectorizer = TfidfVectorizer(
        ngram_range=(2, 3),
        max_features=7000,
        min_df=1,
        max_df=1.0,
        sublinear_tf=False,
        use_idf=False,
        analyzer='char'
    )
    X_train_char = char_vectorizer.fit_transform(train_df['processed_text'])
    X_test_char = char_vectorizer.transform(test_df['processed_text'])

    # Text Length Features
    train_df['char_count'] = train_df['processed_text'].apply(len)
    test_df['char_count'] = test_df['processed_text'].apply(len)
    train_df['word_count'] = train_df['processed_text'].apply(lambda x: len(x.split()))
    test_df['word_count'] = test_df['processed_text'].apply(lambda x: len(x.split()))

    # Scale Text Length Features
    scaler = StandardScaler()
    X_train_len = scaler.fit_transform(train_df[['char_count', 'word_count']])
    X_test_len = scaler.transform(test_df[['char_count', 'word_count']])

    # Combine all features
    from scipy.sparse import hstack
    X_train = hstack([X_train_word, X_train_char, X_train_len])
    X_test = hstack([X_test_word, X_test_char, X_test_len])

    return X_train, X_test, train_df['author']

def train_and_evaluate(X_train, y_train, X_test, sample_submission_df):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_preds = np.zeros((len(y_train), len(y_train.unique())))
    test_preds = np.zeros((len(X_test), len(y_train.unique())))
    fold_log_losses = []

    # Map author names to numerical labels
    label_mapping = {author: i for i, author in enumerate(y_train.unique())}
    y_train_encoded = y_train.map(label_mapping)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train_encoded)):
        print(f"--- Fold {fold+1}/{N_SPLITS} ---")
        X_train_fold, X_val_fold = X_train[train_idx], X_train[val_idx]
        y_train_fold, y_val_fold = y_train_encoded.iloc[train_idx], y_train_encoded.iloc[val_idx]

        model = lgb.LGBMClassifier(objective='multiclass', num_class=len(y_train.unique()), random_state=RANDOM_STATE)
        model.fit(X_train_fold, y_train_fold)
        val_preds = model.predict_proba(X_val_fold)
        oof_preds[val_idx] = val_preds
        fold_log_loss = log_loss(y_val_fold, val_preds)
        fold_log_losses.append(fold_log_loss)
        print(f"Fold {fold+1} Log Loss: {fold_log_loss:.4f}")

        test_preds += model.predict_proba(X_test) / N_SPLITS

    mean_log_loss = np.mean(fold_log_losses)
    std_log_loss = np.std(fold_log_losses)
    ci_95_low, ci_95_high = mean_log_loss - 1.96 * std_log_loss, mean_log_loss + 1.96 * std_log_loss

    print(f"Mean CV Log Loss: {mean_log_loss:.4f} ± {std_log_loss:.4f}")
    print(f"95% CI: [{ci_95_low:.4f}, {ci_95_high:.4f}]")

    # Create submission file
    submission_df = sample_submission_df.copy()
    # Reverse mapping for submission columns
    reverse_label_mapping = {i: author for author, i in label_mapping.items()}
    submission_df[[reverse_label_mapping[i] for i in range(len(y_train.unique()))]] = test_preds
    
    return mean_log_loss, std_log_loss, ci_95_low, ci_95_high, submission_df

def update_experiments_csv(experiment_id, cv_mean, cv_std, ci_low, ci_high, fit_time_s, params):
    try:
        experiments_df = pd.read_csv(EXPERIMENTS_FILE)
    except FileNotFoundError:
        experiments_df = pd.DataFrame(columns=[
            'id', 'description', 'task_type', 'model_family', 'params', 'features',
            'metric_name', 'higher_is_better', 'fold_scheme', 'cv_mean', 'cv_std',
            'ci_low', 'ci_high', 'fit_time_s', 'seeds'
        ])

    new_experiment = {
        'id': experiment_id,
        'description': "LightGBM with TF-IDF (word + char n-grams) + Text Length features",
        'task_type': 'classification',
        'model_family': 'LightGBM',
        'params': json.dumps(params),
        'features': 'TF-IDF (word + char n-grams) + char_count + word_count on processed text',
        'metric_name': 'multi-class logarithmic loss',
        'higher_is_better': False,
        'fold_scheme': f'{N_SPLITS}-fold StratifiedKFold',
        'cv_mean': cv_mean,
        'cv_std': cv_std,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'fit_time_s': fit_time_s,
        'seeds': json.dumps(SEEDS)
    }
    experiments_df = pd.concat([experiments_df, pd.DataFrame([new_experiment])], ignore_index=True)
    experiments_df.to_csv(EXPERIMENTS_FILE, index=False)

def update_agent_status(cv_mean, ci_low, ci_high, experiment_id, current_approach):
    try:
        with open(AGENT_STATUS_FILE, 'r') as f:
            status = yaml.safe_load(f)
    except FileNotFoundError:
        status = {'best': {}, 'next_actions': []}

    if not status['best'] or cv_mean < status['best']['cv_mean']:
        status['best'] = {
            'metric_name': 'multi-class logarithmic loss',
            'cv_mean': cv_mean,
            'ci_95': [ci_low, ci_high],
            'approach': current_approach,
            'updated_at': datetime.datetime.utcnow().isoformat(timespec='seconds') + 'Z'
        }
        status['next_actions'] = [
            "Consider hyperparameter tuning for LightGBM.",
            "Explore feature engineering based on EDA insights (e.g., domain-specific n-grams).",
            "Investigate ensembling with Logistic Regression."
        ]
    else:
        status['next_actions'].insert(0, f"LightGBM experiment {experiment_id} did not improve over current best. Continue exploring other models or tuning.")

    with open(AGENT_STATUS_FILE, 'w') as f:
        yaml.safe_dump(status, f, sort_keys=False)

if __name__ == "__main__":
    import time
    import yaml

    start_time = time.time()
    train_df, test_df, sample_submission_df = load_data()
    X_train, X_test, y_train = extract_features(train_df, test_df)

    lgbm_params = {
        'objective': 'multiclass',
        'num_class': len(y_train.unique()),
        'random_state': RANDOM_STATE,
        'n_estimators': 100, # Default, can be tuned
        'learning_rate': 0.1, # Default, can be tuned
        'num_leaves': 31 # Default, can be tuned
    }

    mean_log_loss, std_log_loss, ci_95_low, ci_95_high, submission_df = train_and_evaluate(
        X_train, y_train, X_test, sample_submission_df
    )
    end_time = time.time()
    fit_time_s = end_time - start_time

    experiment_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    current_approach = (
        f"LightGBM (default params) + TF-IDF (word sublinear_tf=True, use_idf=True, ngram_range=(1, 1), max_features=12000, min_df=1, max_df=0.7) + "
        f"TF-IDF (char sublinear_tf=False, use_idf=False, ngram_range=(2, 3), max_features=7000, min_df=1, max_df=1.0) + Text Length"
    )

    update_experiments_csv(experiment_id, mean_log_loss, std_log_loss, ci_95_low, ci_95_high, fit_time_s, lgbm_params)
    update_agent_status(mean_log_loss, ci_95_low, ci_95_high, experiment_id, current_approach)

    submission_filename = os.path.join(SUBMISSION_DIR, f'submission_{experiment_id}.csv')
    submission_df.to_csv(submission_filename, index=False)
    print(f"Submission saved to {submission_filename}")
    print(f"Experiment finished in {fit_time_s:.2f} seconds.")