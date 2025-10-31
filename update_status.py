import pandas as pd
import re
import datetime

def update_agent_status_from_experiments(experiments_file="experiments.csv", agent_status_file="agent_status.md"):
    try:
        experiments_df = pd.read_csv(experiments_file)
    except FileNotFoundError:
        print(f"Error: {experiments_file} not found.")
        return

    # Ensure 'cv_mean' is numeric and handle potential errors
    experiments_df['cv_mean'] = pd.to_numeric(experiments_df['cv_mean'], errors='coerce')
    experiments_df.dropna(subset=['cv_mean'], inplace=True)

    if experiments_df.empty:
        print("No valid experiments found to update agent status.")
        return

    best_experiment = experiments_df.loc[experiments_df['cv_mean'].idxmin()]

    new_cv_mean = best_experiment['cv_mean']
    new_ci_95 = [best_experiment['ci_low'], best_experiment['ci_high']]
    new_approach = best_experiment['description']

    # Read current best from agent_status.md
    current_best_cv_mean = float('inf')
    try:
        with open(agent_status_file, 'r') as f:
            status_content = f.read()
            cv_mean_match = re.search(r'cv_mean: (\\d+\\.?\\d*)', status_content)
            if cv_mean_match:
                current_best_cv_mean = float(cv_mean_match.group(1))
    except FileNotFoundError:
        pass # Will use inf as initial current_best_cv_mean

    if new_cv_mean < current_best_cv_mean:
        status_content = f"best:\n  metric_name: multi-class logarithmic loss\n  cv_mean: {new_cv_mean}\n  ci_95: {new_ci_95}\n  approach: \"{new_approach}\"\n  updated_at: {datetime.datetime.utcnow().isoformat(timespec='seconds')}Z\nnext_actions:\n  - \"Analyze baseline model results and plan next experiments.\"\n  - \"Consider alternative TF-IDF parameters (e.g., different `ngram_range`, `max_features`, `min_df`, `max_df`).\"\n  - \"Explore other NLP techniques (e.g., word embeddings, pre-trained models).\"\n  - \"Investigate more advanced classification models (e.g., LightGBM, RandomForest).\""
        with open(agent_status_file, 'w') as f:
            f.write(status_content)
        print(f"Agent status updated with new best model: {new_approach} (CV Mean: {new_cv_mean})")
    else:
        print(f"Current best model (CV Mean: {current_best_cv_mean}) is still better or equal to the new best (CV Mean: {new_cv_mean}). No update to agent status.")

if __name__ == "__main__":
    update_agent_status_from_experiments()
