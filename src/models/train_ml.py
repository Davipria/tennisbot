import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
import datetime
import optuna
from sklearn.model_selection import TimeSeriesSplit
from rich.console import Console
from src.config import FEATURES_DIR, MODEL_DIR, SURFACES, TOURS
from src.features.player_utils import create_new_player, update_ema_stats, calculate_match_clutch
from src.features.tournament_data import TA_SPEED_RATINGS

console = Console()

ALPHA = 0.15

def train_ml_models(tour="atp"):
    console.print(f"[bold magenta]Training {tour.upper()} Models with Target Chaining & Optuna...[/bold magenta]")
    
    parquet_path = FEATURES_DIR / f"{tour}_merged_2019_2026.parquet" 
    df = pd.read_parquet(parquet_path)
    df['match_date'] = pd.to_datetime(df['match_date'])
    df = df.sort_values('match_date').reset_index(drop=True)
    
    players = {}
    
    def get_player(name):
        if name not in players:
            # STATISTICHE DI BASE SEPARATE PER ATP E WTA
            if tour.lower() == "atp":
                base_stats = {
                    "first_in_pct": 0.62, "first_win_pct": 0.71, "second_win_pct": 0.51, 
                    "return_1st_win_pct": 0.29, "return_2nd_win_pct": 0.49, 
                    "ace_rate_1st": 0.12, "df_rate_2nd": 0.08, 
                    "aces_against_rate": 0.12, "dfs_against_rate": 0.08,
                    "clutch_factor": 1.0, "return_clutch_factor": 1.0, "matches": 0
                }
            else: # WTA
                base_stats = {
                    "first_in_pct": 0.62, "first_win_pct": 0.63, "second_win_pct": 0.46, 
                    "return_1st_win_pct": 0.37, "return_2nd_win_pct": 0.54, 
                    # Bencic e le altre partiranno da un realistico 6% di ace e non dal 12% ATP
                    "ace_rate_1st": 0.06, "df_rate_2nd": 0.13, 
                    "aces_against_rate": 0.06, "dfs_against_rate": 0.13,
                    "clutch_factor": 1.0, "return_clutch_factor": 1.0, "matches": 0
                }
                
            players[name] = {
                "global": base_stats.copy(), "Hard": base_stats.copy(),
                "Clay": base_stats.copy(), "Grass": base_stats.copy()
            }
        return players[name]

    X_data, sample_weights = [], []
    y_1st_in, y_1st_win, y_2nd_win, y_ace, y_df = [], [], [], [], []
    today = datetime.datetime.now() 

    with console.status(f"[cyan]Processing matches...[/cyan]"):
        for _, row in df.iterrows():
            if pd.isna(row['w_svpt']) or pd.isna(row['l_svpt']) or row['w_svpt'] < 10 or row['l_svpt'] < 10:
                continue
                
            w_name, l_name = row['winner_name'], row['loser_name']
            p_w, p_l = get_player(w_name), get_player(l_name)
            
            tourney = str(row.get('tourney_name', ''))
            speed_index = 1.0 
            for t_name, rating in TA_SPEED_RATINGS.items():
                if t_name.lower() in tourney.lower():
                    speed_index = rating
                    break

            surface = str(row.get('surface', 'Hard'))
            if surface not in SURFACES:
                surface = "Hard"

            days_old = (today - row['match_date']).days
            weight = np.exp(-days_old / 730) 

            # Capture stats BEFORE update for training features
            if p_w["global"]["matches"] > 5 and p_l["global"]["matches"] > 5:
                w_targets = [
                    row['w_1stIn'] / row['w_svpt'],
                    row['w_1stWon'] / max(row['w_1stIn'], 1), 
                    row['w_2ndWon'] / max(row['w_svpt'] - row['w_1stIn'], 1), 
                    row['w_ace'] / max(row['w_1stIn'], 1), 
                    row['w_df'] / max(row['w_svpt'] - row['w_1stIn'], 1)
                ]

                l_targets = [
                    row['l_1stIn'] / row['l_svpt'],
                    row['l_1stWon'] / max(row['l_1stIn'], 1), 
                    row['l_2ndWon'] / max(row['l_svpt'] - row['l_1stIn'], 1), 
                    row['l_ace'] / max(row['l_1stIn'], 1), 
                    row['l_df'] / max(row['l_svpt'] - row['l_1stIn'], 1)
                ]

                for targets, p_srv, p_ret in [(w_targets, p_w, p_l), (l_targets, p_l, p_w)]:
                    # Ensure no NaNs or Infs in targets
                    if any(np.isnan(targets)) or any(np.isinf(targets)):
                        continue

                    X_data.append([
                        speed_index, 
                        p_srv["global"]["first_in_pct"], p_srv["global"]["first_win_pct"], p_srv["global"]["second_win_pct"], p_srv["global"]["ace_rate_1st"], p_srv["global"]["df_rate_2nd"],
                        p_ret["global"]["return_1st_win_pct"], p_ret["global"]["return_2nd_win_pct"], p_ret["global"]["aces_against_rate"], p_ret["global"]["dfs_against_rate"],
                        p_srv[surface]["first_in_pct"], p_srv[surface]["first_win_pct"], p_srv[surface]["second_win_pct"], p_srv[surface]["ace_rate_1st"], p_srv[surface]["df_rate_2nd"],
                        p_ret[surface]["return_1st_win_pct"], p_ret[surface]["return_2nd_win_pct"], p_ret[surface]["aces_against_rate"], p_ret[surface]["dfs_against_rate"]
                    ])
                    y_1st_in.append(targets[0]); y_1st_win.append(targets[1]); y_2nd_win.append(targets[2]); y_ace.append(targets[3]); y_df.append(targets[4])
                    sample_weights.append(weight)

            # EMA updating logic
            w_f_in = row['w_1stIn'] / row['w_svpt']
            w_f_win = row['w_1stWon'] / max(row['w_1stIn'], 1)
            w_s_win = row['w_2ndWon'] / max(row['w_svpt'] - row['w_1stIn'], 1)
            w_ace_r = row['w_ace'] / max(row['w_1stIn'], 1)
            w_df_r = row['w_df'] / max(row['w_svpt'] - row['w_1stIn'], 1)
            
            l_f_in = row['l_1stIn'] / row['l_svpt']
            l_f_win = row['l_1stWon'] / max(row['l_1stIn'], 1)
            l_s_win = row['l_2ndWon'] / max(row['l_svpt'] - row['l_1stIn'], 1)
            l_ace_r = row['l_ace'] / max(row['l_1stIn'], 1)
            l_df_r = row['l_df'] / max(row['l_svpt'] - row['l_1stIn'], 1)
            
            w_ret_1st, w_ret_2nd = 1 - l_f_win, 1 - l_s_win
            l_ret_1st, l_ret_2nd = 1 - w_f_win, 1 - w_s_win

            w_aces_against_r, w_dfs_against_r = l_ace_r, l_df_r
            l_aces_against_r, l_dfs_against_r = w_ace_r, w_df_r

            w_cl, l_cl, w_ret_cl, l_ret_cl = calculate_match_clutch(row)

            update_ema_stats(p_w["global"], w_f_in, w_f_win, w_s_win, w_ret_1st, w_ret_2nd, w_ace_r, w_df_r, w_aces_against_r, w_dfs_against_r, w_cl, w_ret_cl, alpha=ALPHA)
            update_ema_stats(p_w[surface], w_f_in, w_f_win, w_s_win, w_ret_1st, w_ret_2nd, w_ace_r, w_df_r, w_aces_against_r, w_dfs_against_r, w_cl, w_ret_cl, alpha=ALPHA)
            
            update_ema_stats(p_l["global"], l_f_in, l_f_win, l_s_win, l_ret_1st, l_ret_2nd, l_ace_r, l_df_r, l_aces_against_r, l_dfs_against_r, l_cl, l_ret_cl, alpha=ALPHA)
            update_ema_stats(p_l[surface], l_f_in, l_f_win, l_s_win, l_ret_1st, l_ret_2nd, l_ace_r, l_df_r, l_aces_against_r, l_dfs_against_r, l_cl, l_ret_cl, alpha=ALPHA)

    # --- TRAIN LIGHTGBM MODELS ---
    X = np.array(X_data)
    W = np.array(sample_weights)

    def tune_lgbm_timeseries(X_train_data, y_train_data, sample_weights_data, n_trials=30):
        def objective(trial):
            param = {
                'objective': 'regression', 'metric': 'rmse', 'verbosity': -1, 'boosting_type': 'gbdt', 'random_state': 42,
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
                'num_leaves': trial.suggest_int('num_leaves', 15, 63),
                'max_depth': trial.suggest_int('max_depth', 3, 8),
                'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
                'n_estimators': trial.suggest_int('n_estimators', 100, 300)
            }
            tscv = TimeSeriesSplit(n_splits=3)
            scores = []
            for train_idx, test_idx in tscv.split(X_train_data):
                X_tr, X_val = X_train_data[train_idx], X_train_data[test_idx]
                y_tr, y_val = y_train_data[train_idx], y_train_data[test_idx]
                w_tr, _ = sample_weights_data[train_idx], sample_weights_data[test_idx]
                model = lgb.LGBMRegressor(**param)
                model.fit(X_tr, y_tr, sample_weight=w_tr)
                preds = model.predict(X_val)
                scores.append(np.sqrt(np.mean((y_val - preds) ** 2)))
            return np.mean(scores)

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials)
        return {**study.best_params, 'objective': 'regression', 'random_state': 42, 'verbosity': -1}

    # 1. 1st In Model
    console.print(f"\n[bold yellow]  -> Tuning 1st_in model...[/bold yellow]")
    best_params_1st = tune_lgbm_timeseries(X, np.array(y_1st_in), W, n_trials=30)
    model_1st_in = lgb.LGBMRegressor(**best_params_1st)
    model_1st_in.fit(X, np.array(y_1st_in), sample_weight=W)
    joblib.dump(model_1st_in, MODEL_DIR / f"{tour}_lgbm_1st_in.joblib")
    
    # 2. Chained Features
    pred_1st_in_train = model_1st_in.predict(X)
    X_chained = np.column_stack((X, pred_1st_in_train))
    
    # 3. Dependent Models
    targets_chained = {"1st_win": y_1st_win, "2nd_win": y_2nd_win, "ace_rate": y_ace, "df_rate": y_df}
    for name, y in targets_chained.items():
        console.print(f"[bold yellow]  -> Tuning {name} model (Chained)...[/bold yellow]")
        best_params = tune_lgbm_timeseries(X_chained, np.array(y), W, n_trials=25)
        model = lgb.LGBMRegressor(**best_params)
        model.fit(X_chained, np.array(y), sample_weight=W) 
        joblib.dump(model, MODEL_DIR / f"{tour}_lgbm_{name}.joblib")

    console.print(f"\n[bold green]✓ Success: {tour.upper()} Models Optimized & Trained![/bold green]")

if __name__ == "__main__":
    for tour in TOURS:
        train_ml_models(tour=tour)
