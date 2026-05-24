import pandas as pd
import numpy as np
import json
from pathlib import Path
from rich.console import Console
from src.config import FEATURES_DIR, SURFACES, TOURS
from src.features.player_utils import update_ema_stats, calculate_match_clutch

console = Console()

ALPHA = 0.15 

def update_player_profiles(tour="atp"):
    console.print(f"[bold magenta]Updating Player EMAs & Clutch Factors for {tour.upper()}...[/bold magenta]")
    
    parquet_path = FEATURES_DIR / f"{tour}_merged_2019_2026.parquet" 
    if not parquet_path.exists():
        console.print(f"[red]Could not find merged data at {parquet_path}[/red]")
        return
        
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

    with console.status(f"[cyan]Calculating form...[/cyan]"):
        for _, row in df.iterrows():
            if pd.isna(row['w_svpt']) or pd.isna(row['l_svpt']) or row['w_svpt'] < 10 or row['l_svpt'] < 10:
                continue
                
            w_name, l_name = row['winner_name'], row['loser_name']
            p_w, p_l = get_player(w_name), get_player(l_name)
            
            surf = str(row.get('surface', 'Hard'))
            if surf not in SURFACES: surf = "Hard"

            # Base Stats
            w_f_in = row['w_1stIn'] / max(row['w_svpt'], 1)
            w_f_win = row['w_1stWon'] / max(row['w_1stIn'], 1)
            w_s_win = row['w_2ndWon'] / max(row['w_svpt'] - row['w_1stIn'], 1)
            w_ace_r = row['w_ace'] / max(row['w_1stIn'], 1)
            w_df_r = row['w_df'] / max(row['w_svpt'] - row['w_1stIn'], 1)
            
            l_f_in = row['l_1stIn'] / max(row['l_svpt'], 1)
            l_f_win = row['l_1stWon'] / max(row['l_1stIn'], 1)
            l_s_win = row['l_2ndWon'] / max(row['l_svpt'] - row['l_1stIn'], 1)
            l_ace_r = row['l_ace'] / max(row['l_1stIn'], 1)
            l_df_r = row['l_df'] / max(row['l_svpt'] - row['l_1stIn'], 1)
            
            w_ret_1st, w_ret_2nd = 1 - l_f_win, 1 - l_s_win
            l_ret_1st, l_ret_2nd = 1 - w_f_win, 1 - w_s_win
            w_aces_against_r, w_dfs_against_r = l_ace_r, l_df_r
            l_aces_against_r, l_dfs_against_r = w_ace_r, w_df_r

            # Clutch
            w_cl, l_cl, w_ret_cl, l_ret_cl = calculate_match_clutch(row)

            # Update
            update_ema_stats(p_w["global"], w_f_in, w_f_win, w_s_win, w_ret_1st, w_ret_2nd, w_ace_r, w_df_r, w_aces_against_r, w_dfs_against_r, w_cl, w_ret_cl, alpha=ALPHA)
            update_ema_stats(p_w[surf], w_f_in, w_f_win, w_s_win, w_ret_1st, w_ret_2nd, w_ace_r, w_df_r, w_aces_against_r, w_dfs_against_r, w_cl, w_ret_cl, alpha=ALPHA)
            update_ema_stats(p_l["global"], l_f_in, l_f_win, l_s_win, l_ret_1st, l_ret_2nd, l_ace_r, l_df_r, l_aces_against_r, l_dfs_against_r, l_cl, l_ret_cl, alpha=ALPHA)
            update_ema_stats(p_l[surf], l_f_in, l_f_win, l_s_win, l_ret_1st, l_ret_2nd, l_ace_r, l_df_r, l_aces_against_r, l_dfs_against_r, l_cl, l_ret_cl, alpha=ALPHA)

    profile_path = FEATURES_DIR / f"{tour}_player_profiles.json"
    with open(profile_path, "w") as f:
        json.dump(players, f)
    console.print(f"[bold green]✓ Exported {len(players)} {tour.upper()} player profiles![/bold green]\n")

if __name__ == "__main__":
    for tour in TOURS:
        update_player_profiles(tour)
