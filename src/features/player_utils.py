import numpy as np
from src.config import BASELINE_STATS, ALPHA, SURFACES

def create_new_player():
    """Returns a fresh player profile dictionary."""
    profile = {"global": BASELINE_STATS.copy()}
    for surface in SURFACES:
        profile[surface] = BASELINE_STATS.copy()
    return profile

def update_ema_stats(p, f_in, f_win, s_win, r1, r2, ace, df, aces_against, dfs_against, clutch, ret_clutch, alpha=None):
    """Applies Exponential Moving Average updates to a specific player dictionary."""
    if alpha is None:
        from src.config import ALPHA as DEFAULT_ALPHA
        alpha = DEFAULT_ALPHA
        
    p["first_in_pct"] = (f_in * alpha) + (p["first_in_pct"] * (1 - alpha))
    p["first_win_pct"] = (f_win * alpha) + (p["first_win_pct"] * (1 - alpha))
    p["second_win_pct"] = (s_win * alpha) + (p["second_win_pct"] * (1 - alpha))
    p["return_1st_win_pct"] = (r1 * alpha) + (p["return_1st_win_pct"] * (1 - alpha))
    p["return_2nd_win_pct"] = (r2 * alpha) + (p["return_2nd_win_pct"] * (1 - alpha))
    p["ace_rate_1st"] = (ace * alpha) + (p["ace_rate_1st"] * (1 - alpha))
    p["df_rate_2nd"] = (df * alpha) + (p["df_rate_2nd"] * (1 - alpha))
    p["aces_against_rate"] = (aces_against * alpha) + (p["aces_against_rate"] * (1 - alpha))
    p["dfs_against_rate"] = (dfs_against * alpha) + (p["dfs_against_rate"] * (1 - alpha))
    p["clutch_factor"] = (clutch * alpha) + (p["clutch_factor"] * (1 - alpha))
    p["return_clutch_factor"] = (ret_clutch * alpha) + (p["return_clutch_factor"] * (1 - alpha))
    p["matches"] += 1

def calculate_match_clutch(row):
    """Calculates both Server and Returner clutch factors for a single match row."""
    # Server Clutch (Winner / Loser)
    w_svpt = max(row['w_svpt'], 1)
    l_svpt = max(row['l_svpt'], 1)
    
    w_sv_won = row['w_1stWon'] + row['w_2ndWon']
    l_sv_won = row['l_1stWon'] + row['l_2ndWon']
    
    w_overall_sv_pct = w_sv_won / w_svpt
    l_overall_sv_pct = l_sv_won / l_svpt
    
    w_bp_save_pct = row['w_bpSaved'] / row['w_bpFaced'] if row['w_bpFaced'] > 0 else w_overall_sv_pct
    l_bp_save_pct = row['l_bpSaved'] / row['l_bpFaced'] if row['l_bpFaced'] > 0 else l_overall_sv_pct
    
    w_server_clutch = min(max(w_bp_save_pct / w_overall_sv_pct if w_overall_sv_pct > 0 else 1.0, 0.7), 1.3)
    l_server_clutch = min(max(l_bp_save_pct / l_overall_sv_pct if l_overall_sv_pct > 0 else 1.0, 0.7), 1.3)

    # Returner Clutch (Winner / Loser)
    w_bp_converted = row['l_bpFaced'] - row['l_bpSaved']
    l_bp_converted = row['w_bpFaced'] - row['w_bpSaved']
    
    w_overall_ret_pct = (l_svpt - l_sv_won) / l_svpt
    l_overall_ret_pct = (w_svpt - w_sv_won) / w_svpt
    
    w_bp_conv_pct = w_bp_converted / row['l_bpFaced'] if row['l_bpFaced'] > 0 else w_overall_ret_pct
    l_bp_conv_pct = l_bp_converted / row['w_bpFaced'] if row['w_bpFaced'] > 0 else l_overall_ret_pct
    
    w_return_clutch = min(max(w_bp_conv_pct / w_overall_ret_pct if w_overall_ret_pct > 0 else 1.0, 0.7), 1.3)
    l_return_clutch = min(max(l_bp_conv_pct / l_overall_ret_pct if l_overall_ret_pct > 0 else 1.0, 0.7), 1.3)

    return w_server_clutch, l_server_clutch, w_return_clutch, l_return_clutch
