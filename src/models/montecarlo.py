import json
import random
import numpy as np
import joblib
from rich.console import Console
from src.config import FEATURES_DIR, MODEL_DIR, SURFACES
from src.features.tournament_data import TA_SPEED_RATINGS

console = Console()

class TennisSimulator:
    def __init__(self, tour="atp", surface="Hard", tournament="Default"):
        self.tour = tour.lower()
        self.surface = surface if surface in SURFACES else "Hard"
        self.tournament = tournament.strip().lower()
        
        # Load Player Profiles
        profile_path = FEATURES_DIR / f"{self.tour}_player_profiles.json"
        with open(profile_path, 'r') as f:
            self.profiles = json.load(f)

        # Load ML Models
        try:
            self.model_1st_in = joblib.load(MODEL_DIR / f"{self.tour}_lgbm_1st_in.joblib")
            self.model_1st_win = joblib.load(MODEL_DIR / f"{self.tour}_lgbm_1st_win.joblib")
            self.model_2nd_win = joblib.load(MODEL_DIR / f"{self.tour}_lgbm_2nd_win.joblib")
            self.model_ace = joblib.load(MODEL_DIR / f"{self.tour}_lgbm_ace_rate.joblib")
            self.model_df = joblib.load(MODEL_DIR / f"{self.tour}_lgbm_df_rate.joblib")
        except FileNotFoundError:
            console.print(f"[bold red]Error: ML models for {self.tour.upper()} not found. Run train_ml.py first.[/bold red]")
            raise

    def get_matchup_probs(self, server, returner):
        p_srv, p_ret = self.profiles.get(server), self.profiles.get(returner)
        if not p_srv or not p_ret:
            raise ValueError(f"Player profile missing: {server} or {returner}")

        speed_index = next((r for t, r in TA_SPEED_RATINGS.items() if t in self.tournament), 1.0)
                
        # Base 19 Features
        X_base = np.array([[
            speed_index,
            p_srv["global"]["first_in_pct"], p_srv["global"]["first_win_pct"], p_srv["global"]["second_win_pct"], p_srv["global"]["ace_rate_1st"], p_srv["global"]["df_rate_2nd"],
            p_ret["global"]["return_1st_win_pct"], p_ret["global"]["return_2nd_win_pct"], p_ret["global"]["aces_against_rate"], p_ret["global"]["dfs_against_rate"],
            p_srv[self.surface]["first_in_pct"], p_srv[self.surface]["first_win_pct"], p_srv[self.surface]["second_win_pct"], p_srv[self.surface]["ace_rate_1st"], p_srv[self.surface]["df_rate_2nd"],
            p_ret[self.surface]["return_1st_win_pct"], p_ret[self.surface]["return_2nd_win_pct"], p_ret[self.surface]["aces_against_rate"], p_ret[self.surface]["dfs_against_rate"]
        ]])

        pred_1st_in = self.model_1st_in.predict(X_base)[0]
        X_chained = np.append(X_base[0], pred_1st_in).reshape(1, -1)

        return {
            "first_in_pct": min(max(pred_1st_in, 0.35), 0.90), 
            "adj_1st_win": min(max(self.model_1st_win.predict(X_chained)[0], 0.40), 0.98), 
            "adj_2nd_win": min(max(self.model_2nd_win.predict(X_chained)[0], 0.25), 0.85), 
            "ace_rate_1st": max(self.model_ace.predict(X_chained)[0], 0.0001),              
            "df_rate_2nd": max(self.model_df.predict(X_chained)[0], 0.0001) 
        }

    def simulate_game(self, probs, server_name, returner_name): 
        server_pts, returner_pts = 0, 0
        stats = {"aces": 0, "dfs": 0, "bp_faced": 0}
        
        server_clutch = self.profiles[server_name]["global"]["clutch_factor"]
        returner_clutch = self.profiles[returner_name]["global"]["return_clutch_factor"]
        pressure_differential = server_clutch / returner_clutch
        
        # --- NOVITÀ: PENALITÀ SPECIFICHE PER CIRCUITO ---
        if self.tour == "wta":
            base_1st_in_penalty = 0.97  # Piccolo calo (la prima conta meno)
            base_df_penalty = 1.10      # Solo +10% rischio DF (sono già alti di base)
            base_win_penalty = 0.97     
        else:
            base_1st_in_penalty = 0.94  # Calo drastico ATP
            base_df_penalty = 1.25      # +25% rischio DF ATP
            base_win_penalty = 0.95     
        # ------------------------------------------------
        
        while True:
            if server_pts >= 4 and server_pts - returner_pts >= 2:
                return 1, stats
            if returner_pts >= 4 and returner_pts - server_pts >= 2:
                return 0, stats
                
            active_probs = probs.copy()
            
            # BREAK POINT FACED 
            if returner_pts >= 3 and returner_pts > server_pts:
                stats["bp_faced"] += 1
                
                # Usiamo le penalità calibrate sul circuito
                active_probs["first_in_pct"] *= (base_1st_in_penalty * pressure_differential)
                active_probs["adj_1st_win"] *= (base_win_penalty * pressure_differential)
                active_probs["adj_2nd_win"] *= (base_win_penalty * pressure_differential)
                
                active_probs["df_rate_2nd"] *= (base_df_penalty / pressure_differential)
            
            elif server_pts >= 3 and returner_pts >= 3 and server_pts == returner_pts: # Deuce
                active_probs["first_in_pct"] *= 0.97
                active_probs["df_rate_2nd"] *= 1.10
            elif server_pts >= 3 and server_pts > returner_pts: # Game Point
                active_probs["first_in_pct"] *= 1.02
                active_probs["adj_1st_win"] *= 1.02

            # Point resolution
            if random.random() < min(max(active_probs["first_in_pct"], 0.30), 0.95):
                if random.random() < min(max(active_probs["adj_1st_win"], 0.30), 0.98):
                    server_pts += 1
                    if random.random() < active_probs["ace_rate_1st"]: stats["aces"] += 1
                else: returner_pts += 1
            else:
                if random.random() < min(active_probs["df_rate_2nd"], 0.40):
                    returner_pts += 1
                    stats["dfs"] += 1
                elif random.random() < active_probs["adj_2nd_win"]: server_pts += 1
                else: returner_pts += 1

    def simulate_tiebreak(self, probs_a, probs_b, p1_serving_first):
        pts_a, pts_b, total = 0, 0, 0
        stats_a, stats_b = {"aces": 0, "dfs": 0, "bp_faced": 0}, {"aces": 0, "dfs": 0, "bp_faced": 0}
        while True:
            if pts_a >= 7 and pts_a - pts_b >= 2: return 1, stats_a, stats_b
            if pts_b >= 7 and pts_b - pts_a >= 2: return 0, stats_a, stats_b
            is_p1 = p1_serving_first if total % 4 in [0, 3] else not p1_serving_first
            p, s = (probs_a, stats_a) if is_p1 else (probs_b, stats_b)
            act = p.copy()
            
            # TIEBREAK PRESSURE MODIFIERS
            if self.tour == "wta":
                tb_1st_in_pen = 0.97
                tb_df_pen = 1.15
            else:
                tb_1st_in_pen = 0.92
                tb_df_pen = 1.30

            srv_p, ret_p = (pts_a, pts_b) if is_p1 else (pts_b, pts_a)
            
            # Set/Match Point Faced
            if ret_p >= 6 and ret_p > srv_p: 
                act["first_in_pct"] *= tb_1st_in_pen
                act["df_rate_2nd"] *= tb_df_pen
            elif srv_p >= 5 and ret_p >= 5: 
                act["first_in_pct"] *= 0.95
                act["df_rate_2nd"] *= 1.15
            
            if random.random() < min(max(act["first_in_pct"], 0.3), 0.95):
                if random.random() < min(max(act["adj_1st_win"], 0.3), 0.98):
                    if is_p1: pts_a += 1
                    else: pts_b += 1
                    if random.random() < min(act["ace_rate_1st"] / min(max(act["adj_1st_win"], 0.3), 0.98), 1.0): s["aces"] += 1
                else:
                    if is_p1: pts_b += 1
                    else: pts_a += 1
            else:
                if random.random() < min(act["df_rate_2nd"], 0.4):
                    if is_p1: pts_b += 1
                    else: pts_a += 1
                    s["dfs"] += 1
                elif random.random() < act["adj_2nd_win"]:
                    if is_p1: pts_a += 1
                    else: pts_b += 1
                else:
                    if is_p1: pts_b += 1
                    else: pts_a += 1
            total += 1

    def run_match_simulation(self, p1, p2, best_of=3):
        p1_probs, p2_probs = self.get_matchup_probs(p1, p2), self.get_matchup_probs(p2, p1)
        sets_p1, sets_p2, p1_aces, p2_aces, p1_dfs, p2_dfs, p1_breaks, p2_breaks = 0, 0, 0, 0, 0, 0, 0, 0
        p1_serve = True
        while sets_p1 < (2 if best_of==3 else 3) and sets_p2 < (2 if best_of==3 else 3):
            g1, g2 = 0, 0
            while True:
                if g1 >= 6 and g1 - g2 >= 2: sets_p1 += 1; break
                if g2 >= 6 and g2 - g1 >= 2: sets_p2 += 1; break
                if g1 == 6 and g2 == 6:
                    win, s1, s2 = self.simulate_tiebreak(p1_probs, p2_probs, p1_serve)
                    if win == 1: sets_p1 += 1
                    else: sets_p2 += 1
                    p1_aces += s1["aces"]; p1_dfs += s1["dfs"]; p2_aces += s2["aces"]; p2_dfs += s2["dfs"]
                    p1_serve = not p1_serve
                    break
                if p1_serve:
                    win, s = self.simulate_game(p1_probs, p1, p2)
                    if win == 1: g1 += 1
                    else: g2 += 1; p2_breaks += 1
                    p1_aces += s["aces"]; p1_dfs += s["dfs"]
                else:
                    win, s = self.simulate_game(p2_probs, p2, p1)
                    if win == 1: g2 += 1
                    else: g1 += 1; p1_breaks += 1
                    p2_aces += s["aces"]; p2_dfs += s["dfs"]
                p1_serve = not p1_serve
        return {
            "p1_aces": p1_aces, "p2_aces": p2_aces, "total_aces": p1_aces + p2_aces,
            "p1_dfs": p1_dfs, "p2_dfs": p2_dfs, "total_dfs": p1_dfs + p2_dfs,
            "p1_breaks": p1_breaks, "p2_breaks": p2_breaks, "total_breaks": p1_breaks + p2_breaks
        }
