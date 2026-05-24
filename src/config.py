from pathlib import Path

# Project Structure
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
FEATURES_DIR = DATA_DIR / "features"

# Ensure directories exist
MODEL_DIR.mkdir(parents=True, exist_ok=True)
FEATURES_DIR.mkdir(parents=True, exist_ok=True)

# Hyperparameters
ALPHA = 0.12  # EMA decay factor

# Tennis Constants
SURFACES = ["Hard", "Clay", "Grass"]
TOURS = ["atp", "wta"]

# Baseline Player Stats (for new players)
BASELINE_STATS = {
    "first_in_pct": 0.62, 
    "first_win_pct": 0.71, 
    "second_win_pct": 0.51, 
    "return_1st_win_pct": 0.29, 
    "return_2nd_win_pct": 0.49, 
    "ace_rate_1st": 0.12, 
    "df_rate_2nd": 0.08, 
    "aces_against_rate": 0.12, 
    "dfs_against_rate": 0.08,
    "clutch_factor": 1.0, 
    "return_clutch_factor": 1.0,
    "matches": 0
}
