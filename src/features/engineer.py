import pandas as pd
import numpy as np
from pathlib import Path
from rich.console import Console
from src.config import DATA_DIR, FEATURES_DIR, TOURS

console = Console()

def extract_count(series):
    """Extracts the raw number from SofaScore strings like '45/60 (75%)' or '12'."""
    return series.astype(str).str.extract(r'^(\d+)', expand=False).astype(float)

def merge_datasets(tour="atp"):
    console.print(f"[bold magenta]Merging Sackmann Data with SofaScore Backfill for {tour.upper()}...[/bold magenta]")
    
    # 1. Load Sackmann Data (2019-2024)
    sackmann_path = DATA_DIR / "raw" / f"{tour.lower()}_master_2019_2024.parquet"
    if not sackmann_path.exists():
        console.print(f"[red]Sackmann data not found at {sackmann_path}[/red]")
        return None
        
    df_sack = pd.read_parquet(sackmann_path)
    
    cols_to_keep = [
        'tourney_date', 'tourney_name', 'surface', 'winner_name', 'loser_name', 
        'w_ace', 'w_df', 'w_svpt', 'w_1stIn', 'w_1stWon', 'w_2ndWon', 'w_SvGms', 'w_bpFaced', 'w_bpSaved',
        'l_ace', 'l_df', 'l_svpt', 'l_1stIn', 'l_1stWon', 'l_2ndWon', 'l_SvGms', 'l_bpFaced', 'l_bpSaved'
    ]
    df_sack = df_sack[[c for c in cols_to_keep if c in df_sack.columns]].copy()
    df_sack['match_date'] = pd.to_datetime(df_sack['tourney_date'], format='%Y%m%d', errors='coerce')
    
    # 2. Load SofaScore Backfill (2025-2026)
    sofa_files = list((DATA_DIR / "raw").glob("sofascore_backfill_*.parquet"))
    
    if sofa_files:
        console.print(f"Found {len(sofa_files)} SofaScore backfill files. Loading...")
        df_sofa_raw = pd.concat([pd.read_parquet(f) for f in sofa_files], ignore_index=True)
        df_sofa = df_sofa_raw[df_sofa_raw['tour'].str.upper() == tour.upper()].copy()
        
        console.print(f"Found {len(df_sofa)} {tour.upper()} matches in SofaScore. Translating and Mapping...")
        
        home_pts = extract_count(df_sofa['home_Total won'])
        away_pts = extract_count(df_sofa['away_Total won'])
        home_is_winner = home_pts >= away_pts
        
        df_sofa['match_date'] = pd.to_datetime(df_sofa['date'])
        df_sofa['tourney_name'] = df_sofa['tournament']
        
        def map_stat(stat_name):
            home_stat = extract_count(df_sofa[f'home_{stat_name}'])
            away_stat = extract_count(df_sofa[f'away_{stat_name}'])
            w_stat = np.where(home_is_winner, home_stat, away_stat)
            l_stat = np.where(home_is_winner, away_stat, home_stat)
            return w_stat, l_stat
            
        df_sofa['w_ace'], df_sofa['l_ace'] = map_stat('Aces')
        df_sofa['w_df'], df_sofa['l_df'] = map_stat('Double faults')
        
        w_1st_in, l_1st_in = map_stat('First serve')
        w_2nd_sv, l_2nd_sv = map_stat('Second serve')
        df_sofa['w_svpt'] = w_1st_in + w_2nd_sv
        df_sofa['l_svpt'] = l_1st_in + l_2nd_sv
        
        df_sofa['w_1stIn'] = w_1st_in
        df_sofa['l_1stIn'] = l_1st_in
        
        df_sofa['w_1stWon'], df_sofa['l_1stWon'] = map_stat('First serve points')
        df_sofa['w_2ndWon'], df_sofa['l_2ndWon'] = map_stat('Second serve points')
        df_sofa['w_SvGms'], df_sofa['l_SvGms'] = map_stat('Service games played')
        
        w_bp_saved, l_bp_saved = map_stat('Break points saved')
        w_bp_conv, l_bp_conv = map_stat('Break points converted')
        
        df_sofa['w_bpSaved'] = w_bp_saved
        df_sofa['l_bpSaved'] = l_bp_saved
        
        df_sofa['w_bpFaced'] = w_bp_saved + l_bp_conv
        df_sofa['l_bpFaced'] = l_bp_saved + w_bp_conv
        
        valid_sofa_cols = [
            'match_date', 'tourney_name', 'surface', 'winner_name', 'loser_name', 
            'w_ace', 'w_df', 'w_svpt', 'w_1stIn', 'w_1stWon', 'w_2ndWon', 'w_SvGms', 'w_bpFaced', 'w_bpSaved', 
            'l_ace', 'l_df', 'l_svpt', 'l_1stIn', 'l_1stWon', 'l_2ndWon', 'l_SvGms', 'l_bpFaced', 'l_bpSaved'
        ]
        df_sofa = df_sofa[valid_sofa_cols]
    else:
        df_sofa = pd.DataFrame()

    # 3. Combine and Export (Fortified)
    df_master = pd.concat([df_sack, df_sofa], ignore_index=True)
    
    # Drop rows with missing critical serving data
    critical_cols = [
        'w_svpt', 'w_1stIn', 'w_1stWon', 'w_2ndWon', 'w_ace', 'w_df', 'w_bpFaced', 'w_bpSaved',
        'l_svpt', 'l_1stIn', 'l_1stWon', 'l_2ndWon', 'l_ace', 'l_df', 'l_bpFaced', 'l_bpSaved'
    ]
    df_master = df_master.dropna(subset=critical_cols)
    
    # ANTI-DUPLICATE ARMOR
    df_master['date_only'] = df_master['match_date'].dt.date
    df_master['winner_clean'] = df_master['winner_name'].str.strip().str.lower()
    df_master['loser_clean'] = df_master['loser_name'].str.strip().str.lower()
    
    df_master = df_master.drop_duplicates(subset=['date_only', 'winner_clean', 'loser_clean'], keep='last')
    df_master = df_master.drop(columns=['date_only', 'winner_clean', 'loser_clean'])
    df_master = df_master.sort_values('match_date').reset_index(drop=True)
    
    out_path = FEATURES_DIR / f"{tour.lower()}_merged_2019_2026.parquet"
    df_master.to_parquet(out_path, index=False)
    
    console.print(f"[bold green]✓ Success:[/bold green] Created unified timeline for {tour.upper()} with {len(df_master)} matches!")
    return df_master

if __name__ == "__main__":
    for tour in TOURS:
        merge_datasets(tour=tour)
