import time
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from rich.console import Console
from rich.progress import track

console = Console(force_terminal=True)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

SCHEDULE_API = "https://api.sofascore.com/api/v1/sport/tennis/scheduled-events/{date}"
STATS_API = "https://api.sofascore.com/api/v1/event/{event_id}/statistics"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/json"
}

def get_matches_for_date(date_str: str):
    try:
        response = requests.get(SCHEDULE_API.format(date=date_str), headers=HEADERS, timeout=10)
        if response.status_code != 200:
            return []
            
        events = response.json().get('events', [])
        valid_matches = []
        
        for event in events:
            category_name = event.get('tournament', {}).get('category', {}).get('name', '')
            tournament_name = event.get('tournament', {}).get('name', '').lower()
            home_name = event.get('homeTeam', {}).get('name', '')
            away_name = event.get('awayTeam', {}).get('name', '')
            
            # --- NEW: DOUBLES FILTER ---
            if 'doubles' in tournament_name or ' / ' in home_name or ' / ' in away_name:
                continue
            
            # Only finished ATP/WTA main tour matches
            if event.get('status', {}).get('type') == 'finished' and category_name in ['ATP', 'WTA']:
                winner_code = event.get('winnerCode')
                
                valid_matches.append({
                    'date': date_str,
                    'event_id': event['id'],
                    'tournament': event['tournament']['name'],
                    'tour': category_name,
                    'surface': event['tournament'].get('groundType', 'Unknown'),
                    'winner_name': home_name if winner_code == 1 else away_name,
                    'loser_name': away_name if winner_code == 1 else home_name,
                })
        return valid_matches
    except:
        return []

def get_match_stats(event_id: int):
    try:
        response = requests.get(STATS_API.format(event_id=event_id), headers=HEADERS, timeout=10)
        time.sleep(1.0) # CRITICAL: 1-second delay to prevent IP ban
        
        if response.status_code != 200:
            return {}
            
        stats_data = response.json().get('statistics', [])
        if not stats_data:
            return {}
            
        period_stats = stats_data[0].get('groups', [])
        extracted = {}
        
        for group in period_stats:
            for item in group.get('statisticsItems', []):
                stat_name = item['name']
                extracted[f"home_{stat_name}"] = item['home']
                extracted[f"away_{stat_name}"] = item['away']
                
        return extracted
    except:
        return {}

def run_backfill(start_date: str, end_date: str):
    console.print(f"[bold magenta]Starting Bulk Data Backfill from {start_date} to {end_date}...[/bold magenta]")
    console.print("[yellow]Note: This will take time to respect rate limits. Do not close the terminal.[/yellow]")
    
    # Generate a list of all dates between start and end
    dates = pd.date_range(start=start_date, end=end_date).strftime('%Y-%m-%d').tolist()
    
    all_match_data = []
    
    for date_str in dates:
        console.print(f"[cyan]Scraping Schedule for: {date_str}[/cyan]")
        matches = get_matches_for_date(date_str)
        
        if not matches:
            continue
            
        for match in matches:
            stats = get_match_stats(match['event_id'])
            if stats:
                # Merge the match info and the stats dictionary into one row
                full_row = {**match, **stats}
                all_match_data.append(full_row)
                console.print(f"  [green]✓ {match['winner_name']} def. {match['loser_name']}[/green]")
            else:
                console.print(f"  [red]✗ No stats available for {match['winner_name']} vs {match['loser_name']}[/red]")

    # Compile everything into a DataFrame
    if all_match_data:
        df = pd.DataFrame(all_match_data)
        
        # Save to Parquet
        save_path = RAW_DATA_DIR / f"sofascore_backfill_{start_date}_to_{end_date}.parquet"
        df.to_parquet(save_path, index=False)
        console.print(f"\n[bold green]✓ Backfill Complete![/bold green] Saved {len(df)} matches to {save_path.name}")
    else:
        console.print("\n[bold red]No data collected during backfill.[/bold red]")

if __name__ == "__main__":
    # Start from May 12, 2026 (since the last backfill ended on May 11)
    # End: Today
    today_str = datetime.now().strftime('%Y-%m-%d')
    run_backfill(start_date="2026-05-24", end_date=today_str)