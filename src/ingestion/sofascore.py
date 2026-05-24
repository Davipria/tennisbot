import time
import requests
import pandas as pd
from rich.console import Console
from datetime import datetime, timedelta

console = Console()

# SofaScore's hidden JSON APIs
SCHEDULE_API = "https://api.sofascore.com/api/v1/sport/tennis/scheduled-events/{date}"
STATS_API = "https://api.sofascore.com/api/v1/event/{event_id}/statistics"

# We must spoof a browser User-Agent, otherwise SofaScore returns a 403 Forbidden
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/json"
}

def get_matches_for_date(date_str: str):
    """Fetches all completed ATP/WTA matches for a given date."""
    url = SCHEDULE_API.format(date=date_str)
    response = requests.get(url, headers=HEADERS)
    
    if response.status_code != 200:
        console.print(f"[red]Failed to fetch schedule for {date_str}[/red]")
        return []

    events = response.json().get('events', [])
    valid_matches = []
    
    for event in events:
        # Safely extract the category name (this is where 'ATP' or 'WTA' actually lives)
        category_name = event.get('tournament', {}).get('category', {}).get('name', '')
        tournament_name = event.get('tournament', {}).get('name', '').lower()
        home_name = event.get('homeTeam', {}).get('name', '')
        away_name = event.get('awayTeam', {}).get('name', '')

        # --- NEW: DOUBLES FILTER ---
        if 'doubles' in tournament_name or ' / ' in home_name or ' / ' in away_name:
            continue

        # We only want finished matches in the main ATP/WTA tours (ignoring Challengers/ITF for now)
        if event.get('status', {}).get('type') == 'finished' and category_name in ['ATP', 'WTA']:
            valid_matches.append({
                'event_id': event['id'],
                'tournament': event['tournament']['name'],
                'category': category_name,
                'winner': home_name if event.get('winnerCode') == 1 else away_name,
                'loser': away_name if event.get('winnerCode') == 1 else home_name,
            })
            
    return valid_matches

def get_match_stats(event_id: int):
    """Pulls the Aces, DFs, and Break Points from the stats endpoint."""
    url = STATS_API.format(event_id=event_id)
    response = requests.get(url, headers=HEADERS)
    
    # Be polite to the API to avoid IP bans
    time.sleep(0.5)
    
    if response.status_code != 200:
        return None
        
    try:
        stats_data = response.json().get('statistics', [])
        if not stats_data:
            return None
            
        # SofaScore breaks stats down by "ALL", "1ST SET", etc. We want "ALL" (the whole match)
        period_stats = stats_data[0].get('groups', [])
        
        extracted = {}
        for group in period_stats:
            for item in group.get('statisticsItems', []):
                stat_name = item['name']
                # home corresponds to winner/loser based on who won, but we keep it simple here
                extracted[f"home_{stat_name}"] = item['home']
                extracted[f"away_{stat_name}"] = item['away']
                
        return extracted
    except:
        return None

if __name__ == "__main__":
    # Let's test it by pulling yesterday's matches
    yesterday = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
    console.print(f"[bold magenta]Fetching matches for {yesterday}...[/bold magenta]")
    
    matches = get_matches_for_date(yesterday)
    console.print(f"Found {len(matches)} ATP/WTA matches. Fetching stats...")
    
    for match in matches[:5]: # Testing first 5 to avoid spamming the terminal
        stats = get_match_stats(match['event_id'])
        if stats:
            console.print(f"[green]✓ Extracted stats for {match['winner']} vs {match['loser']}[/green]")
            # Example of how you would map SofaScore stats to Sackmann format:
            # w_ace = stats.get('home_Aces') # (Requires mapping logic based on who won)
        else:
            console.print(f"[yellow]⚠ No detailed stats available for {match['winner']} vs {match['loser']}[/yellow]")