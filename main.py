import typer
import random
import requests
import time
import pandas as pd
from datetime import datetime
from rich.console import Console
from rich.table import Table
from src.config import PROJECT_ROOT, TOURS
from src.models.montecarlo import TennisSimulator

app = typer.Typer()
console = Console()

SCHEDULE_API = "https://api.sofascore.com/api/v1/sport/tennis/scheduled-events/{date}"
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}

# --- UTILS ---

def determine_surface(tournament: str) -> str:
    t = tournament.lower()
    grass = ["wimbledon", "halle", "queen", "stuttgart", "eastbourne", "mallorca", "hertogenbosch", "newport"]
    clay = ["roland garros", "french open", "madrid", "rome", "monte carlo", "barcelona", "munich", "buenos aires", "bucharest", "houston", "santiago", "geneva", "umag", "hamburg", "bastad", "kitzbuhel", "marrakech", "rio", "estoril", "cordoba", "gstaad"]
    if any(g in t for g in grass): return "Grass"
    if any(c in t for c in clay): return "Clay"
    return "Hard"

def get_best_of(tour: str, tournament: str) -> int:
    if tour.lower() == "atp":
        if any(s in tournament.lower() for s in ["wimbledon", "roland garros", "french open", "us open", "australian open"]):
            return 5
    return 3

# --- SIMULATION MODES ---

def run_manual_mode():
    p1 = typer.prompt("Player 1 Name")
    p2 = typer.prompt("Player 2 Name")
    tour = "atp" if typer.prompt("Tour (1: ATP, 2: WTA)", type=int, default=1) == 1 else "wta"
    tournament = typer.prompt("Tournament", default="Default")
    market_choice = typer.prompt("Market (1: Tot Aces, 2: P1 Aces, 3: P2 Aces, 4: Tot DF, 5: P1 DF, 6: P2 DF, 7: Tot Breaks, 8: P1 Breaks, 9: P2 Breaks, 10: All)", type=int)
    best_of = typer.prompt("Best of (3 or 5)", type=int, default=3)

    line, odds_over, odds_under = 0.0, 0.0, 0.0
    if 1 <= market_choice <= 9:
        line = typer.prompt("Line", type=float)
        odds_over = typer.prompt("Odds Over", type=float)
        odds_under = typer.prompt("Odds Under", type=float)

    surface = determine_surface(tournament)
    console.print(f"\n[bold magenta]Simulating {p1} vs {p2} ({surface})[/bold magenta]\n")
    
    try:
        sim = TennisSimulator(tour=tour, surface=surface, tournament=tournament)
        results = [sim.run_match_simulation(p1, p2, best_of=best_of) for _ in range(10000)]
        if market_choice == 10: print_all_projections(p1, p2, results, 10000)
        else: print_market_edge(market_choice, results, 10000, line, odds_over, odds_under)
    except Exception as e:
        console.print(f"[bold red]Error: {e}[/bold red]")

def get_todays_matches(tour_choice: int):
    today_str = datetime.now().strftime('%Y-%m-%d')
    resp = requests.get(SCHEDULE_API.format(date=today_str), headers=HEADERS)
    if resp.status_code != 200:
        return [], today_str

    events = resp.json().get('events', [])
    valid_categories = ['ATP'] if tour_choice == 1 else (['WTA'] if tour_choice == 2 else ['ATP', 'WTA'])
    valid_matches = []
    
    for event in events:
        category_name = event.get('tournament', {}).get('category', {}).get('name', '')
        status = event.get('status', {}).get('type')
        tournament_name = event.get('tournament', {}).get('name', '').lower()
        home_name = event.get('homeTeam', {}).get('name', '')
        away_name = event.get('awayTeam', {}).get('name', '')
        
        # --- NEW: DOUBLES FILTER ---
        if 'doubles' in tournament_name or ' / ' in home_name or ' / ' in away_name:
            continue
        
        # We want ATP/WTA matches that have NOT finished yet AND match the selected tour
        if category_name in valid_categories and status != 'finished':
            valid_matches.append({
                'p1': home_name,
                'p2': away_name,
                'tour': category_name.lower(),
                'tournament': event['tournament']['name']
            })
            
    return valid_matches, today_str

def run_auto_today_mode():
    tour_choice = typer.prompt("Predict for (1: ATP, 2: WTA, 3: Both)", type=int, default=3)
    matches, today_str = get_todays_matches(tour_choice)

    if not matches: return console.print("[yellow]No upcoming matches found.[/yellow]")

    excel_data = []
    for m in matches:
        p1, p2, tour, tournament = m['p1'], m['p2'], m['tour'], m['tournament']
        surface, best_of = determine_surface(tournament), get_best_of(tour, tournament)
        
        console.print(f"\n[bold magenta]{p1} vs {p2}[/bold magenta] ({tour.upper()} {tournament})")
        try:
            sim = TennisSimulator(tour=tour, surface=surface, tournament=tournament)
            results = [sim.run_match_simulation(p1, p2, best_of=best_of) for _ in range(10000)]
            print_all_projections(p1, p2, results, 10000)
            
            res_avg = {k: sum(r[k] for r in results)/10000 for k in results[0].keys()}
            excel_data.append({"Tour": tour.upper(), "Tournament": tournament, "Surface": surface, "P1": p1, "P2": p2, **{k: round(v, 2) for k, v in res_avg.items()}})
        except Exception as e:
            console.print(f"[red]Error simulating {p1} vs {p2}: {e}[/red]")
            continue

    if excel_data:
        pd.DataFrame(excel_data).to_excel(f"projections_{today_str}.xlsx", index=False)
        console.print(f"\n[bold green]✅ Saved to projections_{today_str}.xlsx[/bold green]")

# --- DISPLAY ---

def print_all_projections(p1, p2, results, runs):
    avgs = {k: sum(r[k] for r in results)/runs for k in results[0].keys()}
    table = Table(title=f"AI Projections ({runs:,} runs)")
    table.add_column("Stat", style="cyan"); table.add_column("Avg", style="magenta", justify="center")
    for k, v in avgs.items(): table.add_row(k.replace('_', ' ').title(), f"{v:.2f}")
    console.print(table)

def print_market_edge(choice, results, runs, line, odds_over, odds_under):
    keys = {1: "total_aces", 2: "p1_aces", 3: "p2_aces", 4: "total_dfs", 5: "p1_dfs", 6: "p2_dfs", 7: "total_breaks", 8: "p1_breaks", 9: "p2_breaks"}
    vals = [r.get(keys[choice], r.get("p1_dfs", 0) + r.get("p2_dfs", 0) if choice == 4 else 0) for r in results]
    prob_over = sum(1 for v in vals if v > line) / runs
    prob_under = sum(1 for v in vals if v < line) / runs
    
    table = Table(title="Market Analysis")
    table.add_column("Bet"); table.add_column("Model %"); table.add_column("EV")
    for label, prob, odds in [("OVER", prob_over, odds_over), ("UNDER", prob_under, odds_under)]:
        ev = (prob * odds) - 1
        table.add_row(label, f"{prob*100:.1f}%", f"{'[green]' if ev > 0 else '[red]'}{ev*100:.2f}%")
    console.print(table)

@app.command()
def start():
    console.print("\n[bold cyan]🎾 Tennis ML Simulator 🎾[/bold cyan]")
    choice = typer.prompt("1: Manual, 2: Today's matches", type=int)
    run_manual_mode() if choice == 1 else run_auto_today_mode()

if __name__ == "__main__":
    app()
