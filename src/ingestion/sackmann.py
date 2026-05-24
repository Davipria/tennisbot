import os
import requests
import pandas as pd
from pathlib import Path
from rich.console import Console

# Initialize Rich for clean terminal output
console = Console()

# Dynamically resolve the project root directory
# This ensures it works no matter where you run the script from
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Ensure the data directories exist
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Sackmann's raw GitHub URLs
ATP_BASE_URL = "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master/"
WTA_BASE_URL = "https://raw.githubusercontent.com/JeffSackmann/tennis_wta/master/"

def fetch_season_data(year: int, tour: str = "atp"):
    """
    Fetches a single season's match data from GitHub and saves it locally.
    """
    tour_lower = tour.lower()
    filename = f"{tour_lower}_matches_{year}.csv"
    base_url = ATP_BASE_URL if tour_lower == "atp" else WTA_BASE_URL
    url = f"{base_url}{filename}"
    
    save_path = RAW_DATA_DIR / filename
    
    with console.status(f"[cyan]Downloading {tour.upper()} {year} data...[/cyan]"):
        response = requests.get(url)
        
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                f.write(response.content)
            console.print(f"[bold green]✓ Success:[/bold green] Saved {filename} ({len(response.content) // 1024} KB)")
            return True
        else:
            console.print(f"[bold red]✗ Error:[/bold red] Failed to download {filename} (HTTP {response.status_code})")
            return False

def build_master_dataset(start_year: int, end_year: int, tour: str = "atp"):
    """
    Downloads multiple years and compiles them into a single Parquet file for blazing fast reads.
    """
    console.print(f"[bold magenta]Initializing {tour.upper()} Data Pull ({start_year}-{end_year})...[/bold magenta]")
    
    dataframes = []
    
    for year in range(start_year, end_year + 1):
        success = fetch_season_data(year, tour)
        if success:
            # Read the downloaded CSV into pandas
            csv_path = RAW_DATA_DIR / f"{tour.lower()}_matches_{year}.csv"
            # Explicitly treat seed columns as strings to avoid PyArrow mixed-type crashes
            df = pd.read_csv(csv_path, dtype={
                'winner_seed': str, 
                'loser_seed': str,
                'winner_entry': str,
                'loser_entry': str
            })
            dataframes.append(df)
            
    if dataframes:
        console.print("[cyan]Compiling master dataframe...[/cyan]")
        master_df = pd.concat(dataframes, ignore_index=True)
        
        # Save as Parquet (much faster and smaller than CSV for the simulator to read)
        parquet_path = RAW_DATA_DIR / f"{tour.lower()}_master_{start_year}_{end_year}.parquet"
        master_df.to_parquet(parquet_path, index=False)
        console.print(f"[bold green]✓ Master dataset created:[/bold green] {parquet_path.name} ({len(master_df)} matches)")
    else:
        console.print("[bold red]No data downloaded. Master dataset creation aborted.[/bold red]")

if __name__ == "__main__":
    # Pulling the last 5 years of ATP and WTA data.
    build_master_dataset(start_year=2019, end_year=2024, tour="atp")
    build_master_dataset(start_year=2019, end_year=2024, tour="wta")