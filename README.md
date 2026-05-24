# 🎾 AI Tennis Predictor & ML Simulator

A high-fidelity quantitative engine designed to predict professional tennis outcomes (ATP/WTA) using Machine Learning (LightGBM), Target Chaining, and Monte Carlo simulations.

## 🚀 Key Features

- **Dual-Factor Clutch Logic**: Models both Server pressure (Break Points Saved) and Returner offensive pressure (Break Points Converted).
- **Surface-Specific EMAs**: Tracks player performance independently across Hard, Clay, and Grass courts using Exponential Moving Averages.
- **Target Chaining**: Captures the "Risk/Reward" physics of tennis by using predicted 1st Serve In % as a feature for all other stats (Wins, Aces, DFs).
- **Optuna Optimization**: Automatically tunes LightGBM hyperparameters using Time-Series Cross-Validation to ensure model accuracy.
- **Monte Carlo Engine**: Runs 10,000+ match simulations per matchup to calculate "True Averages" and betting edges.
- **SofaScore Integration**: Automatically fetches today's scheduled matches for rapid, automated projections.

## 📂 Project Structure

```text
Tennis/
├── main.py                 # Primary entry point (CLI Interface)
├── src/
│   ├── config.py           # Centralized paths and hyperparameters
│   ├── features/
│   │   ├── engineer.py     # Updates player profiles (EMAs & Clutch)
│   │   └── player_utils.py # Shared logic for stats calculation
│   ├── ingestion/          # Data fetching scripts (SofaScore/Sackmann)
│   └── models/
│       ├── train_ml.py     # ML Model training & hyperparameter tuning
│       └── montecarlo.py   # Simulation engine logic
├── data/
│   ├── raw/                # Raw CSV/Parquet match history
│   └── features/           # Generated player profiles (JSON)
└── models/                 # Trained LightGBM binaries (.joblib)
```

## 🛠 Installation

1. **Clone the repository** and navigate to the project root.
2. **Install dependencies**:
   ```bash
   pip install pandas numpy lightgbm joblib optuna scikit-learn typer rich requests openpyxl
   ```

## 📖 Usage

### 1. Update Player Data
To recalculate player form and clutch factors without retraining the models:
```bash
python -m src.features.engineer
```

### 2. Train ML Models
To optimize hyperparameters and train the LightGBM models (Run this periodically):
```bash
python -m src.models.train_ml
```

### 3. Run Projections
Launch the interactive CLI to predict specific matchups or auto-predict today's schedule:
```bash
python main.py
```

## 📊 Market Coverage
The simulator provides projections for:
- **Total Aces** (Match, P1, P2)
- **Total Double Faults** (Match, P1, P2)
- **Breaks of Serve** (Match, P1, P2)
- **Match Winner** (Derived from simulation runs)
