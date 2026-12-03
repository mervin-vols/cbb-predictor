import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# 1. Data Ingestion (SportsDataverse Parquet Releases)
# ---------------------------------------------------------------------------
BOX_URL = (
    "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
    "espn_mens_college_basketball_team_boxscores/team_box_{season}.parquet"
)
SCHED_URL = (
    "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
    "espn_mens_college_basketball_schedules/mbb_schedule_{season}.parquet"
)


def load_seasons(seasons: list[int]) -> pd.DataFrame:
    """Load team box scores and attach neutral_site flags from schedules."""
    box_frames, sched_frames = [], []
    for season in seasons:
        b = pd.read_parquet(BOX_URL.format(season=season))
        s = pd.read_parquet(SCHED_URL.format(season=season))
        box_frames.append(b)
        sched_frames.append(s[["game_id", "neutral_site"]].drop_duplicates("game_id"))

    box = pd.concat(box_frames, ignore_index=True)
    sched = pd.concat(sched_frames, ignore_index=True)

    df = box.merge(sched, on="game_id", how="left")
    df["neutral_site"] = df["neutral_site"].fillna(False).astype(bool)
    df["game_date"] = pd.to_datetime(df["game_date"])

    # Coerce key box-score columns to numeric
    num_cols = [
        "team_score",
        "field_goals_made",
        "field_goals_attempted",
        "three_point_field_goals_made",
        "free_throws_attempted",
        "offensive_rebounds",
        "defensive_rebounds",
        "total_turnovers",
    ]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Keep only completed games with exactly 1 home row and 1 away row
    df = df[df["team_home_away"].isin(["home", "away"])].dropna(subset=["team_score", "field_goals_attempted"])
    valid_games = df.groupby("game_id")["team_home_away"].nunique()
    valid_ids = valid_games[valid_games == 2].index
    df = df[df["game_id"].isin(valid_ids)].copy()

    # Self-join on game_id to pair each team's row with its opponent's box score
    opp = df[
        [
            "game_id",
            "team_id",
            "team_home_away",
            "team_score",
            "field_goals_attempted",
            "offensive_rebounds",
            "defensive_rebounds",
            "total_turnovers",
            "free_throws_attempted",
        ]
    ].rename(
        columns={
            "team_id": "opp_team_id",
            "team_home_away": "opp_home_away",
            "team_score": "opp_score",
            "field_goals_attempted": "opp_fga",
            "offensive_rebounds": "opp_oreb",
            "defensive_rebounds": "opp_dreb",
            "total_turnovers": "opp_tov",
            "free_throws_attempted": "opp_fta",
        }
    )

    paired = df.merge(opp, on="game_id", how="inner")
    paired = paired[paired["team_home_away"] != paired["opp_home_away"]].copy()
    return paired


# ---------------------------------------------------------------------------
# 2. Per-Game Efficiency, Four Factors & Leak-Free Rolling Features
# ---------------------------------------------------------------------------
def engineer_team_rolling_features(df: pd.DataFrame, ewm_span: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-game metrics and strictly pre-game shifted EWMA stats."""
    df = df.sort_values(["season", "game_date", "game_id"]).copy()

    # College basketball possession estimate (0.475 FTA weight)
    team_poss = (
        df["field_goals_attempted"]
        - df["offensive_rebounds"]
        + df["total_turnovers"]
        + 0.475 * df["free_throws_attempted"]
    )
    opp_poss = (
        df["opp_fga"] - df["opp_oreb"] + df["opp_tov"] + 0.475 * df["opp_fta"]
    )
    df["poss"] = (0.5 * (team_poss + opp_poss)).clip(lower=40.0)

    df["off_eff"] = 100.0 * df["team_score"] / df["poss"]
    df["def_eff"] = 100.0 * df["opp_score"] / df["poss"]
    df["efg_pct"] = (
        df["field_goals_made"] + 0.5 * df["three_point_field_goals_made"]
    ) / df["field_goals_attempted"].replace(0, np.nan)
    df["tov_rate"] = df["total_turnovers"] / df["poss"]
    df["oreb_rate"] = df["offensive_rebounds"] / (
        df["offensive_rebounds"] + df["opp_dreb"]
    ).replace(0, np.nan)
    df["ft_rate"] = df["free_throws_attempted"] / df["field_goals_attempted"].replace(0, np.nan)

    stat_cols = ["off_eff", "def_eff", "efg_pct", "tov_rate", "oreb_rate", "ft_rate", "poss"]
    grp = df.groupby(["season", "team_id"], sort=False)

    # Pre-game rolling stats (shift(1) ensures current game is excluded)
    df["games_played"] = grp.cumcount()
    for col in stat_cols:
        df[f"roll_{col}"] = grp[col].transform(
            lambda s: s.ewm(span=ewm_span, min_periods=1).mean().shift(1)
        )

    # Also store each team's latest post-game snapshot for future predictions
    latest_rows = []
    for (season, team_id), g in df.groupby(["season", "team_id"]):
        snap = {
            "season": season,
            "team_id": team_id,
            "team_name": g["team_short_display_name"].iloc[-1]
            if "team_short_display_name" in g.columns
            else str(team_id),
            "games_played": len(g),
        }
        for col in stat_cols:
            snap[f"roll_{col}"] = g[col].ewm(span=ewm_span, min_periods=1).mean().iloc[-1]
        latest_rows.append(snap)
    latest_stats = pd.DataFrame(latest_rows)

    return df, latest_stats


# ---------------------------------------------------------------------------
# 3. Matchup Table & Chronological Elo Engine
# ---------------------------------------------------------------------------
def build_matchups_with_elo(
    df: pd.DataFrame, k_factor: float = 20.0, hca_elo: float = 100.0, revert: float = 0.30
) -> tuple[pd.DataFrame, dict]:
    """Pivot to one row per game and compute pre-game Elo ratings."""
    keep_cols = [
        "game_id",
        "season",
        "game_date",
        "neutral_site",
        "team_id",
        "team_score",
        "games_played",
        "roll_off_eff",
        "roll_def_eff",
        "roll_efg_pct",
        "roll_tov_rate",
        "roll_oreb_rate",
        "roll_ft_rate",
        "roll_poss",
    ]
    home = df[df["team_home_away"] == "home"][keep_cols].copy()
    away = df[df["team_home_away"] == "away"][keep_cols].copy()

    games = home.merge(
        away.drop(columns=["season", "game_date", "neutral_site"]),
        on="game_id",
        suffixes=("_home", "_away"),
    ).sort_values(["season", "game_date", "game_id"]).reset_index(drop=True)

    # Chronological Elo updates (pre-game values logged before each update)
    elos: dict = {}
    prev_season = None
    home_elo_pre, away_elo_pre = [], []

    for row in games.itertuples(index=False):
        if prev_season is not None and row.season != prev_season:
            # Regress ratings toward 1500 between seasons due to roster turnover
            elos = {tid: (1.0 - revert) * r + revert * 1500.0 for tid, r in elos.items()}
        prev_season = row.season

        h_elo = elos.get(row.team_id_home, 1500.0)
        a_elo = elos.get(row.team_id_away, 1500.0)
        home_elo_pre.append(h_elo)
        away_elo_pre.append(a_elo)

        hca = 0.0 if row.neutral_site else hca_elo
        exp_home = 1.0 / (1.0 + 10.0 ** ((a_elo - (h_elo + hca)) / 400.0))

        margin = row.team_score_home - row.team_score_away
        actual_home = 1.0 if margin > 0 else 0.0
        elo_diff_winner = (h_elo + hca - a_elo) if margin > 0 else (a_elo - (h_elo + hca))
        mov_mult = np.log(abs(margin) + 1.0) * (2.2 / (elo_diff_winner * 0.001 + 2.2))

        delta = k_factor * mov_mult * (actual_home - exp_home)
        elos[row.team_id_home] = h_elo + delta
        elos[row.team_id_away] = a_elo - delta

    games["elo_home"] = home_elo_pre
    games["elo_away"] = away_elo_pre

    # Matchup differentials (Home minus Away)
    games["elo_diff"] = games["elo_home"] - games["elo_away"]
    games["off_eff_diff"] = games["roll_off_eff_home"] - games["roll_off_eff_away"]
    games["def_eff_diff"] = games["roll_def_eff_home"] - games["roll_def_eff_away"]
    games["efg_diff"] = games["roll_efg_pct_home"] - games["roll_efg_pct_away"]
    games["tov_diff"] = games["roll_tov_rate_home"] - games["roll_tov_rate_away"]
    games["oreb_diff"] = games["roll_oreb_rate_home"] - games["roll_oreb_rate_away"]
    games["ftr_diff"] = games["roll_ft_rate_home"] - games["roll_ft_rate_away"]
    games["pace_avg"] = 0.5 * (games["roll_poss_home"] + games["roll_poss_away"])
    games["is_home_court"] = (~games["neutral_site"]).astype(int)

    # Targets
    games["point_margin"] = games["team_score_home"] - games["team_score_away"]
    games["home_win"] = (games["point_margin"] > 0).astype(int)

    return games, elos


# ---------------------------------------------------------------------------
# 4. Train, Backtest & Predict
# ---------------------------------------------------------------------------
FEATURES = [
    "elo_diff",
    "off_eff_diff",
    "def_eff_diff",
    "efg_diff",
    "tov_diff",
    "oreb_diff",
    "ftr_diff",
    "pace_avg",
    "is_home_court",
]


def train_and_evaluate(games: pd.DataFrame, test_season: int = 2026, min_games: int = 5):
    """Walk-forward split: train on seasons prior to test_season, evaluate on test_season."""
    clean = games[
        (games["games_played_home"] >= min_games)
        & (games["games_played_away"] >= min_games)
    ].dropna(subset=FEATURES + ["point_margin", "home_win"])

    train = clean[clean["season"] < test_season]
    test = clean[clean["season"] == test_season]

    margin_model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=50.0)),
    ])
    win_model = Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(C=0.5, max_iter=1000)),
    ])

    margin_model.fit(train[FEATURES], train["point_margin"])
    win_model.fit(train[FEATURES], train["home_win"])

    pred_margin = margin_model.predict(test[FEATURES])
    pred_prob = win_model.predict_proba(test[FEATURES])[:, 1]

    print(f"=== Out-of-Sample Backtest ({test_season} Season, n={len(test)} games) ===")
    print(f"Point Margin MAE  : {mean_absolute_error(test['point_margin'], pred_margin):.2f} pts")
    print(f"Point Margin RMSE : {root_mean_squared_error(test['point_margin'], pred_margin):.2f} pts")
    print(f"Win Prob Accuracy : {accuracy_score(test['home_win'], pred_prob >= 0.5):.3%}")
    print(f"Win Prob Brier    : {brier_score_loss(test['home_win'], pred_prob):.4f}")
    print(f"Win Prob Log Loss : {log_loss(test['home_win'], pred_prob):.4f}")

    # Refit on all completed seasons up through test_season for live projections
    all_hist = clean[clean["season"] <= test_season]
    margin_model.fit(all_hist[FEATURES], all_hist["point_margin"])
    win_model.fit(all_hist[FEATURES], all_hist["home_win"])
    return margin_model, win_model


def predict_matchup(
    home_team: str,
    away_team: str,
    latest_stats: pd.DataFrame,
    current_elos: dict,
    margin_model: Pipeline,
    win_model: Pipeline,
    season: int = 2027,
    neutral_site: bool = False,
) -> dict:
    """Predict spread (Home - Away) and win probability for a current-season matchup."""
    pool = latest_stats[latest_stats["season"] == season]
    h = pool[pool["team_name"].str.contains(home_team, case=False, na=False)].iloc[0]
    a = pool[pool["team_name"].str.contains(away_team, case=False, na=False)].iloc[0]

    row = pd.DataFrame([{
        "elo_diff": current_elos.get(h["team_id"], 1500.0) - current_elos.get(a["team_id"], 1500.0),
        "off_eff_diff": h["roll_off_eff"] - a["roll_off_eff"],
        "def_eff_diff": h["roll_def_eff"] - a["roll_def_eff"],
        "efg_diff": h["roll_efg_pct"] - a["roll_efg_pct"],
        "tov_diff": h["roll_tov_rate"] - a["roll_tov_rate"],
        "oreb_diff": h["roll_oreb_rate"] - a["roll_oreb_rate"],
        "ftr_diff": h["roll_ft_rate"] - a["roll_ft_rate"],
        "pace_avg": 0.5 * (h["roll_poss"] + a["roll_poss"]),
        "is_home_court": 0 if neutral_site else 1,
    }])

    pred_spread = float(margin_model.predict(row)[0])
    home_win_prob = float(win_model.predict_proba(row)[0, 1])

    return {
        "home_team": h["team_name"],
        "away_team": a["team_name"],
        "neutral_site": neutral_site,
        "projected_margin_home": round(pred_spread, 2),
        "home_win_prob": round(home_win_prob, 4),
        "away_win_prob": round(1.0 - home_win_prob, 4),
    }


if __name__ == "__main__":
    # Load 2022-2026 for training/backtesting plus 2027 (current 2026-27 season)
    raw = load_seasons([2022, 2023, 2024, 2025, 2026, 2027])
    rolled, latest_stats = engineer_team_rolling_features(raw, ewm_span=10)
    games, current_elos = build_matchups_with_elo(rolled)

    margin_model, win_model = train_and_evaluate(games, test_season=2026)

    # Example current-season projection
    result = predict_matchup(
        home_team="Tennessee",
        away_team="Kentucky",
        latest_stats=latest_stats,
        current_elos=current_elos,
        margin_model=margin_model,
        win_model=win_model,
        season=2027,
        neutral_site=False,
    )
    print("\nMatchup Projection:", result)
