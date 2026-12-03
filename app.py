import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cbb_pipeline import (
    FEATURES,
    build_matchups_with_elo,
    engineer_team_rolling_features,
    load_seasons,
)

st.set_page_config(page_title="NCAA D1 CBB Predictor", layout="wide")
st.markdown(
    """
    <style>
    [data-testid="stMetricValue"] {
        font-size: 1.6rem;
        white-space: normal;
        overflow-wrap: break-word;
    }
    [data-testid="stMetricDelta"] > div {
        white-space: normal;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Cached Data & Model Loaders (avoids rerunning on every widget click)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=21600, show_spinner="Downloading SportsDataverse seasons...")
def get_raw_data(seasons: tuple[int, ...]) -> pd.DataFrame:
    return load_seasons(list(seasons))


@st.cache_resource(ttl=21600, show_spinner="Engineering features and training models...")
def build_pipeline_artifacts(
    seasons: tuple[int, ...],
    test_season: int,
    ewm_span: int,
    min_games: int,
):
    raw = get_raw_data(seasons)
    rolled, latest_stats = engineer_team_rolling_features(raw, ewm_span=ewm_span)
    games, current_elos = build_matchups_with_elo(rolled)

    clean = games[
        (games["games_played_home"] >= min_games)
        & (games["games_played_away"] >= min_games)
    ].dropna(subset=FEATURES + ["point_margin", "home_win"])

    train = clean[clean["season"] < test_season]
    test = clean[clean["season"] == test_season]

    margin_model = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=50.0))])
    win_model = Pipeline([("scaler", StandardScaler()), ("logreg", LogisticRegression(C=0.5, max_iter=1000))])

    margin_model.fit(train[FEATURES], train["point_margin"])
    win_model.fit(train[FEATURES], train["home_win"])

    pred_margin = margin_model.predict(test[FEATURES])
    pred_prob = win_model.predict_proba(test[FEATURES])[:, 1]

    metrics = {
        "test_games": len(test),
        "mae": mean_absolute_error(test["point_margin"], pred_margin),
        "rmse": root_mean_squared_error(test["point_margin"], pred_margin),
        "accuracy": accuracy_score(test["home_win"], pred_prob >= 0.5),
        "brier": brier_score_loss(test["home_win"], pred_prob),
        "log_loss": log_loss(test["home_win"], pred_prob),
    }

    # Refit on all completed historical seasons for live predictions
    all_hist = clean[clean["season"] <= test_season]
    margin_model.fit(all_hist[FEATURES], all_hist["point_margin"])
    win_model.fit(all_hist[FEATURES], all_hist["home_win"])

    return latest_stats, current_elos, margin_model, win_model, metrics


def prob_to_american_odds(prob: float) -> str:
    def render_card(title: str, value_html: str, subtext: str = ""):
    st.markdown(
        f"""
        <div style="
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 10px;
            padding: 12px 14px;
            min-height: 115px;
        ">
            <div style="font-size: 0.85rem; opacity: 0.75; margin-bottom: 6px; line-height: 1.2;">
                {html.escape(title)}
            </div>
            <div style="font-size: 1.5rem; font-weight: 700; line-height: 1.25; white-space: normal; word-break: break-word;">
                {value_html}
            </div>
            <div style="font-size: 0.85rem; opacity: 0.8; margin-top: 6px; line-height: 1.25; white-space: normal;">
                {html.escape(subtext)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    """Convert win probability into fair American moneyline odds."""
    p = min(max(prob, 0.001), 0.999)
    if p >= 0.5:
        return f"{int(round(-100 * p / (1 - p)))}"
    return f"+{int(round(100 * (1 - p) / p))}"


def predict_by_id(
    h_row: pd.Series,
    a_row: pd.Series,
    current_elos: dict,
    margin_model: Pipeline,
    win_model: Pipeline,
    neutral_site: bool,
) -> tuple[float, float, pd.DataFrame]:
    """Predict margin & win probability using exact team rows."""
    h_elo = current_elos.get(h_row["team_id"], 1500.0)
    a_elo = current_elos.get(a_row["team_id"], 1500.0)

    X = pd.DataFrame([{
        "elo_diff": h_elo - a_elo,
        "off_eff_diff": h_row["roll_off_eff"] - a_row["roll_off_eff"],
        "def_eff_diff": h_row["roll_def_eff"] - a_row["roll_def_eff"],
        "efg_diff": h_row["roll_efg_pct"] - a_row["roll_efg_pct"],
        "tov_diff": h_row["roll_tov_rate"] - a_row["roll_tov_rate"],
        "oreb_diff": h_row["roll_oreb_rate"] - a_row["roll_oreb_rate"],
        "ftr_diff": h_row["roll_ft_rate"] - a_row["roll_ft_rate"],
        "pace_avg": 0.5 * (h_row["roll_poss"] + a_row["roll_poss"]),
        "is_home_court": 0 if neutral_site else 1,
    }])

    pred_spread = float(margin_model.predict(X)[0])
    home_win_prob = float(win_model.predict_proba(X)[0, 1])

    comparison = pd.DataFrame({
        "Metric": [
            "Elo Rating",
            "Off. Efficiency (pts/100)",
            "Def. Efficiency (pts/100)",
            "Effective FG%",
            "Turnover Rate",
            "Off. Rebound Rate",
            "Free-Throw Rate",
            "Avg Pace (poss/game)",
            "Games Played",
        ],
        h_row["team_name"]: [
            round(h_elo, 1),
            round(h_row["roll_off_eff"], 1),
            round(h_row["roll_def_eff"], 1),
            f"{h_row['roll_efg_pct']:.1%}",
            f"{h_row['roll_tov_rate']:.1%}",
            f"{h_row['roll_oreb_rate']:.1%}",
            f"{h_row['roll_ft_rate']:.1%}",
            round(h_row["roll_poss"], 1),
            int(h_row["games_played"]),
        ],
        a_row["team_name"]: [
            round(a_elo, 1),
            round(a_row["roll_off_eff"], 1),
            round(a_row["roll_def_eff"], 1),
            f"{a_row['roll_efg_pct']:.1%}",
            f"{a_row['roll_tov_rate']:.1%}",
            f"{a_row['roll_oreb_rate']:.1%}",
            f"{a_row['roll_ft_rate']:.1%}",
            round(a_row["roll_poss"], 1),
            int(a_row["games_played"]),
        ],
    })
    return pred_spread, home_win_prob, comparison


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.title("NCAA Division I Basketball Predictor")
st.caption("SportsDataverse box scores • Pre-game EWMA Four Factors + Elo • Ridge & Logistic Regression")

with st.sidebar:
    st.header("Model Settings")
    current_season = st.selectbox("Active Season", options=[2027, 2026], index=0)
    ewm_span = st.slider("Rolling EWMA Span (games)", min_value=5, max_value=20, value=10)
    min_games = st.slider("Min Games Filter (Training)", min_value=3, max_value=10, value=5)

    if st.button("Refresh Latest Data", use_container_width=True):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

seasons_to_load = (2022, 2023, 2024, 2025, 2026, 2027)
latest_stats, current_elos, margin_model, win_model, metrics = build_pipeline_artifacts(
    seasons=seasons_to_load,
    test_season=2026,
    ewm_span=ewm_span,
    min_games=min_games,
)

# Filter active-season teams with valid rolling stats
pool = (
    latest_stats[latest_stats["season"] == current_season]
    .dropna(subset=["roll_off_eff", "roll_def_eff", "roll_efg_pct", "roll_poss"])
    .copy()
)
pool["elo"] = pool["team_id"].map(lambda tid: current_elos.get(tid, 1500.0))
pool["net_eff"] = pool["roll_off_eff"] - pool["roll_def_eff"]
pool = pool.sort_values("team_name").reset_index(drop=True)

# Disambiguate rare duplicate display names
name_counts = pool["team_name"].value_counts()
pool["label"] = pool.apply(
    lambda r: f"{r['team_name']} ({r['team_id']})" if name_counts[r["team_name"]] > 1 else r["team_name"],
    axis=1,
)
label_to_row = {row["label"]: row for _, row in pool.iterrows()}
team_labels = sorted(label_to_row.keys())


# ---------------------------------------------------------------------------
# Main Interface Tabs
# ---------------------------------------------------------------------------
tab_matchup, tab_rankings, tab_backtest = st.tabs(
    ["Matchup Predictor", "Power Rankings", "Backtest Performance"]
)

with tab_matchup:
    col_a, col_b, col_c = st.columns([2, 2, 1])
    default_home = team_labels.index("Tennessee") if "Tennessee" in team_labels else 0
    default_away = team_labels.index("Kentucky") if "Kentucky" in team_labels else min(1, len(team_labels) - 1)

    with col_a:
        home_label = st.selectbox("Home Team", team_labels, index=default_home)
    with col_b:
        away_label = st.selectbox("Away Team", team_labels, index=default_away)
    with col_c:
        st.write("")  # Vertical alignment spacer
        neutral_site = st.toggle("Neutral Court", value=False)

    if home_label == away_label:
        st.warning("Select two different teams to generate a projection.")
    else:
        h_row = label_to_row[home_label]
        a_row = label_to_row[away_label]
        pred_spread, home_prob, comp_df = predict_by_id(
            h_row, a_row, current_elos, margin_model, win_model, neutral_site
        )
        away_prob = 1.0 - home_prob

        fav_team = h_row["team_name"] if pred_spread >= 0 else a_row["team_name"]
        fair_line = f"{fav_team} -{abs(pred_spread):.1f}"

        fav_team = h_row["team_name"] if pred_spread >= 0 else a_row["team_name"]
        spread_num = "PK" if abs(pred_spread) < 0.05 else f"-{abs(pred_spread):.1f}"
        spread_html = (
            f'<span style="font-size: 1.0rem; font-weight: 600;">{html.escape(fav_team)}</span> '
            f'<span style="font-size: 1.55rem; font-weight: 700;">{spread_num}</span>'
        )
        venue_html = (
            '<span style="font-size: 1.1rem; font-weight: 600;">Neutral Site</span>'
            if neutral_site
            else f'<span style="font-size: 1.1rem; font-weight: 600;">At {html.escape(h_row["team_name"])}</span>'
        )

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_card("Projected Fair Spread", spread_html, "Point margin projection")
        with m2:
            render_card(
                f"{h_row['team_name']} Win Prob",
                f"{home_prob:.1%}",
                f"Fair ML {prob_to_american_odds(home_prob)}",
            )
        with m3:
            render_card(
                f"{a_row['team_name']} Win Prob",
                f"{away_prob:.1%}",
                f"Fair ML {prob_to_american_odds(away_prob)}",
            )
        with m4:
            render_card("Venue", venue_html)
        m1.metric("Projected Fair Spread", fair_line)
        m2.metric(
            f"{h_row['team_name']} Win Prob",
            f"{home_prob:.1%}",
            delta=f"Fair ML {prob_to_american_odds(home_prob)}",
            delta_color="off",
        )
        m3.metric(
            f"{a_row['team_name']} Win Prob",
            f"{away_prob:.1%}",
            delta=f"Fair ML {prob_to_american_odds(away_prob)}",
            delta_color="off",
        )
        m4.metric("Venue", "Neutral Site" if neutral_site else f"At {h_row['team_name']}")

        st.write(f"**Win Probability Split ({h_row['team_name']} vs. {a_row['team_name']})**")
        st.progress(min(max(home_prob, 0.0), 1.0))

        st.subheader("Pre-Game Stat Comparison")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

with tab_rankings:
    st.subheader(f"{current_season} Season Power Rankings")
    min_gp_rank = st.slider("Minimum Games Played", 1, 15, 3)

    ranked = (
        pool[pool["games_played"] >= min_gp_rank]
        .sort_values("elo", ascending=False)
        .reset_index(drop=True)
    )
    ranked.index = ranked.index + 1  # 1-based rank

    display_cols = ranked[
        ["team_name", "games_played", "elo", "net_eff", "roll_off_eff", "roll_def_eff", "roll_poss"]
    ].rename(
        columns={
            "team_name": "Team",
            "games_played": "GP",
            "elo": "Elo",
            "net_eff": "Net Eff",
            "roll_off_eff": "Off Eff",
            "roll_def_eff": "Def Eff",
            "roll_poss": "Pace",
        }
    )
    st.dataframe(
        display_cols.style.format({
            "Elo": "{:.1f}",
            "Net Eff": "{:+.1f}",
            "Off Eff": "{:.1f}",
            "Def Eff": "{:.1f}",
            "Pace": "{:.1f}",
        }),
        use_container_width=True,
        height=600,
    )

with tab_backtest:
    st.subheader("Walk-Forward Out-of-Sample Evaluation (2026 Season)")
    st.caption(f"Trained strictly on 2022–2025 seasons • Evaluated on {metrics['test_games']:,} games")

    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("Margin MAE", f"{metrics['mae']:.2f} pts")
    b2.metric("Margin RMSE", f"{metrics['rmse']:.2f} pts")
    b3.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    b4.metric("Brier Score", f"{metrics['brier']:.4f}")
    b5.metric("Log Loss", f"{metrics['log_loss']:.4f}")
