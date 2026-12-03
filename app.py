import html
from datetime import datetime
from zoneinfo import ZoneInfo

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


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_data(ttl=21600, show_spinner="Downloading SportsDataverse seasons...")
def get_raw_data(seasons: tuple[int, ...]) -> pd.DataFrame:
    return load_seasons(list(seasons))


@st.cache_data(ttl=21600, show_spinner="Loading NCAA D1 schedule...")
def load_mbb_schedule(season: int) -> pd.DataFrame:
    url = (
        "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
        f"espn_mens_college_basketball_schedules/mbb_schedule_{season}.parquet"
    )
    sched = pd.read_parquet(url)

    # Normalize tip-off timestamp and slate date to US Eastern Time
    if "game_date_time" in sched.columns:
        dt = pd.to_datetime(sched["game_date_time"], errors="coerce", utc=True)
        sched["tipoff_et"] = dt.dt.tz_convert("America/New_York")
        sched["slate_date"] = sched["tipoff_et"].dt.date
    elif "game_date" in sched.columns:
        sched["tipoff_et"] = pd.NaT
        sched["slate_date"] = pd.to_datetime(sched["game_date"], errors="coerce").dt.date
    else:
        dt = pd.to_datetime(sched["date"], errors="coerce", utc=True)
        sched["tipoff_et"] = dt.dt.tz_convert("America/New_York")
        sched["slate_date"] = sched["tipoff_et"].dt.date

    home_id_col = "home_id" if "home_id" in sched.columns else "home_team_id"
    away_id_col = "away_id" if "away_id" in sched.columns else "away_team_id"
    sched["home_id_int"] = pd.to_numeric(sched[home_id_col], errors="coerce").astype("Int64")
    sched["away_id_int"] = pd.to_numeric(sched[away_id_col], errors="coerce").astype("Int64")

    if "neutral_site" in sched.columns:
        sched["is_neutral"] = sched["neutral_site"].fillna(False).astype(bool)
    else:
        sched["is_neutral"] = False

    return sched


@st.cache_resource(ttl=21600, show_spinner="Engineering features and training models...")
def build_pipeline_artifacts(
    seasons: tuple[int, ...],
    test_season: int,
    ewm_span: int,
    min_games: int,
):
    raw = get_raw_data(seasons)
    latest_date = pd.to_datetime(raw["game_date"]).max()
    rolled, latest_stats = engineer_team_rolling_features(raw, ewm_span=ewm_span)
    games, current_elos = build_matchups_with_elo(rolled)

    clean = games[
        (games["games_played_home"] >= min_games)
        & (games["games_played_away"] >= min_games)
    ].dropna(subset=FEATURES + ["point_margin", "home_win"])

    train = clean[clean["season"] < test_season]
    test = clean[clean["season"] == test_season]

    margin_model = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=50.0))])
    win_model = Pipeline(
        [("scaler", StandardScaler()), ("logreg", LogisticRegression(C=0.5, max_iter=1000))]
    )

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

    return latest_stats, current_elos, margin_model, win_model, metrics, latest_date


# ---------------------------------------------------------------------------
# Prediction & UI Helpers
# ---------------------------------------------------------------------------
def prob_to_american_odds(prob: float) -> str:
    """Convert win probability into fair American moneyline odds."""
    p = min(max(prob, 0.001), 0.999)
    if p >= 0.5:
        return f"{int(round(-100 * p / (1 - p)))}"
    return f"+{int(round(100 * (1 - p) / p))}"


def format_spread_text(home_name: str, away_name: str, pred_spread: float) -> str:
    if abs(pred_spread) < 0.05:
        return "PK"
    fav = home_name if pred_spread > 0 else away_name
    return f"{fav} -{abs(pred_spread):.1f}"


def predict_matchup_rows(
    h_row: pd.Series,
    a_row: pd.Series,
    margin_model: Pipeline,
    win_model: Pipeline,
    neutral_site: bool,
) -> tuple[float, float]:
    """Return (projected_home_margin, home_win_prob) for two team rating rows."""
    h_elo = float(h_row["elo"])
    a_elo = float(a_row["elo"])

    X = pd.DataFrame(
        [
            {
                "elo_diff": h_elo - a_elo,
                "off_eff_diff": h_row["roll_off_eff"] - a_row["roll_off_eff"],
                "def_eff_diff": h_row["roll_def_eff"] - a_row["roll_def_eff"],
                "efg_diff": h_row["roll_efg_pct"] - a_row["roll_efg_pct"],
                "tov_diff": h_row["roll_tov_rate"] - a_row["roll_tov_rate"],
                "oreb_diff": h_row["roll_oreb_rate"] - a_row["roll_oreb_rate"],
                "ftr_diff": h_row["roll_ft_rate"] - a_row["roll_ft_rate"],
                "pace_avg": 0.5 * (h_row["roll_poss"] + a_row["roll_poss"]),
                "is_home_court": 0 if neutral_site else 1,
            }
        ]
    )[FEATURES]

    pred_spread = float(margin_model.predict(X)[0])
    home_win_prob = float(win_model.predict_proba(X)[0, 1])
    return pred_spread, home_win_prob


def build_comparison_table(h_row: pd.Series, a_row: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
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
                round(float(h_row["elo"]), 1),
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
                round(float(a_row["elo"]), 1),
                round(a_row["roll_off_eff"], 1),
                round(a_row["roll_def_eff"], 1),
                f"{a_row['roll_efg_pct']:.1%}",
                f"{a_row['roll_tov_rate']:.1%}",
                f"{a_row['roll_oreb_rate']:.1%}",
                f"{a_row['roll_ft_rate']:.1%}",
                round(a_row["roll_poss"], 1),
                int(a_row["games_played"]),
            ],
        }
    )


def render_card(title: str, value_html: str, subtext: str = ""):
    """Render a responsive metric card that never clips long team names."""
    st.markdown(
        f"""
        <div style="
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 10px;
            padding: 12px 14px;
            min-height: 112px;
        ">
            <div style="font-size: 0.8rem; opacity: 0.75; margin-bottom: 6px; line-height: 1.2;">
                {html.escape(title)}
            </div>
            <div style="font-size: 1.35rem; font-weight: 700; line-height: 1.25; white-space: normal; word-break: break-word;">
                {value_html}
            </div>
            <div style="font-size: 0.8rem; opacity: 0.8; margin-top: 6px; line-height: 1.25; white-space: normal;">
                {html.escape(subtext)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar Controls & Model Initialization
# ---------------------------------------------------------------------------
st.title("NCAA Division I Basketball Predictor")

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
latest_stats, current_elos, margin_model, win_model, metrics, latest_date = build_pipeline_artifacts(
    seasons=seasons_to_load,
    test_season=2026,
    ewm_span=ewm_span,
    min_games=min_games,
)

st.caption(
    f"SportsDataverse box scores through {latest_date.strftime('%B %d, %Y')} • "
    "Pre-game EWMA Four Factors + Elo • Ridge & Logistic Regression"
)

# Filter active-season teams with valid rolling stats
pool = (
    latest_stats[latest_stats["season"] == current_season]
    .dropna(subset=["roll_off_eff", "roll_def_eff", "roll_efg_pct", "roll_poss"])
    .copy()
)
pool["elo"] = pool["team_id"].map(lambda tid: current_elos.get(tid, 1500.0))
pool["net_eff"] = pool["roll_off_eff"] - pool["roll_def_eff"]
pool["team_id_int"] = pd.to_numeric(pool["team_id"], errors="coerce").astype("Int64")
pool = pool.sort_values("team_name").reset_index(drop=True)

# Lookup table keyed by integer ESPN team_id for Today's Games
ratings_by_id = (
    pool.dropna(subset=["team_id_int"])
    .drop_duplicates(subset=["team_id_int"], keep="last")
    .set_index("team_id_int")
)

# Disambiguate rare duplicate display names for dropdowns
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
tab_today, tab_matchup, tab_rankings, tab_backtest = st.tabs(
    ["Today's Games", "Matchup Predictor", "Power Rankings", "Backtest Performance"]
)

# === TAB 1: TODAY'S GAMES ===
with tab_today:
    et_today = datetime.now(ZoneInfo("America/New_York")).date()

    try:
        schedule_df = load_mbb_schedule(current_season)
    except Exception as exc:
        st.error(f"Could not load {current_season} schedule from SportsDataverse: {exc}")
        schedule_df = pd.DataFrame()

    if not schedule_df.empty:
        valid_dates = schedule_df["slate_date"].dropna()
        default_date = (
            et_today
            if (not valid_dates.empty and valid_dates.min() <= et_today <= valid_dates.max())
            else (valid_dates.max() if not valid_dates.empty else et_today)
        )

        c_date, c_search, c_sort = st.columns([1.2, 1.8, 1.2])
        with c_date:
            selected_date = st.date_input("Slate Date (ET)", value=default_date)
        with c_search:
            team_filter = st.text_input("Filter by team", placeholder="e.g. Tennessee, Duke...")
        with c_sort:
            sort_by = st.selectbox(
                "Sort games by",
                ["Tip-Off Time", "Closest Spread", "Biggest Spread", "Highest Home Win %"],
            )

        day_games = schedule_df[schedule_df["slate_date"] == selected_date].copy()

        if day_games.empty:
            st.info(f"No NCAA D1 games scheduled on {selected_date.strftime('%B %d, %Y')}.")
        else:
            projections = []
            skipped_non_d1 = 0

            for _, g in day_games.iterrows():
                hid = g["home_id_int"]
                aid = g["away_id_int"]

                if (
                    pd.isna(hid)
                    or pd.isna(aid)
                    or hid not in ratings_by_id.index
                    or aid not in ratings_by_id.index
                ):
                    skipped_non_d1 += 1
                    continue

                h_row = ratings_by_id.loc[hid]
                a_row = ratings_by_id.loc[aid]
                neutral = bool(g["is_neutral"])

                pred_spread, home_prob = predict_matchup_rows(
                    h_row, a_row, margin_model, win_model, neutral
                )
                away_prob = 1.0 - home_prob

                tip_dt = g["tipoff_et"]
                tip_str = tip_dt.strftime("%I:%M %p ET").lstrip("0") if pd.notna(tip_dt) else "TBD"
                matchup_str = (
                    f"{a_row['team_name']} vs. {h_row['team_name']}"
                    if neutral
                    else f"{a_row['team_name']} @ {h_row['team_name']}"
                )

                projections.append(
                    {
                        "_tip_sort": tip_dt
                        if pd.notna(tip_dt)
                        else pd.Timestamp.max.tz_localize("America/New_York"),
                        "_abs_spread": abs(pred_spread),
                        "Tip-Off (ET)": tip_str,
                        "Matchup": matchup_str,
                        "Site": "Neutral" if neutral else "Home",
                        "Projected Spread": format_spread_text(
                            h_row["team_name"], a_row["team_name"], pred_spread
                        ),
                        "Home Win %": home_prob,
                        "Away Win %": away_prob,
                        "Home Fair ML": prob_to_american_odds(home_prob),
                        "Away Fair ML": prob_to_american_odds(away_prob),
                    }
                )

            if not projections:
                st.warning(
                    f"Found {len(day_games)} game(s) on {selected_date.strftime('%B %d, %Y')}, "
                    "but none had both teams available in the current D1 ratings table."
                )
            else:
                slate_df = pd.DataFrame(projections)

                if team_filter.strip():
                    slate_df = slate_df[
                        slate_df["Matchup"].str.contains(team_filter.strip(), case=False, na=False)
                    ]

                if sort_by == "Tip-Off Time":
                    slate_df = slate_df.sort_values("_tip_sort", ascending=True)
                elif sort_by == "Closest Spread":
                    slate_df = slate_df.sort_values("_abs_spread", ascending=True)
                elif sort_by == "Biggest Spread":
                    slate_df = slate_df.sort_values("_abs_spread", ascending=False)
                elif sort_by == "Highest Home Win %":
                    slate_df = slate_df.sort_values("Home Win %", ascending=False)

                k1, k2, k3 = st.columns(3)
                k1.metric("D1 Games Modeled", len(slate_df))
                k2.metric(
                    "Closest Projected Line",
                    f"{slate_df['_abs_spread'].min():.1f} pts" if not slate_df.empty else "—",
                )
                k3.metric(
                    "Largest Projected Line",
                    f"{slate_df['_abs_spread'].max():.1f} pts" if not slate_df.empty else "—",
                )

                display_cols = [
                    "Tip-Off (ET)",
                    "Matchup",
                    "Site",
                    "Projected Spread",
                    "Home Win %",
                    "Away Win %",
                    "Home Fair ML",
                    "Away Fair ML",
                ]

                st.dataframe(
                    slate_df[display_cols],
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Tip-Off (ET)": st.column_config.TextColumn(width="small"),
                        "Matchup": st.column_config.TextColumn(width="large"),
                        "Site": st.column_config.TextColumn(width="small"),
                        "Projected Spread": st.column_config.TextColumn(width="medium"),
                        "Home Win %": st.column_config.NumberColumn(format="%.1%%"),
                        "Away Win %": st.column_config.NumberColumn(format="%.1%%"),
                        "Home Fair ML": st.column_config.TextColumn(width="small"),
                        "Away Fair ML": st.column_config.TextColumn(width="small"),
                    },
                )

                if skipped_non_d1 > 0:
                    st.caption(
                        f"Skipped {skipped_non_d1} game(s) involving non-D1 or unrated opponents."
                    )

                csv_bytes = slate_df[display_cols].to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Slate Projections (CSV)",
                    data=csv_bytes,
                    file_name=f"cbb_projections_{selected_date}.csv",
                    mime="text/csv",
                )

# === TAB 2: SINGLE MATCHUP PREDICTOR ===
with tab_matchup:
    col_a, col_b, col_c = st.columns([2, 2, 1])
    default_home = team_labels.index("Tennessee") if "Tennessee" in team_labels else 0
    default_away = (
        team_labels.index("Kentucky") if "Kentucky" in team_labels else min(1, len(team_labels) - 1)
    )

    with col_a:
        home_label = st.selectbox("Home Team", team_labels, index=default_home)
    with col_b:
        away_label = st.selectbox("Away Team", team_labels, index=default_away)
    with col_c:
        st.write("")
        neutral_site = st.toggle("Neutral Court", value=False)

    if home_label == away_label:
        st.warning("Select two different teams to generate a projection.")
    else:
        h_row = label_to_row[home_label]
        a_row = label_to_row[away_label]
        pred_spread, home_prob = predict_matchup_rows(
            h_row, a_row, margin_model, win_model, neutral_site
        )
        away_prob = 1.0 - home_prob
        comp_df = build_comparison_table(h_row, a_row)

        fav_team = h_row["team_name"] if pred_spread >= 0 else a_row["team_name"]
        spread_num = "PK" if abs(pred_spread) < 0.05 else f"-{abs(pred_spread):.1f}"

        # Compact team font (0.82rem) + clear spread number (1.25rem) so long names never clip
        spread_html = (
            f'<span style="font-size: 0.82rem; font-weight: 600;">{html.escape(fav_team)}</span> '
            f'<span style="font-size: 1.25rem; font-weight: 700;">{spread_num}</span>'
        )
        venue_html = (
            '<span style="font-size: 0.95rem; font-weight: 600;">Neutral Site</span>'
            if neutral_site
            else f'<span style="font-size: 0.95rem; font-weight: 600;">At {html.escape(h_row["team_name"])}</span>'
        )

        st.divider()
        m1, m2, m3, m4 = st.columns([1.35, 0.95, 0.95, 1.05])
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

        st.write(f"**Win Probability Split ({h_row['team_name']} vs. {a_row['team_name']})**")
        st.progress(min(max(home_prob, 0.0), 1.0))

        st.subheader("Pre-Game Stat Comparison")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

# === TAB 3: POWER RANKINGS ===
with tab_rankings:
    st.subheader(f"{current_season} Season Power Rankings")
    min_gp_rank = st.slider("Minimum Games Played", 1, 15, 3)

    ranked = (
        pool[pool["games_played"] >= min_gp_rank]
        .sort_values("elo", ascending=False)
        .reset_index(drop=True)
    )
    ranked.index = ranked.index + 1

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
        display_cols.style.format(
            {
                "Elo": "{:.1f}",
                "Net Eff": "{:+.1f}",
                "Off Eff": "{:.1f}",
                "Def Eff": "{:.1f}",
                "Pace": "{:.1f}",
            }
        ),
        use_container_width=True,
        height=600,
    )

# === TAB 4: BACKTEST PERFORMANCE ===
with tab_backtest:
    st.subheader("Walk-Forward Out-of-Sample Evaluation (2026 Season)")
    st.caption(f"Trained strictly on 2022–2025 seasons • Evaluated on {metrics['test_games']:,} games")

    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("Margin MAE", f"{metrics['mae']:.2f} pts")
    b2.metric("Margin RMSE", f"{metrics['rmse']:.2f} pts")
    b3.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    b4.metric("Brier Score", f"{metrics['brier']:.4f}")
    b5.metric("Log Loss", f"{metrics['log_loss']:.4f}")
