import html
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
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
# Cached Data, ESPN Scoreboard & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_data(ttl=21600, show_spinner="Downloading SportsDataverse seasons...")
def get_raw_data(seasons: tuple[int, ...]) -> pd.DataFrame:
    return load_seasons(list(seasons))


@st.cache_data(ttl=21600, show_spinner="Loading backup schedule...")
def load_sdv_schedule(season: int) -> pd.DataFrame:
    url = (
        "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
        f"espn_mens_college_basketball_schedules/mbb_schedule_{season}.parquet"
    )
    sched = pd.read_parquet(url)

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
    sched["is_neutral"] = (
        sched["neutral_site"].fillna(False).astype(bool) if "neutral_site" in sched.columns else False
    )
    return sched


def _parse_espn_home_spread(odds_obj: dict, home_abbr: str, away_abbr: str) -> float | None:
    """Extract home-team spread from ESPN odds (negative = home team favored)."""
    raw_spread = odds_obj.get("spread")
    if raw_spread is None:
        return None
    try:
        spread_val = float(raw_spread)
    except (TypeError, ValueError):
        return None

    details = str(odds_obj.get("details") or "").strip().upper()
    if details and details != "EVEN" and spread_val != 0:
        parts = details.split()
        if len(parts) >= 2:
            fav_abbr = parts[0]
            if fav_abbr == away_abbr.upper() and spread_val < 0:
                spread_val = abs(spread_val)
            elif fav_abbr == home_abbr.upper() and spread_val > 0:
                spread_val = -abs(spread_val)

    return spread_val


@st.cache_data(ttl=900, show_spinner="Fetching live ESPN scoreboard & spreads...")
def fetch_espn_scoreboard(slate_date) -> tuple[list[dict], str | None]:
    """
    Pull all D1 games, live/final scores, and pre-game spreads for a given date
    directly from ESPN's public scoreboard JSON endpoint (cached 15 min).
    """
    date_str = slate_date.strftime("%Y%m%d")
    url = (
        "https://site.api.espn.com/apis/site/v2/sports/basketball/"
        "mens-college-basketball/scoreboard"
    )
    params = {"dates": date_str, "groups": "50", "limit": "500"}

    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        return [], f"ESPN scoreboard unavailable: {exc}"

    games_out: list[dict] = []
    for ev in payload.get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        competitors = comp.get("competitors", [])
        if len(competitors) < 2:
            continue

        home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home_c or not away_c:
            continue

        home_team = home_c.get("team", {})
        away_team = away_c.get("team", {})

        try:
            home_id = int(home_team["id"])
            away_id = int(away_team["id"])
        except (KeyError, TypeError, ValueError):
            continue

        home_abbr = home_team.get("abbreviation", "")
        away_abbr = away_team.get("abbreviation", "")
        neutral_site = bool(comp.get("neutralSite", False))

        raw_dt = pd.to_datetime(ev.get("date"), errors="coerce", utc=True)
        tipoff_et = raw_dt.tz_convert("America/New_York") if pd.notna(raw_dt) else pd.NaT

        status_type = comp.get("status", {}).get("type", {})
        state = status_type.get("state", "pre")
        short_detail = status_type.get("shortDetail", "")

        if state in ("in", "post"):
            away_score = away_c.get("score", "")
            home_score = home_c.get("score", "")
            status_display = f"{away_score}-{home_score} ({short_detail})"
        else:
            status_display = (
                tipoff_et.strftime("%I:%M %p ET").lstrip("0")
                if pd.notna(tipoff_et)
                else (short_detail or "Scheduled")
            )

        odds_list = comp.get("odds") or []
        home_point = None
        over_under = None
        provider = ""

        if odds_list:
            first_odds = odds_list[0]
            home_point = _parse_espn_home_spread(first_odds, home_abbr, away_abbr)
            ou_raw = first_odds.get("overUnder")
            if ou_raw is not None:
                try:
                    over_under = float(ou_raw)
                except (TypeError, ValueError):
                    over_under = None
            provider = first_odds.get("provider", {}).get("name", "ESPN")

        games_out.append(
            {
                "game_id": ev.get("id"),
                "home_id": home_id,
                "away_id": away_id,
                "home_abbr": home_abbr,
                "away_abbr": away_abbr,
                "neutral_site": neutral_site,
                "tipoff_et": tipoff_et,
                "state": state,
                "status_display": status_display,
                "home_point": home_point,
                "over_under": over_under,
                "provider": provider,
            }
        )

    return games_out, None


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

    all_hist = clean[clean["season"] <= test_season]
    margin_model.fit(all_hist[FEATURES], all_hist["point_margin"])
    win_model.fit(all_hist[FEATURES], all_hist["home_win"])

    return games, latest_stats, current_elos, margin_model, win_model, metrics, latest_date


@st.cache_data(ttl=21600, show_spinner="Computing day-over-day accuracy...")
def compute_daily_accuracy(
    _games: pd.DataFrame,
    _latest_stats: pd.DataFrame,
    track_season: int,
    min_games: int,
    ewm_span: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate strictly out-of-sample predictions day by day for `track_season`
    using a model trained exclusively on seasons prior to `track_season`.
    """
    clean = _games[
        (_games["games_played_home"] >= min_games)
        & (_games["games_played_away"] >= min_games)
    ].dropna(subset=FEATURES + ["point_margin", "home_win"]).copy()

    train = clean[clean["season"] < track_season]
    eval_df = clean[clean["season"] == track_season].copy()

    if train.empty or eval_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    eval_margin_model = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=50.0))])
    eval_win_model = Pipeline(
        [("scaler", StandardScaler()), ("logreg", LogisticRegression(C=0.5, max_iter=1000))]
    )
    eval_margin_model.fit(train[FEATURES], train["point_margin"])
    eval_win_model.fit(train[FEATURES], train["home_win"])

    eval_df["pred_margin"] = eval_margin_model.predict(eval_df[FEATURES])
    eval_df["pred_home_prob"] = eval_win_model.predict_proba(eval_df[FEATURES])[:, 1]
    eval_df["pred_home_win"] = (eval_df["pred_home_prob"] >= 0.5).astype(int)
    eval_df["correct"] = (eval_df["pred_home_win"] == eval_df["home_win"]).astype(int)
    eval_df["abs_error"] = (eval_df["point_margin"] - eval_df["pred_margin"]).abs()
    eval_df["brier"] = (eval_df["pred_home_prob"] - eval_df["home_win"]) ** 2
    eval_df["slate_date"] = pd.to_datetime(eval_df["game_date"]).dt.date

    # Map team IDs to team names
    season_names = _latest_stats[_latest_stats["season"] == track_season][
        ["team_id", "team_name"]
    ].drop_duplicates("team_id")
    id_to_name = dict(zip(season_names["team_id"], season_names["team_name"]))

    eval_df["home_name"] = eval_df["team_id_home"].map(
        lambda x: id_to_name.get(x, str(x))
    )
    eval_df["away_name"] = eval_df["team_id_away"].map(
        lambda x: id_to_name.get(x, str(x))
    )

    # Aggregate day by day
    daily = (
        eval_df.groupby("slate_date", as_index=False)
        .agg(
            games=("game_id", "count"),
            correct=("correct", "sum"),
            daily_mae=("abs_error", "mean"),
            daily_brier=("brier", "mean"),
            sum_abs_err=("abs_error", "sum"),
        )
        .sort_values("slate_date", ascending=True)
        .reset_index(drop=True)
    )

    daily["daily_win_pct"] = daily["correct"] / daily["games"]
    daily["cum_games"] = daily["games"].cumsum()
    daily["cum_correct"] = daily["correct"].cumsum()
    daily["cum_win_pct"] = daily["cum_correct"] / daily["cum_games"]
    daily["cum_mae"] = daily["sum_abs_err"].cumsum() / daily["cum_games"]
    daily["record"] = (
        daily["correct"].astype(int).astype(str)
        + "-"
        + (daily["games"] - daily["correct"]).astype(int).astype(str)
    )

    return daily, eval_df


# ---------------------------------------------------------------------------
# Prediction, Market Edge & UI Helpers
# ---------------------------------------------------------------------------
def prob_to_american_odds(prob: float) -> str:
    p = min(max(prob, 0.001), 0.999)
    if p >= 0.5:
        return f"{int(round(-100 * p / (1 - p)))}"
    return f"+{int(round(100 * (1 - p) / p))}"


def format_spread_text(home_name: str, away_name: str, pred_spread: float) -> str:
    if abs(pred_spread) < 0.05:
        return "PK"
    fav = home_name if pred_spread > 0 else away_name
    return f"{fav} -{abs(pred_spread):.1f}"


def format_market_and_edge(
    home_name: str, away_name: str, pred_spread: float, home_pt: float | None
) -> tuple[str, str, float]:
    """
    Format ESPN's current spread and compute the model's edge against it.
    Returns (current_spread_str, edge_label_str, abs_edge_pts).
    """
    if home_pt is None:
        return "—", "—", 0.0

    if abs(home_pt) < 0.05:
        mkt_str = "PK"
    elif home_pt < 0:
        mkt_str = f"{home_name} {home_pt:.1f}"
    else:
        mkt_str = f"{away_name} -{home_pt:.1f}"

    vegas_home_margin = -home_pt
    diff = pred_spread - vegas_home_margin
    abs_edge = abs(diff)

    if abs_edge < 0.1:
        edge_str = "0.0 pts"
    elif diff > 0:
        sign = "+" if home_pt > 0 else ""
        edge_str = f"{home_name} {sign}{home_pt:.1f} (+{abs_edge:.1f})"
    else:
        away_pt = -home_pt
        sign = "+" if away_pt > 0 else ""
        edge_str = f"{away_name} {sign}{away_pt:.1f} (+{abs_edge:.1f})"

    return mkt_str, edge_str, abs_edge


def predict_matchup_rows(
    h_row: pd.Series,
    a_row: pd.Series,
    margin_model: Pipeline,
    win_model: Pipeline,
    neutral_site: bool,
) -> tuple[float, float]:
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

    if st.button("Refresh Latest Data & Lines", use_container_width=True):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

seasons_to_load = (2022, 2023, 2024, 2025, 2026, 2027)
games_df, latest_stats, current_elos, margin_model, win_model, metrics, latest_date = build_pipeline_artifacts(
    seasons=seasons_to_load,
    test_season=2026,
    ewm_span=ewm_span,
    min_games=min_games,
)

st.caption(
    f"SportsDataverse box scores through {latest_date.strftime('%B %d, %Y')} • "
    "Live ESPN Scoreboard & Spreads • Pre-game EWMA Four Factors + Elo"
)

pool = (
    latest_stats[latest_stats["season"] == current_season]
    .dropna(subset=["roll_off_eff", "roll_def_eff", "roll_efg_pct", "roll_poss"])
    .copy()
)
pool["elo"] = pool["team_id"].map(lambda tid: current_elos.get(tid, 1500.0))
pool["net_eff"] = pool["roll_off_eff"] - pool["roll_def_eff"]
pool["team_id_int"] = pd.to_numeric(pool["team_id"], errors="coerce").astype("Int64")
pool = pool.sort_values("team_name").reset_index(drop=True)

ratings_by_id = (
    pool.dropna(subset=["team_id_int"])
    .drop_duplicates(subset=["team_id_int"], keep="last")
    .set_index("team_id_int")
)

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
tab_today, tab_matchup, tab_daily, tab_rankings, tab_backtest = st.tabs(
    [
        "Today's Games",
        "Matchup Predictor",
        "Daily Accuracy",
        "Power Rankings",
        "Backtest Performance",
    ]
)

# === TAB 1: TODAY'S GAMES (ESPN SCOREBOARD + MODEL PROJECTIONS) ===
with tab_today:
    et_today = datetime.now(ZoneInfo("America/New_York")).date()

    c_date, c_search, c_sort = st.columns([1.2, 1.8, 1.2])
    with c_date:
        selected_date = st.date_input("Slate Date (ET)", value=et_today)
    with c_search:
        team_filter = st.text_input("Filter by team", placeholder="e.g. Tennessee, Duke...")
    with c_sort:
        sort_by = st.selectbox(
            "Sort games by",
            ["Tip-Off / Status", "Biggest Model Edge", "Closest Spread", "Biggest Spread", "Highest Home Win %"],
        )

    espn_games, espn_err = fetch_espn_scoreboard(selected_date)
    if espn_err:
        st.warning(espn_err)

    if not espn_games:
        try:
            sdv_sched = load_sdv_schedule(current_season)
            day_sdv = sdv_sched[sdv_sched["slate_date"] == selected_date]
            for _, g in day_sdv.iterrows():
                if pd.isna(g["home_id_int"]) or pd.isna(g["away_id_int"]):
                    continue
                tip_dt = g["tipoff_et"]
                espn_games.append(
                    {
                        "game_id": g.get("game_id"),
                        "home_id": int(g["home_id_int"]),
                        "away_id": int(g["away_id_int"]),
                        "home_abbr": "",
                        "away_abbr": "",
                        "neutral_site": bool(g["is_neutral"]),
                        "tipoff_et": tip_dt,
                        "state": "pre",
                        "status_display": tip_dt.strftime("%I:%M %p ET").lstrip("0")
                        if pd.notna(tip_dt)
                        else "Scheduled",
                        "home_point": None,
                        "over_under": None,
                        "provider": "",
                    }
                )
        except Exception:
            pass

    if not espn_games:
        st.info(f"No NCAA D1 games found on {selected_date.strftime('%B %d, %Y')}.")
    else:
        projections = []
        skipped_non_d1 = 0

        for g in espn_games:
            hid = g["home_id"]
            aid = g["away_id"]

            if hid not in ratings_by_id.index or aid not in ratings_by_id.index:
                skipped_non_d1 += 1
                continue

            h_row = ratings_by_id.loc[hid]
            a_row = ratings_by_id.loc[aid]
            neutral = g["neutral_site"]

            pred_spread, home_prob = predict_matchup_rows(
                h_row, a_row, margin_model, win_model, neutral
            )
            away_prob = 1.0 - home_prob

            mkt_spread_str, edge_str, abs_edge = format_market_and_edge(
                h_row["team_name"], a_row["team_name"], pred_spread, g["home_point"]
            )
            ou_str = f"{g['over_under']:.1f}" if g["over_under"] is not None else "—"

            matchup_str = (
                f"{a_row['team_name']} vs. {h_row['team_name']}"
                if neutral
                else f"{a_row['team_name']} @ {h_row['team_name']}"
            )
            tip_dt = g["tipoff_et"]

            projections.append(
                {
                    "_tip_sort": tip_dt
                    if pd.notna(tip_dt)
                    else pd.Timestamp.max.tz_localize("America/New_York"),
                    "_abs_spread": abs(pred_spread),
                    "_abs_edge": abs_edge,
                    "Status / Tip (ET)": g["status_display"],
                    "Matchup": matchup_str,
                    "Site": "Neutral" if neutral else "Home",
                    "ESPN Spread": mkt_spread_str,
                    "Projected Spread": format_spread_text(
                        h_row["team_name"], a_row["team_name"], pred_spread
                    ),
                    "Model Edge": edge_str,
                    "O/U": ou_str,
                    "Home Win %": home_prob,
                    "Away Win %": away_prob,
                    "Home Fair ML": prob_to_american_odds(home_prob),
                    "Away Fair ML": prob_to_american_odds(away_prob),
                }
            )

        if not projections:
            st.warning(
                f"Found {len(espn_games)} game(s) on {selected_date.strftime('%B %d, %Y')}, "
                "but none had both teams available in the current D1 ratings table."
            )
        else:
            slate_df = pd.DataFrame(projections)

            if team_filter.strip():
                slate_df = slate_df[
                    slate_df["Matchup"].str.contains(team_filter.strip(), case=False, na=False)
                ]

            if sort_by == "Tip-Off / Status":
                slate_df = slate_df.sort_values("_tip_sort", ascending=True)
            elif sort_by == "Biggest Model Edge":
                slate_df = slate_df.sort_values("_abs_edge", ascending=False)
            elif sort_by == "Closest Spread":
                slate_df = slate_df.sort_values("_abs_spread", ascending=True)
            elif sort_by == "Biggest Spread":
                slate_df = slate_df.sort_values("_abs_spread", ascending=False)
            elif sort_by == "Highest Home Win %":
                slate_df = slate_df.sort_values("Home Win %", ascending=False)

            k1, k2, k3 = st.columns(3)
            k1.metric("D1 Games Modeled", len(slate_df))
            k2.metric(
                "ESPN Spreads Loaded",
                int((slate_df["ESPN Spread"] != "—").sum()) if not slate_df.empty else 0,
            )
            k3.metric(
                "Largest Model Edge",
                f"{slate_df['_abs_edge'].max():.1f} pts"
                if (not slate_df.empty and slate_df["_abs_edge"].max() > 0)
                else "—",
            )

            display_cols = [
                "Status / Tip (ET)",
                "Matchup",
                "Site",
                "ESPN Spread",
                "Projected Spread",
                "Model Edge",
                "O/U",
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
                    "Status / Tip (ET)": st.column_config.TextColumn(width="medium"),
                    "Matchup": st.column_config.TextColumn(width="large"),
                    "Site": st.column_config.TextColumn(width="small"),
                    "ESPN Spread": st.column_config.TextColumn(width="medium"),
                    "Projected Spread": st.column_config.TextColumn(width="medium"),
                    "Model Edge": st.column_config.TextColumn(width="medium"),
                    "O/U": st.column_config.TextColumn(width="small"),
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

        today_games, _ = fetch_espn_scoreboard(datetime.now(ZoneInfo("America/New_York")).date())
        hid_sel = int(h_row["team_id_int"])
        aid_sel = int(a_row["team_id_int"])

        matched_game = next(
            (g for g in today_games if g["home_id"] == hid_sel and g["away_id"] == aid_sel),
            None,
        )
        home_pt_today = matched_game["home_point"] if matched_game else None

        if matched_game is None:
            rev_game = next(
                (g for g in today_games if g["home_id"] == aid_sel and g["away_id"] == hid_sel),
                None,
            )
            if rev_game is not None:
                matched_game = rev_game
                if rev_game["home_point"] is not None:
                    home_pt_today = -rev_game["home_point"]

        mkt_spread_str, edge_str, _ = format_market_and_edge(
            h_row["team_name"], a_row["team_name"], pred_spread, home_pt_today
        )

        fav_team = h_row["team_name"] if pred_spread >= 0 else a_row["team_name"]
        spread_num = "PK" if abs(pred_spread) < 0.05 else f"-{abs(pred_spread):.1f}"

        spread_html = (
            f'<span style="font-size: 0.82rem; font-weight: 600;">{html.escape(fav_team)}</span> '
            f'<span style="font-size: 1.25rem; font-weight: 700;">{spread_num}</span>'
        )
        mkt_html = (
            f'<span style="font-size: 0.88rem; font-weight: 600;">{html.escape(mkt_spread_str)}</span>'
        )
        venue_html = (
            '<span style="font-size: 0.92rem; font-weight: 600;">Neutral Site</span>'
            if neutral_site
            else f'<span style="font-size: 0.92rem; font-weight: 600;">At {html.escape(h_row["team_name"])}</span>'
        )

        st.divider()
        m1, m2, m3, m4, m5 = st.columns([1.3, 1.25, 0.9, 0.9, 1.0])
        with m1:
            render_card("Projected Fair Spread", spread_html, "Model margin line")
        with m2:
            if home_pt_today is not None:
                prov = matched_game.get("provider") or "ESPN"
                mkt_sub = f"Via {prov} • Edge: {edge_str}"
            elif matched_game is not None:
                mkt_sub = f"Playing today ({matched_game['status_display']})"
            else:
                mkt_sub = "Not scheduled today"
            render_card("ESPN Current Spread", mkt_html, mkt_sub)
        with m3:
            render_card(
                f"{h_row['team_name']} Win Prob",
                f"{home_prob:.1%}",
                f"Fair ML {prob_to_american_odds(home_prob)}",
            )
        with m4:
            render_card(
                f"{a_row['team_name']} Win Prob",
                f"{away_prob:.1%}",
                f"Fair ML {prob_to_american_odds(away_prob)}",
            )
        with m5:
            render_card("Venue", venue_html)

        st.write(f"**Win Probability Split ({h_row['team_name']} vs. {a_row['team_name']})**")
        st.progress(min(max(home_prob, 0.0), 1.0))

        st.subheader("Pre-Game Stat Comparison")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

# === TAB 3: DAY-OVER-DAY ACCURACY TRACKER ===
with tab_daily:
    st.subheader("Day-over-Day Prediction Accuracy")
    st.caption(
        "Strictly out-of-sample evaluation: models are trained only on seasons prior to the "
        "selected tracking season and scored using pre-game rolling stats."
    )

    d_col1, d_col2 = st.columns([1.2, 1.5])
    with d_col1:
        track_season = st.selectbox(
            "Season to Track",
            options=[2027, 2026, 2025],
            index=0 if current_season == 2027 else 1,
        )
    with d_col2:
        include_early = st.checkbox(
            f"Include early-season games (< {min_games} games played)",
            value=False,
            help="Unchecked uses the sidebar's Min Games Filter so early-November small-sample games are excluded.",
        )

    eff_min_games = 1 if include_early else min_games
    daily_df, game_eval_df = compute_daily_accuracy(
        games_df, latest_stats, track_season, eff_min_games, ewm_span
    )

    if daily_df.empty:
        st.info(
            f"No completed games meeting the {eff_min_games}-game threshold are available yet for the {track_season} season."
        )
    else:
        total_games = int(daily_df["games"].sum())
        total_correct = int(daily_df["correct"].sum())
        season_acc = total_correct / total_games
        season_mae = float(game_eval_df["abs_error"].mean())
        season_brier = float(game_eval_df["brier"].mean())

        latest_day = daily_df.iloc[-1]
        latest_day_str = latest_day["slate_date"].strftime("%b %d")
        latest_day_acc = float(latest_day["daily_win_pct"])
        acc_delta = latest_day_acc - season_acc

        s1, s2, s3, s4 = st.columns(4)
        s1.metric(
            f"{track_season} Season Win %",
            f"{season_acc:.1%}",
            delta=f"{total_correct}-{total_games - total_correct} ({total_games:,} games)",
            delta_color="off",
        )
        s2.metric(
            f"Latest Day ({latest_day_str})",
            f"{latest_day_acc:.1%} ({latest_day['record']})",
            delta=f"{acc_delta:+.1%} vs. season avg",
        )
        s3.metric(
            "Season Margin MAE",
            f"{season_mae:.2f} pts",
            delta=f"Latest day: {latest_day['daily_mae']:.2f} pts",
            delta_color="off",
        )
        s4.metric(
            "Season Brier Score",
            f"{season_brier:.4f}",
            delta=f"{len(daily_df)} game days tracked",
            delta_color="off",
        )

        st.divider()

        chart_c1, chart_c2 = st.columns(2)
        chart_source = daily_df.copy()
        chart_source["Date"] = pd.to_datetime(chart_source["slate_date"])
        chart_source["Daily Win %"] = (chart_source["daily_win_pct"] * 100.0).round(1)
        chart_source["Cumulative Win %"] = (chart_source["cum_win_pct"] * 100.0).round(1)
        chart_source["Daily MAE (pts)"] = chart_source["daily_mae"].round(2)
        chart_source["Cumulative MAE (pts)"] = chart_source["cum_mae"].round(2)

        with chart_c1:
            st.markdown("**Win Rate Trend (%) — Daily vs. Cumulative**")
            st.line_chart(
                chart_source.set_index("Date")[["Daily Win %", "Cumulative Win %"]],
                height=280,
            )
        with chart_c2:
            st.markdown("**Point Margin Error (MAE) — Daily vs. Cumulative**")
            st.line_chart(
                chart_source.set_index("Date")[["Daily MAE (pts)", "Cumulative MAE (pts)"]],
                height=280,
            )

        st.subheader("Day-by-Day Performance Log")
        log_display = daily_df.sort_values("slate_date", ascending=False)[
            [
                "slate_date",
                "games",
                "record",
                "daily_win_pct",
                "cum_win_pct",
                "daily_mae",
                "cum_mae",
                "daily_brier",
            ]
        ].rename(
            columns={
                "slate_date": "Date",
                "games": "Games",
                "record": "Record (W-L)",
                "daily_win_pct": "Daily Win %",
                "cum_win_pct": "Cumulative Win %",
                "daily_mae": "Daily MAE (pts)",
                "cum_mae": "Cumulative MAE (pts)",
                "daily_brier": "Daily Brier",
            }
        )

        st.dataframe(
            log_display,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Date": st.column_config.DateColumn(format="MMM DD, YYYY"),
                "Games": st.column_config.NumberColumn(format="%d"),
                "Daily Win %": st.column_config.NumberColumn(format="%.1%%"),
                "Cumulative Win %": st.column_config.NumberColumn(format="%.1%%"),
                "Daily MAE (pts)": st.column_config.NumberColumn(format="%.2f"),
                "Cumulative MAE (pts)": st.column_config.NumberColumn(format="%.2f"),
                "Daily Brier": st.column_config.NumberColumn(format="%.4f"),
            },
        )

        csv_daily = log_display.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Daily Accuracy Log (CSV)",
            data=csv_daily,
            file_name=f"cbb_daily_accuracy_{track_season}.csv",
            mime="text/csv",
        )

        st.divider()
        st.subheader("Inspect Completed Games by Date")
        available_dates = sorted(daily_df["slate_date"].unique(), reverse=True)
        inspect_date = st.selectbox(
            "Select Completed Game Date",
            options=available_dates,
            format_func=lambda d: d.strftime("%B %d, %Y"),
        )

        day_games_eval = game_eval_df[game_eval_df["slate_date"] == inspect_date].copy()
        game_rows = []
        for _, r in day_games_eval.iterrows():
            matchup = (
                f"{r['away_name']} vs. {r['home_name']}"
                if r["neutral_site"]
                else f"{r['away_name']} @ {r['home_name']}"
            )
            final_score = f"{r['away_name']} {int(r['team_score_away'])} - {r['home_name']} {int(r['team_score_home'])}"
            proj_spread_str = format_spread_text(r["home_name"], r["away_name"], r["pred_margin"])
            actual_spread_str = format_spread_text(r["home_name"], r["away_name"], r["point_margin"])
            pick_team = r["home_name"] if r["pred_home_prob"] >= 0.5 else r["away_name"]
            pick_prob = r["pred_home_prob"] if r["pred_home_prob"] >= 0.5 else (1.0 - r["pred_home_prob"])

            game_rows.append(
                {
                    "Matchup": matchup,
                    "Final Score": final_score,
                    "Projected Spread": proj_spread_str,
                    "Actual Margin": actual_spread_str,
                    "Spread Error": round(float(r["abs_error"]), 1),
                    "Picked Winner": f"{pick_team} ({pick_prob:.0%})",
                    "Result": "Hit" if r["correct"] == 1 else "Miss",
                }
            )

        st.dataframe(
            pd.DataFrame(game_rows),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Spread Error": st.column_config.NumberColumn(format="%.1f pts"),
            },
        )

# === TAB 4: POWER RANKINGS ===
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

# === TAB 5: BACKTEST PERFORMANCE ===
with tab_backtest:
    st.subheader("Walk-Forward Out-of-Sample Evaluation (2026 Season)")
    st.caption(f"Trained strictly on 2022–2025 seasons • Evaluated on {metrics['test_games']:,} games")

    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("Margin MAE", f"{metrics['mae']:.2f} pts")
    b2.metric("Margin RMSE", f"{metrics['rmse']:.2f} pts")
    b3.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    b4.metric("Brier Score", f"{metrics['brier']:.4f}")
    b5.metric("Log Loss", f"{metrics['log_loss']:.4f}")
