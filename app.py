import html
import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.linear_model import LogisticRegression, RidgeCV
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
    SDV_MBB_REPOS,
    _build_http_session,
    _has_parquet_engine,
    _to_bool_series,
    build_feature_row,
    build_matchups_with_elo,
    compute_days_rest,
    engineer_team_rolling_features,
    load_seasons,
)

st.set_page_config(page_title="NCAA D1 CBB Predictor", layout="wide")

SCOREBOARD_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/"
    "mens-college-basketball/scoreboard"
)
CORE_ODDS_URL = (
    "https://sports.core.api.espn.com/v2/sports/basketball/leagues/"
    "mens-college-basketball/events/{event_id}/competitions/{comp_id}/odds"
)
ODDS_CACHE_PATH = Path("espn_odds_snapshot.json")
RIDGE_ALPHAS = np.logspace(0.5, 3.0, 25)


# ---------------------------------------------------------------------------
# ESPN Odds Persistence & Parsing Helpers
# ---------------------------------------------------------------------------
def _load_odds_snapshot() -> dict[str, dict]:
    """Load saved pre-game ESPN spreads from session state and local JSON cache."""
    if "espn_odds_snapshot" not in st.session_state:
        disk_data: dict[str, dict] = {}
        if ODDS_CACHE_PATH.exists():
            try:
                disk_data = json.loads(ODDS_CACHE_PATH.read_text())
            except Exception:
                disk_data = {}
        st.session_state["espn_odds_snapshot"] = disk_data
    return st.session_state["espn_odds_snapshot"]


def _save_odds_snapshot(cache: dict[str, dict]) -> None:
    st.session_state["espn_odds_snapshot"] = cache
    try:
        ODDS_CACHE_PATH.write_text(json.dumps(cache, indent=2))
    except Exception:
        pass


def _parse_espn_home_spread(odds_obj: dict, home_abbr: str, away_abbr: str) -> float | None:
    """
    Extract spread from the HOME team's perspective
    (negative = Home favored, positive = Away favored).
    """
    if not odds_obj:
        return None

    home_spread = odds_obj.get("homeTeamOdds", {}).get("spread")
    if home_spread is not None:
        try:
            return float(home_spread)
        except (TypeError, ValueError):
            pass

    raw_spread = odds_obj.get("spread")
    details = str(odds_obj.get("details") or "").strip().upper()

    if details and details != "EVEN":
        parts = details.split()
        if len(parts) >= 2:
            fav_abbr = parts[0]
            try:
                line_val = float(parts[1])
                if fav_abbr == home_abbr.upper():
                    return -abs(line_val)
                if fav_abbr == away_abbr.upper():
                    return abs(line_val)
            except ValueError:
                pass

    if raw_spread is not None:
        try:
            val = float(raw_spread)
            if odds_obj.get("homeTeamOdds", {}).get("favorite", False):
                return -abs(val)
            if odds_obj.get("awayTeamOdds", {}).get("favorite", False):
                return abs(val)
            return val
        except (TypeError, ValueError):
            return None

    return None


def _fetch_core_event_spread(
    event_id: str, comp_id: str, home_abbr: str, away_abbr: str
) -> float | None:
    """Backfill closing/pregame spread for completed games via ESPN's core odds API."""
    try:
        resp = requests.get(
            CORE_ODDS_URL.format(event_id=event_id, comp_id=comp_id),
            timeout=6,
        )
        if resp.status_code != 200:
            return None
        items = resp.json().get("items", [])
        if not items:
            return None

        chosen = items[0]
        for item in items:
            provider = item.get("provider", {}).get("name", "").lower()
            if "espn" in provider or "draftkings" in provider:
                chosen = item
                break
        return _parse_espn_home_spread(chosen, home_abbr, away_abbr)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Cached Data, ESPN Scoreboard & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_data(ttl=21600, show_spinner="Downloading SportsDataverse seasons...")
def get_raw_data(seasons: tuple[int, ...]) -> pd.DataFrame:
    return load_seasons(list(seasons))


@st.cache_data(ttl=21600, show_spinner="Loading backup schedule...")
def load_sdv_schedule(season: int) -> pd.DataFrame:
    session = _build_http_session()
    tag = "espn_mens_college_basketball_schedules"
    extensions = [".parquet", ".csv.gz"] if _has_parquet_engine() else [".csv.gz"]
    sched = None

    for repo in SDV_MBB_REPOS:
        for ext in extensions:
            url = f"https://github.com/{repo}/releases/download/{tag}/mbb_schedule_{season}{ext}"
            try:
                resp = session.get(url, timeout=30)
                resp.raise_for_status()
                if ext == ".parquet":
                    sched = pd.read_parquet(io.BytesIO(resp.content))
                else:
                    sched = pd.read_csv(io.BytesIO(resp.content), compression="gzip", low_memory=False)
                if sched is not None and not sched.empty:
                    break
            except Exception:
                sched = None
        if sched is not None and not sched.empty:
            break

    if sched is None or sched.empty:
        raise RuntimeError(f"Could not download SportsDataverse schedule for season {season}.")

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
        _to_bool_series(sched["neutral_site"]) if "neutral_site" in sched.columns else False
    )
    return sched


@st.cache_data(ttl=900, show_spinner=False)
def _fetch_espn_scoreboard_raw(date_str: str) -> tuple[list[dict], str | None]:
    """Raw ESPN scoreboard query cached for 15 minutes."""
    params = {"dates": date_str, "groups": "50", "limit": "500"}
    try:
        resp = requests.get(SCOREBOARD_URL, params=params, timeout=15)
        resp.raise_for_status()
        return resp.json().get("events", []), None
    except requests.RequestException as exc:
        return [], f"ESPN scoreboard unavailable: {exc}"


def fetch_espn_scoreboard(
    slate_date: date, backfill_completed_odds: bool = False
) -> tuple[list[dict], str | None]:
    """
    Pull all D1 games, live/final scores, and pre-game/closing spreads for `slate_date`.
    Snapshots live spreads locally and optionally backfills completed-game lines via Core API.
    """
    date_str = slate_date.strftime("%Y%m%d")
    events, err = _fetch_espn_scoreboard_raw(date_str)
    if err and not events:
        return [], err

    snapshot = _load_odds_snapshot()
    snapshot_dirty = False
    games_out: list[dict] = []
    missing_odds_tasks: list[dict] = []

    for ev in events:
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

        event_id = str(ev.get("id", ""))
        comp_id = str(comp.get("id", event_id))
        home_abbr = home_team.get("abbreviation", "")
        away_abbr = away_team.get("abbreviation", "")
        neutral_site = bool(comp.get("neutralSite", False))

        raw_dt = pd.to_datetime(ev.get("date"), errors="coerce", utc=True)
        tipoff_et = raw_dt.tz_convert("America/New_York") if pd.notna(raw_dt) else pd.NaT

        status_type = comp.get("status", {}).get("type", {})
        state = status_type.get("state", "pre")
        short_detail = status_type.get("shortDetail", "")

        home_score = None
        away_score = None
        if state in ("in", "post"):
            away_score_raw = away_c.get("score", "")
            home_score_raw = home_c.get("score", "")
            status_display = f"{away_score_raw}-{home_score_raw} ({short_detail})"
            if state == "post":
                try:
                    home_score = int(home_score_raw)
                    away_score = int(away_score_raw)
                except (TypeError, ValueError):
                    pass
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

        if home_point is not None and event_id:
            snapshot[event_id] = {"home_point": home_point, "provider": provider}
            snapshot_dirty = True
        elif event_id in snapshot:
            home_point = snapshot[event_id].get("home_point")
            provider = snapshot[event_id].get("provider", "ESPN")

        game_dict = {
            "game_id": event_id,
            "comp_id": comp_id,
            "date": slate_date.isoformat(),
            "home_id": home_id,
            "away_id": away_id,
            "home_name_espn": home_team.get("shortDisplayName") or home_team.get("displayName", ""),
            "away_name_espn": away_team.get("shortDisplayName") or away_team.get("displayName", ""),
            "home_abbr": home_abbr,
            "away_abbr": away_abbr,
            "neutral_site": neutral_site,
            "tipoff_et": tipoff_et,
            "state": state,
            "status_display": status_display,
            "home_score": home_score,
            "away_score": away_score,
            "home_point": home_point,
            "over_under": over_under,
            "provider": provider,
        }
        games_out.append(game_dict)

        if backfill_completed_odds and home_point is None and state == "post" and event_id:
            missing_odds_tasks.append(game_dict)

    if missing_odds_tasks:
        with ThreadPoolExecutor(max_workers=12) as executor:
            futures = {
                executor.submit(
                    _fetch_core_event_spread,
                    g["game_id"],
                    g["comp_id"],
                    g["home_abbr"],
                    g["away_abbr"],
                ): g
                for g in missing_odds_tasks
            }
            for fut, g in futures.items():
                spread_val = fut.result()
                if spread_val is not None:
                    g["home_point"] = spread_val
                    g["provider"] = "ESPN"
                    snapshot[g["game_id"]] = {"home_point": spread_val, "provider": "ESPN"}
                    snapshot_dirty = True

    if snapshot_dirty:
        _save_odds_snapshot(snapshot)

    return games_out, err


@st.cache_resource(ttl=21600, show_spinner="Engineering opponent-adjusted features & tuning RidgeCV...")
def build_pipeline_artifacts(
    seasons: tuple[int, ...],
    test_season: int,
    ewm_span: int,
    prior_weight: float,
    min_games: int,
    include_live_season_in_fit: bool,
):
    raw = get_raw_data(seasons)
    latest_date = pd.to_datetime(raw["game_date"]).max()
    rolled, latest_stats = engineer_team_rolling_features(
        raw, ewm_span=ewm_span, prior_weight=prior_weight
    )
    games, current_elos = build_matchups_with_elo(rolled)

    clean = games[
        (games["games_played_home"] >= min_games)
        & (games["games_played_away"] >= min_games)
    ].dropna(subset=FEATURES + ["point_margin", "home_win"])

    eval_season = test_season if (clean["season"] == test_season).any() else int(clean["season"].max())
    train = clean[clean["season"] < eval_season]
    test = clean[clean["season"] == eval_season]

    eval_margin = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=RIDGE_ALPHAS))])
    eval_win = Pipeline(
        [("scaler", StandardScaler()), ("logreg", LogisticRegression(C=0.25, max_iter=1000))]
    )

    eval_margin.fit(train[FEATURES], train["point_margin"])
    eval_win.fit(train[FEATURES], train["home_win"])

    pred_margin = eval_margin.predict(test[FEATURES])
    pred_prob = eval_win.predict_proba(test[FEATURES])[:, 1]

    metrics = {
        "eval_season": eval_season,
        "test_games": len(test),
        "mae": mean_absolute_error(test["point_margin"], pred_margin),
        "rmse": root_mean_squared_error(test["point_margin"], pred_margin),
        "accuracy": accuracy_score(test["home_win"], pred_prob >= 0.5),
        "brier": brier_score_loss(test["home_win"], pred_prob),
        "log_loss": log_loss(test["home_win"], pred_prob),
        "best_alpha": float(eval_margin.named_steps["ridge"].alpha_),
    }

    live_train = clean if include_live_season_in_fit else clean[clean["season"] <= eval_season]
    margin_model = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=RIDGE_ALPHAS))])
    win_model = Pipeline(
        [("scaler", StandardScaler()), ("logreg", LogisticRegression(C=0.25, max_iter=1000))]
    )
    margin_model.fit(live_train[FEATURES], live_train["point_margin"])
    win_model.fit(live_train[FEATURES], live_train["home_win"])
    metrics["live_best_alpha"] = float(margin_model.named_steps["ridge"].alpha_)
    metrics["live_train_games"] = len(live_train)

    return games, latest_stats, current_elos, margin_model, win_model, metrics, latest_date


@st.cache_resource(ttl=21600, show_spinner=False)
def build_out_of_sample_lookup(
    _games: pd.DataFrame,
    track_season: int,
    ewm_span: int,
    prior_weight: float,
    min_games: int,
) -> dict[str, dict]:
    """
    Train strictly on seasons < `track_season` and pre-compute leak-free
    pre-game predictions keyed by ESPN `game_id` for completed games.
    """
    clean = _games.dropna(subset=FEATURES + ["point_margin", "home_win"]).copy()
    train = clean[
        (clean["season"] < track_season)
        & (clean["games_played_home"] >= min_games)
        & (clean["games_played_away"] >= min_games)
    ]

    if train.empty:
        return {}

    oos_margin = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=RIDGE_ALPHAS))])
    oos_win = Pipeline(
        [("scaler", StandardScaler()), ("logreg", LogisticRegression(C=0.25, max_iter=1000))]
    )
    oos_margin.fit(train[FEATURES], train["point_margin"])
    oos_win.fit(train[FEATURES], train["home_win"])

    season_games = clean[clean["season"] == track_season].copy()
    if season_games.empty:
        return {}

    season_games["pred_margin"] = oos_margin.predict(season_games[FEATURES])
    season_games["pred_home_prob"] = oos_win.predict_proba(season_games[FEATURES])[:, 1]

    lookup: dict[str, dict] = {}
    for _, row in season_games.iterrows():
        gid = str(row["game_id"])
        lookup[gid] = {
            "pred_margin": float(row["pred_margin"]),
            "pred_home_prob": float(row["pred_home_prob"]),
            "games_played_home": int(row["games_played_home"]),
            "games_played_away": int(row["games_played_away"]),
        }

    return lookup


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
    game_date=None,
) -> tuple[float, float]:
    feat_dict = build_feature_row(
        h_row, a_row, neutral_site=neutral_site, game_date=game_date
    )
    X = pd.DataFrame([feat_dict])[FEATURES]
    pred_spread = float(margin_model.predict(X)[0])
    home_win_prob = float(win_model.predict_proba(X)[0, 1])
    return pred_spread, home_win_prob


def build_comparison_table(h_row: pd.Series, a_row: pd.Series, game_date=None) -> pd.DataFrame:
    h_rest = int(compute_days_rest(h_row.get("last_game_date"), game_date))
    a_rest = int(compute_days_rest(a_row.get("last_game_date"), game_date))

    return pd.DataFrame(
        {
            "Metric": [
                "Adj. Net Efficiency (pts/100)",
                "Adj. Off. Efficiency (pts/100)",
                "Adj. Def. Efficiency (pts/100)",
                "Elo Rating",
                "2-Point FG% (Offense)",
                "3-Point FG% (Regressed)",
                "3-Point Attempt Rate",
                "Turnover Rate (Offense)",
                "Off. Rebound Rate",
                "Free-Throw Rate",
                "Opp. 2-Point FG% Allowed",
                "Opp. 3-Point FG% Allowed",
                "Forced Turnover Rate",
                "Opp. Off. Rebound Rate Allowed",
                "Avg Pace (poss/game)",
                "Days Rest / Games Played",
            ],
            h_row["team_name"]: [
                f"{h_row['adj_net_eff']:+.1f}",
                round(h_row["adj_off_eff"], 1),
                round(h_row["adj_def_eff"], 1),
                round(float(h_row["elo"]), 1),
                f"{h_row['roll_two_pt_pct']:.1%}",
                f"{h_row['roll_three_pt_pct']:.1%}",
                f"{h_row['roll_three_pa_rate']:.1%}",
                f"{h_row['roll_tov_rate']:.1%}",
                f"{h_row['roll_oreb_rate']:.1%}",
                f"{h_row['roll_ft_rate']:.1%}",
                f"{h_row['roll_opp_two_pt_pct']:.1%}",
                f"{h_row['roll_opp_three_pt_pct']:.1%}",
                f"{h_row['roll_opp_tov_rate']:.1%}",
                f"{h_row['roll_opp_oreb_rate']:.1%}",
                round(h_row["roll_poss"], 1),
                f"{h_rest}d rest • {int(h_row['games_played'])} GP",
            ],
            a_row["team_name"]: [
                f"{a_row['adj_net_eff']:+.1f}",
                round(a_row["adj_off_eff"], 1),
                round(a_row["adj_def_eff"], 1),
                round(float(a_row["elo"]), 1),
                f"{a_row['roll_two_pt_pct']:.1%}",
                f"{a_row['roll_three_pt_pct']:.1%}",
                f"{a_row['roll_three_pa_rate']:.1%}",
                f"{a_row['roll_tov_rate']:.1%}",
                f"{a_row['roll_oreb_rate']:.1%}",
                f"{a_row['roll_ft_rate']:.1%}",
                f"{a_row['roll_opp_two_pt_pct']:.1%}",
                f"{a_row['roll_opp_three_pt_pct']:.1%}",
                f"{a_row['roll_opp_tov_rate']:.1%}",
                f"{a_row['roll_opp_oreb_rate']:.1%}",
                round(a_row["roll_poss"], 1),
                f"{a_rest}d rest • {int(a_row['games_played'])} GP",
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
    prior_weight = st.slider(
        "Preseason Prior Decay (games)",
        min_value=0,
        max_value=15,
        value=8,
        help="Games required for current-season opponent-adjusted efficiency to outweigh prior-season priors.",
    )
    min_games = st.slider("Min Games Filter (Training)", min_value=3, max_value=10, value=5)
    include_live_season = st.checkbox(
        "Include 2026–27 games in model weights",
        value=False,
        help="Keep unchecked in December so early-season small samples do not shift regression weights; enable in January.",
    )

    if st.button("Refresh Latest Data & Lines", use_container_width=True):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

seasons_to_load = (2022, 2023, 2024, 2025, 2026, 2027)
try:
    games_df, latest_stats, current_elos, margin_model, win_model, metrics, latest_date = build_pipeline_artifacts(
        seasons=seasons_to_load,
        test_season=2026,
        ewm_span=ewm_span,
        prior_weight=float(prior_weight),
        min_games=min_games,
        include_live_season_in_fit=include_live_season,
    )
except Exception as exc:
    st.error(f"Data pipeline initialization error: {exc}")
    st.stop()

available_seasons = sorted(latest_stats["season"].unique())
active_rating_season = (
    current_season if current_season in available_seasons else int(max(available_seasons))
)
if active_rating_season != current_season:
    st.info(
        f"Season {current_season} box scores are not published yet on SportsDataverse; "
        f"displaying {active_rating_season} team ratings."
    )

st.caption(
    f"SportsDataverse D1 box scores through {latest_date.strftime('%B %d, %Y')} • "
    f"Opponent-Adjusted Efficiency + Decaying Priors + RidgeCV (α={metrics['live_best_alpha']:.1f})"
)

pool = (
    latest_stats[latest_stats["season"] == active_rating_season]
    .dropna(subset=["adj_off_eff", "adj_def_eff", "roll_two_pt_pct", "roll_poss"])
    .copy()
)
pool["elo"] = pool["team_id"].map(lambda tid: current_elos.get(tid, 1500.0))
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

    espn_games, espn_err = fetch_espn_scoreboard(selected_date, backfill_completed_odds=False)
    if espn_err:
        st.warning(espn_err)

    if not espn_games:
        try:
            sdv_sched = load_sdv_schedule(active_rating_season)
            day_sdv = sdv_sched[sdv_sched["slate_date"] == selected_date]
            for _, g in day_sdv.iterrows():
                if pd.isna(g["home_id_int"]) or pd.isna(g["away_id_int"]):
                    continue
                tip_dt = g["tipoff_et"]
                espn_games.append(
                    {
                        "game_id": str(g.get("game_id", "")),
                        "comp_id": str(g.get("game_id", "")),
                        "date": selected_date.isoformat(),
                        "home_id": int(g["home_id_int"]),
                        "away_id": int(g["away_id_int"]),
                        "home_name_espn": "",
                        "away_name_espn": "",
                        "home_abbr": "",
                        "away_abbr": "",
                        "neutral_site": bool(g["is_neutral"]),
                        "tipoff_et": tip_dt,
                        "state": "pre",
                        "status_display": tip_dt.strftime("%I:%M %p ET").lstrip("0")
                        if pd.notna(tip_dt)
                        else "Scheduled",
                        "home_score": None,
                        "away_score": None,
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
                h_row, a_row, margin_model, win_model, neutral, game_date=selected_date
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
    et_today = datetime.now(ZoneInfo("America/New_York")).date()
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
            h_row, a_row, margin_model, win_model, neutral_site, game_date=et_today
        )
        away_prob = 1.0 - home_prob
        comp_df = build_comparison_table(h_row, a_row, game_date=et_today)

        today_games, _ = fetch_espn_scoreboard(et_today, backfill_completed_odds=False)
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

        h_rest = int(compute_days_rest(h_row.get("last_game_date"), et_today))
        a_rest = int(compute_days_rest(a_row.get("last_game_date"), et_today))

        st.divider()
        m1, m2, m3, m4, m5 = st.columns([1.3, 1.25, 0.9, 0.9, 1.0])
        with m1:
            render_card("Projected Fair Spread", spread_html, "Opponent-adjusted line")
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
            render_card("Venue & Rest", venue_html, f"Rest: {h_rest}d vs {a_rest}d")

        st.write(f"**Win Probability Split ({h_row['team_name']} vs. {a_row['team_name']})**")
        st.progress(min(max(home_prob, 0.0), 1.0))

        st.subheader("Pre-Game Opponent-Adjusted & Four Factors Comparison")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

# === TAB 3: DAY-TO-DAY MODEL VS. ESPN SPREAD & OUTCOME TRACKER ===
with tab_daily:
    st.subheader("Day-to-Day Model vs. ESPN Spread & Outcome Tracker")
    st.caption(
        "Evaluates completed games on Straight-Up (SU) winner accuracy and "
        "Against-The-Spread (ATS) performance against ESPN spreads. "
        "Tip: Set Min Spread Edge to 3.0+ pts to isolate high-conviction model disagreements."
    )

    et_today = datetime.now(ZoneInfo("America/New_York")).date()
    t_col1, t_col2, t_col3 = st.columns([1, 1, 1.2])
    with t_col1:
        start_date = st.date_input(
            "Start Date (ET)",
            value=et_today - timedelta(days=7),
            key="tracker_start_date",
        )
    with t_col2:
        end_date = st.date_input(
            "End Date (ET)",
            value=et_today - timedelta(days=1),
            key="tracker_end_date",
        )
    with t_col3:
        min_edge = st.slider(
            "Min Spread Edge vs. ESPN (pts)",
            min_value=0.0,
            max_value=10.0,
            value=0.0,
            step=0.5,
            help="Filter ATS plays to games where the model disagrees with ESPN by at least X points.",
        )

    if start_date > end_date:
        st.error("Start Date must be on or before End Date.")
    elif (end_date - start_date).days > 45:
        st.warning("Please select a range of 45 days or fewer so ESPN historical odds load quickly.")
    else:
        oos_lookup = build_out_of_sample_lookup(
            games_df, active_rating_season, ewm_span, float(prior_weight), min_games
        )

        completed_games: list[dict] = []
        cur = start_date
        with st.spinner("Loading completed games and ESPN closing/pregame spreads..."):
            while cur <= end_date:
                day_events, _ = fetch_espn_scoreboard(cur, backfill_completed_odds=True)
                completed_games.extend(day_events)
                cur += timedelta(days=1)

        eval_records = []
        for g in completed_games:
            if g["state"] != "post" or g["home_score"] is None or g["away_score"] is None:
                continue

            hid = g["home_id"]
            aid = g["away_id"]
            if hid not in ratings_by_id.index or aid not in ratings_by_id.index:
                continue

            h_row = ratings_by_id.loc[hid]
            a_row = ratings_by_id.loc[aid]
            home_name = h_row["team_name"]
            away_name = a_row["team_name"]
            gid = g["game_id"]

            if gid in oos_lookup:
                model_home_margin = oos_lookup[gid]["pred_margin"]
                model_home_prob = oos_lookup[gid]["pred_home_prob"]
            else:
                model_home_margin, model_home_prob = predict_matchup_rows(
                    h_row, a_row, margin_model, win_model, g["neutral_site"], game_date=g["date"]
                )

            actual_home_margin = g["home_score"] - g["away_score"]
            if actual_home_margin == 0:
                continue

            espn_spread = g["home_point"]

            model_picked_home = model_home_margin > 0
            actual_home_won = actual_home_margin > 0
            model_su_correct = model_picked_home == actual_home_won

            espn_su_correct = None
            if espn_spread is not None and espn_spread != 0:
                espn_picked_home = espn_spread < 0
                espn_su_correct = espn_picked_home == actual_home_won

            model_edge = None
            ats_pick = None
            ats_result = None
            model_ae = abs(model_home_margin - actual_home_margin)
            espn_ae = None
            espn_line_str = "—"

            if espn_spread is not None:
                if abs(espn_spread) < 0.05:
                    espn_line_str = "PK"
                elif espn_spread < 0:
                    espn_line_str = f"{home_name} {espn_spread:.1f}"
                else:
                    espn_line_str = f"{away_name} -{espn_spread:.1f}"

                espn_implied_margin = -espn_spread
                espn_ae = abs(espn_implied_margin - actual_home_margin)

                model_edge = model_home_margin - espn_implied_margin
                cover_margin = actual_home_margin + espn_spread

                if abs(model_edge) >= min_edge:
                    if model_edge > 0:
                        ats_pick = f"{home_name} ({espn_spread:+.1f})"
                        ats_result = (
                            "PUSH"
                            if abs(cover_margin) < 1e-6
                            else ("COVER" if cover_margin > 0 else "LOSS")
                        )
                    elif model_edge < 0:
                        ats_pick = f"{away_name} ({-espn_spread:+.1f})"
                        ats_result = (
                            "PUSH"
                            if abs(cover_margin) < 1e-6
                            else ("COVER" if cover_margin < 0 else "LOSS")
                        )

            matchup_label = (
                f"{away_name} vs. {home_name}"
                if g["neutral_site"]
                else f"{away_name} @ {home_name}"
            )
            pick_team = home_name if model_picked_home else away_name
            pick_prob = model_home_prob if model_picked_home else (1.0 - model_home_prob)

            eval_records.append(
                {
                    "Date": g["date"],
                    "Matchup": matchup_label,
                    "Final": f"{away_name} {g['away_score']} - {home_name} {g['home_score']}",
                    "Actual Margin": actual_home_margin,
                    "Model Proj": format_spread_text(home_name, away_name, model_home_margin),
                    "ESPN Line": espn_line_str,
                    "Edge vs ESPN": round(model_edge, 1) if model_edge is not None else None,
                    "SU Pick": f"{pick_team} ({pick_prob:.0%})",
                    "SU Correct": model_su_correct,
                    "ESPN Fav Won": espn_su_correct,
                    "ATS Pick": ats_pick if ats_pick else "—",
                    "ATS Result": ats_result,
                    "Model Error": round(model_ae, 1),
                    "ESPN Error": round(espn_ae, 1) if espn_ae is not None else None,
                }
            )

        if not eval_records:
            st.info("No completed D1 games found in the selected date range.")
        else:
            eval_df = pd.DataFrame(eval_records)

            total_games = len(eval_df)
            su_wins = int(eval_df["SU Correct"].sum())
            su_losses = total_games - su_wins
            su_pct = (su_wins / total_games) * 100.0

            espn_su_df = eval_df.dropna(subset=["ESPN Fav Won"])
            espn_su_pct = (
                float(espn_su_df["ESPN Fav Won"].mean() * 100.0) if not espn_su_df.empty else 0.0
            )

            ats_graded = eval_df[eval_df["ATS Result"].isin(["COVER", "LOSS"])]
            ats_wins = int((ats_graded["ATS Result"] == "COVER").sum())
            ats_losses = int((ats_graded["ATS Result"] == "LOSS").sum())
            ats_pushes = int((eval_df["ATS Result"] == "PUSH").sum())
            ats_decided = ats_wins + ats_losses
            ats_pct = (ats_wins / ats_decided * 100.0) if ats_decided > 0 else 0.0
            units_net = (ats_wins * (100.0 / 110.0)) - ats_losses

            lined_df = eval_df.dropna(subset=["ESPN Error"])
            model_mae = (
                float(lined_df["Model Error"].mean())
                if not lined_df.empty
                else float(eval_df["Model Error"].mean())
            )
            espn_mae = float(lined_df["ESPN Error"].mean()) if not lined_df.empty else float("nan")

            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "Straight-Up Accuracy",
                f"{su_pct:.1f}% ({su_wins}-{su_losses})",
                delta=f"{su_pct - espn_su_pct:+.1f}% vs ESPN Fav" if not espn_su_df.empty else None,
            )
            k2.metric(
                "ATS Record vs. ESPN",
                f"{ats_wins}-{ats_losses}-{ats_pushes}" if (ats_decided + ats_pushes) > 0 else "No Lined Games",
                delta=f"{ats_pct:.1f}% Cover ({units_net:+.2f}u)" if ats_decided > 0 else None,
            )
            k3.metric(
                "Model Margin MAE",
                f"{model_mae:.2f} pts",
                delta=f"{espn_mae - model_mae:+.2f} pts vs ESPN" if pd.notna(espn_mae) else None,
                help="Positive delta means your model's margin error was lower (better) than ESPN's spread.",
            )
            k4.metric(
                "ESPN Spread MAE",
                f"{espn_mae:.2f} pts" if pd.notna(espn_mae) else "N/A",
                delta=f"{len(lined_df)}/{total_games} games with lines",
                delta_color="off",
            )

            daily_summary = (
                eval_df.groupby("Date", as_index=False)
                .agg(
                    Games=("Matchup", "count"),
                    SU_Wins=("SU Correct", "sum"),
                    ATS_Covers=("ATS Result", lambda s: (s == "COVER").sum()),
                    ATS_Losses=("ATS Result", lambda s: (s == "LOSS").sum()),
                    ATS_Pushes=("ATS Result", lambda s: (s == "PUSH").sum()),
                    Model_MAE=("Model Error", "mean"),
                    ESPN_MAE=("ESPN Error", "mean"),
                )
                .sort_values("Date", ascending=True)
                .reset_index(drop=True)
            )

            daily_summary["SU Record"] = (
                daily_summary["SU_Wins"].astype(int).astype(str)
                + "-"
                + (daily_summary["Games"] - daily_summary["SU_Wins"]).astype(int).astype(str)
            )
            daily_summary["SU %"] = (daily_summary["SU_Wins"] / daily_summary["Games"] * 100.0).round(1)
            daily_summary["ATS Record"] = (
                daily_summary["ATS_Covers"].astype(int).astype(str)
                + "-"
                + daily_summary["ATS_Losses"].astype(int).astype(str)
                + "-"
                + daily_summary["ATS_Pushes"].astype(int).astype(str)
            )
            ats_denom = (daily_summary["ATS_Covers"] + daily_summary["ATS_Losses"]).replace(0, np.nan)
            daily_summary["ATS %"] = (daily_summary["ATS_Covers"] / ats_denom * 100.0).round(1)
            daily_summary["Daily Net Units"] = (
                (daily_summary["ATS_Covers"] * (100.0 / 110.0)) - daily_summary["ATS_Losses"]
            ).round(2)
            daily_summary["Cumulative Net Units"] = daily_summary["Daily Net Units"].cumsum().round(2)
            daily_summary["Model_MAE"] = daily_summary["Model_MAE"].round(2)
            daily_summary["ESPN_MAE"] = daily_summary["ESPN_MAE"].round(2)

            if len(daily_summary) > 1:
                st.divider()
                ch1, ch2 = st.columns(2)
                chart_df = daily_summary.set_index("Date")
                with ch1:
                    st.markdown("**Cumulative ATS Units vs. ESPN (-110)**")
                    st.line_chart(chart_df[["Cumulative Net Units"]], height=260)
                with ch2:
                    st.markdown("**Daily Margin Error (MAE) — Model vs. ESPN**")
                    st.line_chart(
                        chart_df[["Model_MAE", "ESPN_MAE"]].rename(
                            columns={"Model_MAE": "Model MAE", "ESPN_MAE": "ESPN MAE"}
                        ),
                        height=260,
                    )

            st.subheader("Daily Performance Breakdown")
            summary_cols = [
                "Date",
                "Games",
                "SU Record",
                "SU %",
                "ATS Record",
                "ATS %",
                "Daily Net Units",
                "Cumulative Net Units",
                "Model_MAE",
                "ESPN_MAE",
            ]
            st.dataframe(
                daily_summary.sort_values("Date", ascending=False)[summary_cols].rename(
                    columns={"Model_MAE": "Model MAE", "ESPN_MAE": "ESPN MAE"}
                ),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "SU %": st.column_config.NumberColumn(format="%.1f%%"),
                    "ATS %": st.column_config.NumberColumn(format="%.1f%%"),
                    "Daily Net Units": st.column_config.NumberColumn(format="%+.2fu"),
                    "Cumulative Net Units": st.column_config.NumberColumn(format="%+.2fu"),
                    "Model MAE": st.column_config.NumberColumn(format="%.2f"),
                    "ESPN MAE": st.column_config.NumberColumn(format="%.2f"),
                },
            )

            st.subheader("Game-by-Game Predictions vs. ESPN & Actuals")
            audit_df = eval_df.sort_values(["Date", "Matchup"], ascending=[False, True]).copy()
            audit_df["SU Outcome"] = audit_df["SU Correct"].map({True: "Hit", False: "Miss"})
            audit_df["ATS Outcome"] = audit_df["ATS Result"].map(
                {"COVER": "Cover", "LOSS": "Loss", "PUSH": "Push"}
            ).fillna("—")

            audit_cols = [
                "Date",
                "Matchup",
                "Final",
                "Model Proj",
                "ESPN Line",
                "Edge vs ESPN",
                "SU Pick",
                "SU Outcome",
                "ATS Pick",
                "ATS Outcome",
                "Model Error",
                "ESPN Error",
            ]
            st.dataframe(
                audit_df[audit_cols],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Edge vs ESPN": st.column_config.NumberColumn(format="%+.1f pts"),
                    "Model Error": st.column_config.NumberColumn(format="%.1f pts"),
                    "ESPN Error": st.column_config.NumberColumn(format="%.1f pts"),
                },
            )

            csv_audit = audit_df[audit_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Daily Tracker Audit Log (CSV)",
                data=csv_audit,
                file_name=f"cbb_vs_espn_tracker_{start_date}_to_{end_date}.csv",
                mime="text/csv",
            )

# === TAB 4: POWER RANKINGS ===
with tab_rankings:
    st.subheader(f"{active_rating_season} Season Power Rankings (Opponent-Adjusted)")
    min_gp_rank = st.slider("Minimum Games Played", 1, 15, 3)

    ranked = (
        pool[pool["games_played"] >= min_gp_rank]
        .sort_values("adj_net_eff", ascending=False)
        .reset_index(drop=True)
    )
    ranked.index = ranked.index + 1

    display_cols = ranked[
        [
            "team_name",
            "games_played",
            "adj_net_eff",
            "adj_off_eff",
            "adj_def_eff",
            "elo",
            "roll_two_pt_pct",
            "roll_three_pt_pct",
            "roll_poss",
        ]
    ].rename(
        columns={
            "team_name": "Team",
            "games_played": "GP",
            "adj_net_eff": "Adj Net",
            "adj_off_eff": "Adj Off",
            "adj_def_eff": "Adj Def",
            "elo": "Elo",
            "roll_two_pt_pct": "2PT%",
            "roll_three_pt_pct": "Reg 3PT%",
            "roll_poss": "Pace",
        }
    )
    st.dataframe(
        display_cols.style.format(
            {
                "Adj Net": "{:+.1f}",
                "Adj Off": "{:.1f}",
                "Adj Def": "{:.1f}",
                "Elo": "{:.1f}",
                "2PT%": "{:.1%}",
                "Reg 3PT%": "{:.1%}",
                "Pace": "{:.1f}",
            }
        ),
        use_container_width=True,
        height=600,
    )

# === TAB 5: BACKTEST PERFORMANCE ===
with tab_backtest:
    st.subheader(f"Walk-Forward Out-of-Sample Evaluation ({metrics['eval_season']} Season)")
    st.caption(
        f"Trained strictly on seasons prior to {metrics['eval_season']} • Evaluated on {metrics['test_games']:,} D1 games • "
        f"RidgeCV Optimal α = {metrics['best_alpha']:.1f}"
    )

    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("Margin MAE", f"{metrics['mae']:.2f} pts")
    b2.metric("Margin RMSE", f"{metrics['rmse']:.2f} pts")
    b3.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    b4.metric("Brier Score", f"{metrics['brier']:.4f}")
    b5.metric("Log Loss", f"{metrics['log_loss']:.4f}")
