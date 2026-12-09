import html
import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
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
    LEAGUE_AVG_FT,
    SDV_MBB_REPOS,
    _build_http_session,
    _fetch_release_asset_map,
    _has_parquet_engine,
    _to_bool_series,
    archive_closing_spreads,
    build_feature_row,
    build_matchups_with_elo,
    compute_days_rest,
    compute_sample_weights,
    engineer_team_rolling_features,
    load_closing_spreads_archive,
    load_seasons,
    predict_with_market_prior,
    train_residual_model,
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
CLOSING_ARCHIVE_PATH = Path("espn_closing_spreads.csv")
RIDGE_ALPHAS = np.logspace(0.5, 3.0, 25)
CACHE_TTL = 21600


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
        if disk_data:
            archive_closing_spreads(disk_data, CLOSING_ARCHIVE_PATH)
    return st.session_state["espn_odds_snapshot"]


def _save_odds_snapshot(cache: dict[str, dict]) -> None:
    st.session_state["espn_odds_snapshot"] = cache
    try:
        ODDS_CACHE_PATH.write_text(json.dumps(cache, indent=2))
    except Exception:
        pass
    archive_closing_spreads(cache, CLOSING_ARCHIVE_PATH)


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
@st.cache_data(ttl=CACHE_TTL, show_spinner="Downloading SportsDataverse seasons...")
def get_raw_data(seasons: tuple[int, ...]) -> pd.DataFrame:
    return load_seasons(list(seasons))


@st.cache_data(ttl=CACHE_TTL, show_spinner="Loading backup schedule...")
def load_sdv_schedule(season: int) -> pd.DataFrame:
    if not _has_parquet_engine():
        raise ImportError("No Parquet engine found. Install pyarrow (`pip install pyarrow`).")

    session = _build_http_session()
    tag = "espn_mens_college_basketball_schedules"
    extensions = [".parquet", ".csv.gz"]
    prefixes = ["schedule", "mbb_schedule"]
    sched = None

    asset_maps: dict[str, dict[str, str]] = {}
    for repo in SDV_MBB_REPOS:
        amap = _fetch_release_asset_map(session, repo, tag)
        if amap:
            asset_maps[repo] = amap
            break

    candidate_urls: list[tuple[str, str]] = []
    for repo, amap in asset_maps.items():
        for ext in extensions:
            for prefix in prefixes:
                fname = f"{prefix}_{season}{ext}"
                if fname in amap:
                    candidate_urls.append((ext, amap[fname]))

    for repo in SDV_MBB_REPOS:
        for ext in extensions:
            for prefix in prefixes:
                url = f"https://github.com/{repo}/releases/download/{tag}/{prefix}_{season}{ext}"
                if not any(u == url for _, u in candidate_urls):
                    candidate_urls.append((ext, url))

    for ext, url in candidate_urls:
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


@st.cache_resource(ttl=CACHE_TTL, show_spinner="Engineering opponent-adjusted features & tuning RidgeCV...")
def build_pipeline_artifacts(
    seasons: tuple[int, ...],
    test_season: int,
    ewm_span: int,
    prior_weight: float,
    min_games: int,
    include_live_season_in_fit: bool,
    archive_count: int = 0,
    feature_schema: tuple[str, ...] = tuple(FEATURES),
):
    feat_cols = list(feature_schema)
    raw = get_raw_data(seasons)
    latest_date = pd.to_datetime(raw["game_date"]).max()
    rolled, latest_stats = engineer_team_rolling_features(
        raw, ewm_span=ewm_span, prior_weight=prior_weight
    )
    games, current_elos = build_matchups_with_elo(rolled)

    clean = games[
        (games["games_played_home"] >= min_games)
        & (games["games_played_away"] >= min_games)
    ].dropna(subset=feat_cols + ["point_margin", "home_win"])

    eval_season = test_season if (clean["season"] == test_season).any() else int(clean["season"].max())
    train = clean[clean["season"] < eval_season]
    test = clean[clean["season"] == eval_season]

    w_eval = compute_sample_weights(train)
    eval_margin = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=RIDGE_ALPHAS))])
    eval_win = Pipeline(
        [("scaler", StandardScaler()), ("logreg", LogisticRegression(C=0.25, max_iter=1000))]
    )

    eval_margin.fit(train[feat_cols], train["point_margin"], ridge__sample_weight=w_eval)
    eval_win.fit(train[feat_cols], train["home_win"], logreg__sample_weight=w_eval)

    pred_margin = eval_margin.predict(test[feat_cols])
    pred_prob = eval_win.predict_proba(test[feat_cols])[:, 1]
    actual_eval_margin = (
        test["raw_point_margin"] if "raw_point_margin" in test.columns else test["point_margin"]
    )

    metrics = {
        "eval_season": eval_season,
        "test_games": len(test),
        "mae": mean_absolute_error(actual_eval_margin, pred_margin),
        "rmse": root_mean_squared_error(actual_eval_margin, pred_margin),
        "accuracy": accuracy_score(test["home_win"], pred_prob >= 0.5),
        "brier": brier_score_loss(test["home_win"], pred_prob),
        "log_loss": log_loss(test["home_win"], pred_prob),
        "best_alpha": float(eval_margin.named_steps["ridge"].alpha_),
    }

    live_train = clean if include_live_season_in_fit else clean[clean["season"] <= eval_season]
    w_live = compute_sample_weights(live_train)
    margin_model = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=RIDGE_ALPHAS))])
    win_model = Pipeline(
        [("scaler", StandardScaler()), ("logreg", LogisticRegression(C=0.25, max_iter=1000))]
    )
    margin_model.fit(live_train[feat_cols], live_train["point_margin"], ridge__sample_weight=w_live)
    win_model.fit(live_train[feat_cols], live_train["home_win"], logreg__sample_weight=w_live)
    metrics["live_best_alpha"] = float(margin_model.named_steps["ridge"].alpha_)
    metrics["live_train_games"] = len(live_train)

    spreads_archive = load_closing_spreads_archive(CLOSING_ARCHIVE_PATH)
    residual_bundle = train_residual_model(
        live_train, spreads_archive, feature_cols=feat_cols, min_samples=150
    )

    return (
        games,
        latest_stats,
        current_elos,
        margin_model,
        win_model,
        residual_bundle,
        metrics,
        latest_date,
    )
    @st.cache_resource(ttl=CACHE_TTL, show_spinner=False)
def build_out_of_sample_lookup(
    _games: pd.DataFrame,
    track_season: int,
    ewm_span: int,
    prior_weight: float,
    min_games: int,
    use_market_prior: bool = True,
    archive_count: int = 0,
    feature_schema: tuple[str, ...] = tuple(FEATURES),
) -> dict[str, dict]:
    """
    Train strictly on seasons < `track_season` and pre-compute leak-free
    pre-game predictions keyed by ESPN `game_id` for completed games.
    """
    feat_cols = [c for c in feature_schema if c in _games.columns]
    if not feat_cols:
        return {}

    clean = _games.dropna(subset=feat_cols + ["point_margin", "home_win"]).copy()
    train = clean[
        (clean["season"] < track_season)
        & (clean["games_played_home"] >= min_games)
        & (clean["games_played_away"] >= min_games)
    ]

    if train.empty:
        return {}

    w_oos = compute_sample_weights(train)
    oos_margin = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=RIDGE_ALPHAS))])
    oos_win = Pipeline(
        [("scaler", StandardScaler()), ("logreg", LogisticRegression(C=0.25, max_iter=1000))]
    )
    oos_margin.fit(train[feat_cols], train["point_margin"], ridge__sample_weight=w_oos)
    oos_win.fit(train[feat_cols], train["home_win"], logreg__sample_weight=w_oos)

    spreads_archive = load_closing_spreads_archive(CLOSING_ARCHIVE_PATH)
    oos_residual_bundle = train_residual_model(
        train, spreads_archive, feature_cols=feat_cols, min_samples=150
    )
    spread_map = (
        dict(zip(spreads_archive["game_id"], spreads_archive["home_point"]))
        if not spreads_archive.empty
        else {}
    )

    season_games = clean[clean["season"] == track_season].copy()
    if season_games.empty:
        return {}

    raw_preds = oos_margin.predict(season_games[feat_cols])
    box_probs = oos_win.predict_proba(season_games[feat_cols])[:, 1]

    lookup: dict[str, dict] = {}
    for idx, (_, row) in enumerate(season_games.iterrows()):
        gid = str(row["game_id"]).replace(".0", "")
        raw_m = float(raw_preds[idx])
        hp = spread_map.get(gid)

        if use_market_prior and hp is not None and pd.notna(hp):
            feat_dict = {c: float(row[c]) for c in feat_cols}
            final_m, mode_str = predict_with_market_prior(
                feat_dict=feat_dict,
                raw_margin_pred=raw_m,
                home_point=float(hp),
                residual_bundle=oos_residual_bundle,
            )
            home_p = float(1.0 / (1.0 + np.exp(-final_m / 6.75)))
        else:
            final_m = raw_m
            mode_str = "Box-Score Only"
            home_p = float(box_probs[idx])

        lookup[gid] = {
            "pred_margin": final_m,
            "raw_box_margin": raw_m,
            "pred_home_prob": home_p,
            "pred_mode": mode_str,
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
    home_point: float | None = None,
    residual_bundle: dict | None = None,
    use_market_prior: bool = True,
) -> tuple[float, float, float, str]:
    """
    Returns (final_pred_spread, raw_box_spread, home_win_prob, prediction_mode).
    """
    feat_dict = build_feature_row(
        h_row, a_row, neutral_site=neutral_site, game_date=game_date
    )
    margin_cols = list(getattr(margin_model, "feature_names_in_", FEATURES))
    X_margin = pd.DataFrame([{c: feat_dict.get(c, 0.0) for c in margin_cols}])[margin_cols]
    raw_spread = float(margin_model.predict(X_margin)[0])

    win_cols = list(getattr(win_model, "feature_names_in_", margin_cols))
    X_win = pd.DataFrame([{c: feat_dict.get(c, 0.0) for c in win_cols}])[win_cols]
    box_win_prob = float(win_model.predict_proba(X_win)[0, 1])

    if use_market_prior and home_point is not None:
        final_spread, mode_label = predict_with_market_prior(
            feat_dict=feat_dict,
            raw_margin_pred=raw_spread,
            home_point=home_point,
            residual_bundle=residual_bundle,
        )
        home_win_prob = float(1.0 / (1.0 + np.exp(-final_spread / 6.75)))
    else:
        final_spread = raw_spread
        mode_label = "Box-Score Only"
        home_win_prob = box_win_prob

    return final_spread, raw_spread, home_win_prob, mode_label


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
                "Adj. 2-Point FG% (Offense)",
                "3-Point FG% (Regressed)",
                "3-Point Attempt Rate",
                "Free-Throw FG% (Regressed)",
                "Adj. Turnover Rate (Offense)",
                "Adj. Off. Rebound Rate",
                "Adj. Free-Throw Rate",
                "Adj. Opp. 2-Point FG% Allowed",
                "Opp. 3-Point FG% Allowed",
                "Adj. Forced Turnover Rate",
                "Adj. Opp. Off. Rebound Allowed",
                "Avg Tempo (40-min poss/game)",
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
                f"{h_row.get('roll_ft_pct', LEAGUE_AVG_FT):.1%}",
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
                f"{a_row.get('roll_ft_pct', LEAGUE_AVG_FT):.1%}",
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

initial_snapshot = _load_odds_snapshot()
initial_archive = load_closing_spreads_archive(CLOSING_ARCHIVE_PATH)
archived_spread_count = len(initial_archive)

with st.sidebar:
    st.header("Model Settings")
    current_season = st.selectbox("Active Season", options=[2027, 2026], index=0)
    use_market_prior = st.checkbox(
        "Anchor projections to ESPN lines (Injury/News Proxy)",
        value=True,
        help="Uses Residual RidgeCV (once 150+ closing lines are archived) or a 75/25 market warmup blend so injury news priced into spreads is respected.",
    )
    ewm_span = st.slider("Rolling EWMA Span (games)", min_value=5, max_value=20, value=10)
    prior_weight = st.slider(
        "Preseason Prior Decay (games)",
        min_value=0,
        max_value=15,
        value=4,
        help="Games required for current-season opponent-adjusted efficiency to outweigh prior-season priors.",
    )
    min_games = st.slider("Min Games Filter (Training)", min_value=3, max_value=10, value=5)
    include_live_season = st.checkbox(
        "Include 2026–27 games in model weights",
        value=False,
        help="Keep unchecked in December so early-season small samples do not shift regression weights; enable in January.",
    )

    st.caption(f"Archived closing spreads: **{archived_spread_count:,}** (Residual Ridge activates at 150)")

    if st.button("Refresh Latest Data & Lines", use_container_width=True):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

seasons_to_load = (2022, 2023, 2024, 2025, 2026, 2027)
try:
    (
        games_df,
        latest_stats,
        current_elos,
        margin_model,
        win_model,
        residual_bundle,
        metrics,
        latest_date,
    ) = build_pipeline_artifacts(
        seasons=seasons_to_load,
        test_season=2026,
        ewm_span=ewm_span,
        prior_weight=float(prior_weight),
        min_games=min_games,
        include_live_season_in_fit=include_live_season,
        archive_count=archived_spread_count,
        feature_schema=tuple(FEATURES),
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

residual_status = (
    f"Residual RidgeCV active (n={residual_bundle['n_samples']}, α={residual_bundle['alpha']:.0f})"
    if (use_market_prior and residual_bundle is not None)
    else (
        f"Market Warmup Blend active ({archived_spread_count}/150 lines archived)"
        if use_market_prior
        else "Pure Box-Score Mode"
    )
)
st.caption(
    f"SportsDataverse D1 box scores through {latest_date.strftime('%B %d, %Y')} • "
    f"Opp-Adj Four Factors + OT Norm + Weighted RidgeCV (α={metrics['live_best_alpha']:.1f}) • {residual_status}"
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

    c_date, c_search, c_edge, c_sort = st.columns([1.1, 1.5, 1.2, 1.3])
    with c_date:
        selected_date = st.date_input("Slate Date (ET)", value=et_today)
    with c_search:
        team_filter = st.text_input("Filter by team", placeholder="e.g. Tennessee, Duke...")
    with c_edge:
        edge_filter = st.selectbox(
            "Min ATS Edge",
            ["All Games", "2.5+ pts (Playable)", "4.0+ pts (Strong)", "6.0+ pts (Max Edge)"],
        )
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

            pred_spread, raw_box_spread, home_prob, mode_label = predict_matchup_rows(
                h_row,
                a_row,
                margin_model,
                win_model,
                neutral,
                game_date=selected_date,
                home_point=g["home_point"],
                residual_bundle=residual_bundle,
                use_market_prior=use_market_prior,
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
                    "_has_line": g["home_point"] is not None,
                    "Status / Tip (ET)": g["status_display"],
                    "Matchup": matchup_str,
                    "Site": "Neutral" if neutral else "Home",
                    "ESPN Spread": mkt_spread_str,
                    "Box-Score Line": format_spread_text(
                        h_row["team_name"], a_row["team_name"], raw_box_spread
                    ),
                    "Projected Line": format_spread_text(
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
            full_slate_df = pd.DataFrame(projections)
            lined_count = int(full_slate_df["_has_line"].sum())
            playable_count = int((full_slate_df["_has_line"] & (full_slate_df["_abs_edge"] >= 2.5)).sum())
            strong_count = int((full_slate_df["_has_line"] & (full_slate_df["_abs_edge"] >= 4.0)).sum())

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_card("D1 Slate Games", f"{len(full_slate_df)}", f"{lined_count} games with ESPN lines")
            with k2:
                render_card("Playable Edges (2.5+)", f"{playable_count}", "Filters out coin-flip noise")
            with k3:
                render_card("Strong Edges (4.0+)", f"{strong_count}", "Highest-conviction ATS plays")
            with k4:
                render_card(
                    "Projection Engine",
                    "Market-Anchored" if use_market_prior else "Box-Score Only",
                    "Residual Ridge / Warmup" if use_market_prior else "Pure team box features",
                )

            slate_df = full_slate_df.copy()

            if team_filter.strip():
                slate_df = slate_df[
                    slate_df["Matchup"].str.contains(team_filter.strip(), case=False, na=False)
                ]

            if edge_filter.startswith("2.5+"):
                slate_df = slate_df[slate_df["_has_line"] & (slate_df["_abs_edge"] >= 2.5)]
            elif edge_filter.startswith("4.0+"):
                slate_df = slate_df[slate_df["_has_line"] & (slate_df["_abs_edge"] >= 4.0)]
            elif edge_filter.startswith("6.0+"):
                slate_df = slate_df[slate_df["_has_line"] & (slate_df["_abs_edge"] >= 6.0)]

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

            display_df = slate_df.drop(
                columns=["_tip_sort", "_abs_spread", "_abs_edge", "_has_line"]
            ).copy()
            display_df["Home Win %"] = display_df["Home Win %"].map(lambda p: f"{p:.1%}")
            display_df["Away Win %"] = display_df["Away Win %"].map(lambda p: f"{p:.1%}")

            st.dataframe(display_df, use_container_width=True, hide_index=True)
            if skipped_non_d1 > 0:
                st.caption(f"Filtered out {skipped_non_d1} non-D1 exhibition/buy game(s).")


# === TAB 2: CUSTOM MATCHUP PREDICTOR ===
with tab_matchup:
    st.subheader("Custom Head-to-Head Matchup Simulator")

    if len(team_labels) < 2:
        st.warning("Not enough teams available to build a matchup.")
    else:
        col_away, col_home, col_site, col_mkt = st.columns([1.8, 1.8, 1.1, 1.3])
        with col_away:
            away_label = st.selectbox("Away Team", options=team_labels, index=0)
        with col_home:
            default_home_idx = 1 if len(team_labels) > 1 else 0
            home_label = st.selectbox("Home Team", options=team_labels, index=default_home_idx)
        with col_site:
            neutral_court = st.checkbox("Neutral Court", value=False)
            sim_date = st.date_input("Game Date", value=datetime.now(ZoneInfo("America/New_York")).date())
        with col_mkt:
            use_custom_line = st.checkbox("Anchor to Market Line", value=False)
            custom_home_spread = st.number_input(
                "Home Spread (e.g. -6.5)",
                min_value=-45.0,
                max_value=45.0,
                value=-3.5,
                step=0.5,
                disabled=not use_custom_line,
            )

        if away_label == home_label:
            st.info("Select two different teams to generate a projection.")
        else:
            h_row = label_to_row[home_label]
            a_row = label_to_row[away_label]
            sim_home_pt = float(custom_home_spread) if use_custom_line else None

            pred_spread, raw_box_spread, home_prob, mode_label = predict_matchup_rows(
                h_row,
                a_row,
                margin_model,
                win_model,
                neutral_court,
                game_date=sim_date,
                home_point=sim_home_pt,
                residual_bundle=residual_bundle,
                use_market_prior=use_custom_line,
            )
            away_prob = 1.0 - home_prob
            spread_txt = format_spread_text(h_row["team_name"], a_row["team_name"], pred_spread)
            box_txt = format_spread_text(h_row["team_name"], a_row["team_name"], raw_box_spread)
            fav_team = h_row["team_name"] if pred_spread >= 0 else a_row["team_name"]

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                sub_line = f"Box-Score Line: {box_txt}" if use_custom_line else f"Favored: {fav_team}"
                render_card("Projected Line", html.escape(spread_txt), sub_line)
            with c2:
                render_card(
                    f"{h_row['team_name']} Win %",
                    f"{home_prob:.1%}",
                    f"Fair ML: {prob_to_american_odds(home_prob)}",
                )
            with c3:
                render_card(
                    f"{a_row['team_name']} Win %",
                    f"{away_prob:.1%}",
                    f"Fair ML: {prob_to_american_odds(away_prob)}",
                )
            with c4:
                est_poss = 0.5 * (float(h_row["roll_poss"]) + float(a_row["roll_poss"]))
                render_card("Expected Tempo", f"{est_poss:.1f}", f"Mode: {mode_label}")

            st.markdown("#### Team Efficiency & Opponent-Adjusted Four Factors Comparison")
            comp_df = build_comparison_table(h_row, a_row, game_date=sim_date)
            st.dataframe(comp_df, use_container_width=True, hide_index=True)


# === TAB 3: DAILY OUT-OF-SAMPLE ACCURACY ===
with tab_daily:
    st.subheader("Daily Out-of-Sample Results & ATS Edge Breakdown")

    c_season, c_day, c_bucket = st.columns([1.0, 1.3, 1.2])
    with c_season:
        track_season = st.selectbox(
            "Tracking Season",
            options=sorted(available_seasons, reverse=True),
            index=0,
        )
    with c_day:
        default_track_date = (
            latest_date.date()
            if pd.notna(latest_date)
            else datetime.now(ZoneInfo("America/New_York")).date()
        )
        track_date = st.date_input(
            "Completed Slate Date (ET)", value=default_track_date, key="daily_acc_date"
        )
    with c_bucket:
        daily_edge_filter = st.selectbox(
            "Filter Graded Games by Edge",
            ["All Graded Games", "2.5+ pts Edge", "4.0+ pts Edge", "6.0+ pts Edge"],
        )

    oos_lookup = build_out_of_sample_lookup(
        games_df,
        track_season,
        ewm_span,
        float(prior_weight),
        min_games,
        use_market_prior=use_market_prior,
        archive_count=archived_spread_count,
        feature_schema=tuple(FEATURES),
    )
    completed_games, comp_err = fetch_espn_scoreboard(track_date, backfill_completed_odds=True)
    if comp_err:
        st.warning(comp_err)

    eval_rows = []
    for g in completed_games:
        if g["state"] != "post" or g["home_score"] is None or g["away_score"] is None:
            continue
        gid = str(g["game_id"]).replace(".0", "")
        if gid not in oos_lookup:
            continue

        pred = oos_lookup[gid]
        actual_margin = float(g["home_score"] - g["away_score"])
        pred_margin = pred["pred_margin"]
        home_prob = pred["pred_home_prob"]

        home_won = actual_margin > 0
        pred_home_win = home_prob >= 0.5
        su_correct = home_won == pred_home_win

        ats_result = "—"
        abs_edge = 0.0
        closing_str = "—"
        if g["home_point"] is not None:
            hp = float(g["home_point"])
            closing_str = (
                "PK"
                if abs(hp) < 0.05
                else (f"{g['home_name_espn']} {hp:.1f}" if hp < 0 else f"{g['away_name_espn']} -{hp:.1f}")
            )
            vegas_home_margin = -hp
            model_diff = pred_margin - vegas_home_margin
            abs_edge = abs(model_diff)
            actual_cover = actual_margin - vegas_home_margin
            if abs(actual_cover) < 1e-6:
                ats_result = "Push"
            elif abs_edge >= 0.5:
                picked_home_cover = model_diff > 0
                actual_home_cover = actual_cover > 0
                ats_result = "Win" if picked_home_cover == actual_home_cover else "Loss"

        eval_rows.append(
            {
                "_abs_edge": abs_edge,
                "Matchup": f"{g['away_name_espn']} @ {g['home_name_espn']}",
                "Final Score": f"{g['away_score']}-{g['home_score']}",
                "Closing Line": closing_str,
                "Actual Margin": f"{actual_margin:+.0f}",
                "Model Margin": f"{pred_margin:+.1f}",
                "Edge (pts)": f"{abs_edge:.1f}" if g["home_point"] is not None else "—",
                "Abs Error": abs(actual_margin - pred_margin),
                "Straight-Up": "Hit" if su_correct else "Miss",
                "ATS Result": ats_result,
            }
        )

    if not eval_rows:
        st.info(
            f"No matched out-of-sample completed D1 games found for {track_date.strftime('%B %d, %Y')} "
            f"(requires games meeting the {min_games}-game minimum filter in season {track_season})."
        )
    else:
        full_res_df = pd.DataFrame(eval_rows)
        su_acc = (full_res_df["Straight-Up"] == "Hit").mean()
        daily_mae = full_res_df["Abs Error"].mean()

        def _ats_bucket_summary(df_sub: pd.DataFrame, min_e: float) -> tuple[str, str]:
            sub = df_sub[df_sub["ATS Result"].isin(["Win", "Loss"]) & (df_sub["_abs_edge"] >= min_e)]
            if sub.empty:
                return "0-0", "No qualifying plays"
            wins = int((sub["ATS Result"] == "Win").sum())
            losses = int((sub["ATS Result"] == "Loss").sum())
            pct = wins / (wins + losses)
            return f"{wins}-{losses} ({pct:.0%})", f"{wins + losses} graded plays"

        all_ats_val, all_ats_sub = _ats_bucket_summary(full_res_df, 0.5)
        b25_val, b25_sub = _ats_bucket_summary(full_res_df, 2.5)
        b40_val, b40_sub = _ats_bucket_summary(full_res_df, 4.0)

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_card(
                "Straight-Up / Slate MAE",
                f"{su_acc:.1%} / {daily_mae:.1f}",
                f"{len(full_res_df)} completed D1 games",
            )
        with m2:
            render_card("All ATS (0.5+ Edge)", all_ats_val, all_ats_sub)
        with m3:
            render_card("Playable ATS (2.5+ Edge)", b25_val, b25_sub)
        with m4:
            render_card("Strong ATS (4.0+ Edge)", b40_val, b40_sub)

        res_df = full_res_df.copy()
        if daily_edge_filter.startswith("2.5+"):
            res_df = res_df[res_df["_abs_edge"] >= 2.5]
        elif daily_edge_filter.startswith("4.0+"):
            res_df = res_df[res_df["_abs_edge"] >= 4.0]
        elif daily_edge_filter.startswith("6.0+"):
            res_df = res_df[res_df["_abs_edge"] >= 6.0]

        res_df["Abs Error"] = res_df["Abs Error"].map(lambda x: f"{x:.1f}")
        res_df = res_df.drop(columns=["_abs_edge"])
        st.dataframe(res_df, use_container_width=True, hide_index=True)


# === TAB 4: POWER RANKINGS ===
with tab_rankings:
    st.subheader(f"{active_rating_season} Division I Power Rankings")

    rank_df = pool.sort_values("adj_net_eff", ascending=False).reset_index(drop=True)
    rank_df.insert(0, "Rank", np.arange(1, len(rank_df) + 1))

    display_ranks = pd.DataFrame(
        {
            "Rank": rank_df["Rank"],
            "Team": rank_df["team_name"],
            "GP": rank_df["games_played"].astype(int),
            "Adj. Net": rank_df["adj_net_eff"].map(lambda v: f"{v:+.2f}"),
            "Adj. Off": rank_df["adj_off_eff"].map(lambda v: f"{v:.1f}"),
            "Adj. Def": rank_df["adj_def_eff"].map(lambda v: f"{v:.1f}"),
            "Elo": rank_df["elo"].map(lambda v: f"{v:.0f}"),
            "Tempo": rank_df["roll_poss"].map(lambda v: f"{v:.1f}"),
            "Adj. 2P%": rank_df["roll_two_pt_pct"].map(lambda v: f"{v:.1%}"),
            "3P% (Reg)": rank_df["roll_three_pt_pct"].map(lambda v: f"{v:.1%}"),
            "FT% (Reg)": rank_df["roll_ft_pct"].map(lambda v: f"{v:.1%}"),
            "Adj. TOV%": rank_df["roll_tov_rate"].map(lambda v: f"{v:.1%}"),
            "Adj. OREB%": rank_df["roll_oreb_rate"].map(lambda v: f"{v:.1%}"),
        }
    )
    st.dataframe(display_ranks, use_container_width=True, hide_index=True)


# === TAB 5: BACKTEST PERFORMANCE ===
with tab_backtest:
    st.subheader(f"Holdout Backtest Performance (Season {metrics['eval_season']})")

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        render_card(
            "Straight-Up Accuracy",
            f"{metrics['accuracy']:.2%}",
            f"{metrics['test_games']:,} holdout games",
        )
    with b2:
        render_card(
            "Margin MAE / RMSE",
            f"{metrics['mae']:.2f} / {metrics['rmse']:.2f}",
            "Evaluated on uncapped raw margins",
        )
    with b3:
        render_card(
            "Log Loss / Brier",
            f"{metrics['log_loss']:.4f} / {metrics['brier']:.4f}",
            "Probability calibration",
        )
    with b4:
        render_card(
            "RidgeCV Alpha",
            f"{metrics['best_alpha']:.1f}",
            f"Live fit: {metrics['live_train_games']:,} games",
        )

    model_feature_cols = list(getattr(margin_model, "feature_names_in_", FEATURES))
    if residual_bundle is not None and len(residual_bundle["model"].coef_) == len(model_feature_cols):
        st.markdown(
            f"#### Standardized Feature Weights (Base Margin + Market Residual RidgeCV, n={residual_bundle['n_samples']}, α={residual_bundle['alpha']:.0f})"
        )
        coef_df = pd.DataFrame(
            {
                "Feature": model_feature_cols,
                "Base Spread Weight (Ridge)": margin_model.named_steps["ridge"].coef_,
                "Market Residual Weight (Ridge)": residual_bundle["model"].coef_,
                "Win Log-Odds Weight": win_model.named_steps["logreg"].coef_[0],
            }
        ).sort_values("Market Residual Weight (Ridge)", key=np.abs, ascending=False)
    else:
        st.markdown("#### Standardized Model Feature Weights")
        st.caption(
            f"Market-Residual RidgeCV weights will appear here automatically once 150 closing spreads "
            f"are archived in `espn_closing_spreads.csv` (currently {archived_spread_count}/150)."
        )
        coef_df = pd.DataFrame(
            {
                "Feature": model_feature_cols,
                "Spread Weight (Ridge)": margin_model.named_steps["ridge"].coef_,
                "Win Log-Odds Weight": win_model.named_steps["logreg"].coef_[0],
            }
        ).sort_values("Spread Weight (Ridge)", key=np.abs, ascending=False)

    st.dataframe(coef_df, use_container_width=True, hide_index=True)
