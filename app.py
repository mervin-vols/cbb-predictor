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
from sklearn.linear_model import LogisticRegression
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
    CalibratedMarginModel,
    _build_http_session,
    _ensure_writable_df,
    _fetch_release_asset_map,
    _has_parquet_engine,
    _to_bool_series,
    archive_closing_spreads,
    build_feature_row,
    build_matchups_with_elo,
    compute_days_rest,
    compute_sample_weights,
    engineer_team_rolling_features,
    fit_calibrated_margin_model,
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
TRACKER_LOG_PATH = Path("daily_tracker_log.csv")
RIDGE_ALPHAS = np.logspace(0.5, 3.0, 25)
CACHE_TTL = 21600

TRACKER_COLS = [
    "date",
    "game_id",
    "matchup",
    "home_name",
    "away_name",
    "neutral_site",
    "state",
    "status_display",
    "pred_spread",
    "open_home_point",
    "home_point",
    "close_home_point",
    "model_line",
    "open_line",
    "espn_line",
    "close_line",
    "value_edge",
    "abs_edge",
    "bet_grade",
    "pick_role",
    "units_risked",
    "home_win_prob",
    "mode",
    "su_pick",
    "ats_pick",
    "clv_pts",
    "home_score",
    "away_score",
    "final_score",
    "su_result",
    "ats_result",
    "cover_margin",
    "net_units",
    "locked_pregame",
    "updated_at",
]


# ---------------------------------------------------------------------------
# ESPN Odds Persistence & Parsing Helpers
# ---------------------------------------------------------------------------
def _load_odds_snapshot() -> dict[str, dict]:
    """Load saved pre-game ESPN spreads (open + close) from session state and local JSON cache."""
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

    sched = _ensure_writable_df(sched)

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
    Pull all D1 games, live/final scores, and pre-game opening & closing spreads for `slate_date`.
    Preserves first-seen opening spreads (`open_home_point`), updates closing spreads
    (`close_home_point`) up to tip-off (and on final settlement), and freezes lines during live play.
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
        live_home_point = None
        over_under = None
        provider = ""

        if odds_list:
            first_odds = odds_list[0]
            live_home_point = _parse_espn_home_spread(first_odds, home_abbr, away_abbr)
            ou_raw = first_odds.get("overUnder")
            if ou_raw is not None:
                try:
                    over_under = float(ou_raw)
                except (TypeError, ValueError):
                    over_under = None
            provider = first_odds.get("provider", {}).get("name", "ESPN")

        prev_entry = snapshot.get(event_id, {}) if event_id else {}
        stored_open = prev_entry.get("open_home_point")
        if stored_open is None:
            stored_open = prev_entry.get("home_point")
        stored_close = prev_entry.get("close_home_point")
        if stored_close is None:
            stored_close = prev_entry.get("home_point")

        open_home_point = stored_open
        close_home_point = stored_close

        if live_home_point is not None:
            if open_home_point is None:
                open_home_point = live_home_point
            if state in ("pre", "post") or close_home_point is None:
                close_home_point = live_home_point

            if event_id:
                new_snap = {
                    "home_point": close_home_point,
                    "open_home_point": open_home_point,
                    "close_home_point": close_home_point,
                    "provider": provider or prev_entry.get("provider", "ESPN"),
                }
                if snapshot.get(event_id) != new_snap:
                    snapshot[event_id] = new_snap
                    snapshot_dirty = True
        elif prev_entry:
            provider = prev_entry.get("provider", "ESPN")

        eff_home_point = close_home_point if close_home_point is not None else open_home_point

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
            "home_point": eff_home_point,
            "open_home_point": open_home_point,
            "close_home_point": close_home_point,
            "over_under": over_under,
            "provider": provider,
        }
        games_out.append(game_dict)

        if backfill_completed_odds and eff_home_point is None and state == "post" and event_id:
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
                    if g["open_home_point"] is None:
                        g["open_home_point"] = spread_val
                    g["close_home_point"] = spread_val
                    g["home_point"] = spread_val
                    g["provider"] = "ESPN"
                    snapshot[g["game_id"]] = {
                        "home_point": spread_val,
                        "open_home_point": g["open_home_point"],
                        "close_home_point": spread_val,
                        "provider": "ESPN",
                    }
                    snapshot_dirty = True

    if snapshot_dirty:
        _save_odds_snapshot(snapshot)

    return games_out, err


@st.cache_resource(
    ttl=CACHE_TTL,
    show_spinner="Engineering 3PT-luck-adjusted features & calibrating ensemble...",
)
def build_pipeline_artifacts(
    seasons: tuple[int, ...],
    test_season: int,
    ewm_span: int,
    prior_weight: float,
    min_games: int,
    include_live_season_in_fit: bool,
    archive_count: int = 0,
    feature_schema: tuple[str, ...] = tuple(FEATURES),
    calibration_version: str = "v4_tail_debiased",
):
    feat_cols = list(feature_schema)
    raw = _ensure_writable_df(get_raw_data(seasons))
    latest_date = pd.to_datetime(raw["game_date"]).max()
    rolled, latest_stats = engineer_team_rolling_features(
        raw, ewm_span=ewm_span, prior_weight=prior_weight
    )
    games, current_elos = build_matchups_with_elo(_ensure_writable_df(rolled))

    clean = games[
        (games["games_played_home"] >= min_games)
        & (games["games_played_away"] >= min_games)
    ].dropna(subset=feat_cols + ["point_margin", "home_win"]).copy()

    eval_season = test_season if (clean["season"] == test_season).any() else int(clean["season"].max())
    train = clean[clean["season"] < eval_season]
    test = clean[clean["season"] == eval_season]

    w_eval = compute_sample_weights(train)
    eval_margin = fit_calibrated_margin_model(train, feat_cols, alphas=RIDGE_ALPHAS)
    eval_win = Pipeline(
        [("scaler", StandardScaler()), ("logreg", LogisticRegression(C=0.25, max_iter=1000))]
    )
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
        "best_alpha": eval_margin.alpha_,
        "scale_factor": eval_margin.scale_factor,
        "tail_gamma": eval_margin.tail_gamma,
    }

    live_train = clean if include_live_season_in_fit else clean[clean["season"] <= eval_season]
    w_live = compute_sample_weights(live_train)
    margin_model = fit_calibrated_margin_model(live_train, feat_cols, alphas=RIDGE_ALPHAS)
    win_model = Pipeline(
        [("scaler", StandardScaler()), ("logreg", LogisticRegression(C=0.25, max_iter=1000))]
    )
    win_model.fit(live_train[feat_cols], live_train["home_win"], logreg__sample_weight=w_live)
    metrics["live_best_alpha"] = margin_model.alpha_
    metrics["live_scale_factor"] = margin_model.scale_factor
    metrics["live_tail_gamma"] = margin_model.tail_gamma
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
    calibration_version: str = "v4_tail_debiased",
) -> dict[str, dict]:
    """
    Train strictly on seasons < `track_season` and pre-compute leak-free
    pre-game predictions keyed by ESPN `game_id` for completed games.
    """
    feat_cols = [c for c in feature_schema if c in _games.columns]
    if not feat_cols:
        return {}

    clean = _ensure_writable_df(_games).dropna(subset=feat_cols + ["point_margin", "home_win"]).copy()
    train = clean[
        (clean["season"] < track_season)
        & (clean["games_played_home"] >= min_games)
        & (clean["games_played_away"] >= min_games)
    ]

    if train.empty:
        return {}

    w_oos = compute_sample_weights(train)
    oos_margin = fit_calibrated_margin_model(train, feat_cols, alphas=RIDGE_ALPHAS)
    oos_win = Pipeline(
        [("scaler", StandardScaler()), ("logreg", LogisticRegression(C=0.25, max_iter=1000))]
    )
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
# Prediction, Market Edge, Bet Grading & Daily Tracker Helpers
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


def _format_home_point_str(home_name: str, away_name: str, home_pt: float | None) -> str:
    """Format a home-perspective point spread into readable team notation."""
    if home_pt is None or pd.isna(home_pt):
        return "—"
    val = float(home_pt)
    if abs(val) < 0.05:
        return "PK"
    if val < 0:
        return f"{home_name} {val:.1f}"
    return f"{away_name} -{val:.1f}"


def classify_ats_side(pred_spread: float, home_pt: float | None) -> str:
    """Return 'Favorite', 'Underdog', 'Pick\'em', or '—' for the side the model backs ATS."""
    if home_pt is None or pd.isna(home_pt):
        return "—"
    vegas_home_margin = -float(home_pt)
    diff = float(pred_spread) - vegas_home_margin
    if abs(diff) < 0.1:
        return "—"
    if abs(vegas_home_margin) < 0.05:
        return "Pick'em"
    backs_home = diff > 0
    home_is_fav = vegas_home_margin > 0
    return "Favorite" if (backs_home == home_is_fav) else "Underdog"


def format_market_and_edge(
    home_name: str, away_name: str, pred_spread: float, home_pt: float | None
) -> tuple[str, str, float]:
    """
    Format ESPN's current spread and compute the model's edge against it.
    Returns (current_spread_str, edge_label_str, abs_edge_pts).
    """
    if home_pt is None or pd.isna(home_pt):
        return "—", "—", 0.0

    mkt_str = _format_home_point_str(home_name, away_name, home_pt)

    vegas_home_margin = -float(home_pt)
    diff = pred_spread - vegas_home_margin
    abs_edge = abs(diff)

    if abs_edge < 0.1:
        edge_str = "0.0 pts"
    elif diff > 0:
        sign = "+" if home_pt > 0 else ""
        edge_str = f"{home_name} {sign}{home_pt:.1f} (+{abs_edge:.1f})"
    else:
        away_pt = -float(home_pt)
        sign = "+" if away_pt > 0 else ""
        edge_str = f"{away_name} {sign}{away_pt:.1f} (+{abs_edge:.1f})"

    return mkt_str, edge_str, abs_edge


def evaluate_bet_signal(
    abs_edge: float,
    has_line: bool,
    mode_label: str,
    home_point: float | None = None,
    pred_spread: float | None = None,
) -> tuple[str, str, float]:
    """
    Classify a game's edge into a Bet Grade tier and compute Quarter-Kelly
    unit sizing (where 1.00u = 1% of bankroll at standard -110 odds), with
    a directional underdog-compression hurdle so mean-reversion alone does not
    over-select underdogs.
    Returns (grade_label, unit_display_str, numeric_units).
    """
    if not has_line:
        return "No Line", "—", 0.0

    is_box_only = "Box-Score" in mode_label
    is_residual = "Residual" in mode_label

    if is_box_only:
        pass_cut, lean_cut, play_max = 2.00, 3.00, 7.50
        eff_edge = 0.55 * abs_edge
    elif is_residual:
        pass_cut, lean_cut, play_max = 0.90, 1.40, 3.75
        eff_edge = abs_edge
    else:
        pass_cut, lean_cut, play_max = 0.85, 1.25, 3.00
        eff_edge = abs_edge

    is_big_spread_play = False
    abs_mkt = abs(float(home_point)) if home_point is not None and pd.notna(home_point) else 0.0

    if home_point is not None and pd.notna(home_point) and pred_spread is not None:
        vegas_home_margin = -float(home_point)
        pick_role = classify_ats_side(float(pred_spread), float(home_point))

        is_pure_compression = (
            pick_role == "Underdog"
            and abs(float(pred_spread)) < abs(vegas_home_margin)
            and np.sign(float(pred_spread)) == np.sign(vegas_home_margin)
        )
        if is_pure_compression:
            comp_penalty = 0.95 if is_box_only else 0.45
            pass_cut += comp_penalty
            lean_cut += comp_penalty

        if abs_mkt >= 10.0 and abs(float(pred_spread) - vegas_home_margin) >= 0.1:
            is_big_spread_play = True
            excess_spread = abs_mkt - 10.0
            surcharge_rate = 0.10 if is_box_only else 0.04
            surcharge = surcharge_rate * excess_spread
            pass_cut += surcharge
            lean_cut += surcharge

    if abs_edge < pass_cut:
        return "Pass", "0.00u", 0.0

    if abs_edge > play_max:
        return "Verify Injury", "0.00u (Verify)", 0.0

    grade = "Lean" if abs_edge < lean_cut else "Play"

    z = eff_edge / 11.0
    p_cover = float(1.0 / (1.0 + np.exp(-1.702 * z)))
    payout_b = 100.0 / 110.0
    full_kelly_pct = (p_cover - (1.0 - p_cover) / payout_b) * 100.0

    max_units = 3.00
    if is_big_spread_play:
        max_units = 1.00 if abs_mkt >= 16.0 else 1.25

    quarter_kelly_units = float(np.clip(0.25 * full_kelly_pct, 0.0, max_units))

    return grade, f"{quarter_kelly_units:.2f}u", quarter_kelly_units


def _compute_clv_pts(
    pred_spread: float,
    bet_home_point: float | None,
    close_home_point: float | None,
) -> float:
    """
    Compute signed Closing Line Value (CLV) in points for the side backed by `pred_spread`:
      CLV = side_sign * (bet_home_point - close_home_point)
    """
    if (
        bet_home_point is None
        or close_home_point is None
        or pd.isna(bet_home_point)
        or pd.isna(close_home_point)
    ):
        return np.nan

    model_cover_edge = float(pred_spread) + float(bet_home_point)
    if abs(model_cover_edge) < 0.05:
        return np.nan

    side_sign = 1.0 if model_cover_edge > 0 else -1.0
    return float(side_sign * (float(bet_home_point) - float(close_home_point)))


def _load_tracker_log() -> pd.DataFrame:
    """Load the persistent daily bet & result tracker CSV (migrating older schemas safely)."""
    if not TRACKER_LOG_PATH.exists():
        return pd.DataFrame(columns=TRACKER_COLS)
    try:
        df = pd.read_csv(TRACKER_LOG_PATH, dtype={"date": str, "game_id": str})
        for col in TRACKER_COLS:
            if col not in df.columns:
                df[col] = np.nan
        df["game_id"] = df["game_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
        df["date"] = df["date"].astype(str).str.strip()
        num_cols = [
            "pred_spread",
            "open_home_point",
            "home_point",
            "close_home_point",
            "abs_edge",
            "units_risked",
            "home_win_prob",
            "clv_pts",
            "cover_margin",
            "net_units",
        ]
        for num_col in num_cols:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

        df["open_home_point"] = df["open_home_point"].fillna(df["home_point"])
        df["close_home_point"] = df["close_home_point"].fillna(df["home_point"])

        missing_open_str = df["open_line"].isna() | (df["open_line"].astype(str).isin(["", "nan", "None"]))
        if missing_open_str.any():
            df.loc[missing_open_str, "open_line"] = df.loc[missing_open_str].apply(
                lambda r: _format_home_point_str(
                    str(r.get("home_name", "")), str(r.get("away_name", "")), r.get("open_home_point")
                ),
                axis=1,
            )

        missing_close_str = df["close_line"].isna() | (df["close_line"].astype(str).isin(["", "nan", "None"]))
        if missing_close_str.any():
            df.loc[missing_close_str, "close_line"] = df.loc[missing_close_str].apply(
                lambda r: _format_home_point_str(
                    str(r.get("home_name", "")), str(r.get("away_name", "")), r.get("close_home_point")
                ),
                axis=1,
            )

        missing_role = df["pick_role"].isna() | (df["pick_role"].astype(str).isin(["", "nan", "None"]))
        if missing_role.any():
            df.loc[missing_role, "pick_role"] = df.loc[missing_role].apply(
                lambda r: classify_ats_side(r["pred_spread"], r["home_point"]),
                axis=1,
            )

        missing_clv = df["clv_pts"].isna() & df["home_point"].notna() & df["close_home_point"].notna()
        if missing_clv.any():
            df.loc[missing_clv, "clv_pts"] = df.loc[missing_clv].apply(
                lambda r: _compute_clv_pts(r["pred_spread"], r["home_point"], r["close_home_point"]),
                axis=1,
            )

        df["locked_pregame"] = df["locked_pregame"].fillna(False).astype(bool)
        return df[TRACKER_COLS].drop_duplicates(subset=["date", "game_id"], keep="last").reset_index(drop=True)
    except Exception:
        return pd.DataFrame(columns=TRACKER_COLS)


def _save_tracker_log(df: pd.DataFrame) -> None:
    """Save the deduplicated daily tracker ledger to disk."""
    try:
        out = df[TRACKER_COLS].drop_duplicates(subset=["date", "game_id"], keep="last").copy()
        out = out.sort_values(["date", "abs_edge"], ascending=[False, False]).reset_index(drop=True)
        out.to_csv(TRACKER_LOG_PATH, index=False)
    except Exception:
        pass


def _build_tracker_row(
    slate_date_str: str,
    game_dict: dict,
    home_name: str,
    away_name: str,
    pred_spread: float,
    home_point: float | None,
    home_prob: float,
    mode_label: str,
    existing_row: dict | None = None,
) -> dict:
    """Construct or settle a daily tracker row with open, bet, and closing lines."""
    state = game_dict.get("state", "pre")
    use_locked = (
        existing_row is not None
        and bool(existing_row.get("locked_pregame", False))
        and pd.notna(existing_row.get("pred_spread"))
    )

    if use_locked:
        eff_pred_spread = float(existing_row["pred_spread"])
        eff_home_point = (
            float(existing_row["home_point"])
            if pd.notna(existing_row.get("home_point"))
            else home_point
        )
        eff_home_prob = (
            float(existing_row["home_win_prob"])
            if pd.notna(existing_row.get("home_win_prob"))
            else home_prob
        )
        eff_mode = str(existing_row.get("mode") or mode_label)
    else:
        eff_pred_spread = float(pred_spread)
        eff_home_point = float(home_point) if home_point is not None and pd.notna(home_point) else None
        eff_home_prob = float(home_prob)
        eff_mode = mode_label

    eff_open_point = None
    if existing_row is not None and pd.notna(existing_row.get("open_home_point")):
        eff_open_point = float(existing_row["open_home_point"])
    elif existing_row is not None and pd.notna(existing_row.get("home_point")):
        eff_open_point = float(existing_row["home_point"])
    elif game_dict.get("open_home_point") is not None and pd.notna(game_dict.get("open_home_point")):
        eff_open_point = float(game_dict["open_home_point"])
    else:
        eff_open_point = eff_home_point

    incoming_close = game_dict.get("close_home_point")
    if incoming_close is None or pd.isna(incoming_close):
        incoming_close = home_point

    existing_close = (
        float(existing_row["close_home_point"])
        if existing_row is not None and pd.notna(existing_row.get("close_home_point"))
        else None
    )

    if state in ("pre", "post") and incoming_close is not None and pd.notna(incoming_close):
        eff_close_point = float(incoming_close)
    elif existing_close is not None:
        eff_close_point = existing_close
    elif incoming_close is not None and pd.notna(incoming_close):
        eff_close_point = float(incoming_close)
    else:
        eff_close_point = eff_home_point

    has_line = eff_home_point is not None and pd.notna(eff_home_point)
    open_str = _format_home_point_str(home_name, away_name, eff_open_point)
    close_str = _format_home_point_str(home_name, away_name, eff_close_point)
    mkt_str, edge_str, abs_edge = format_market_and_edge(
        home_name, away_name, eff_pred_spread, eff_home_point
    )
    grade_label, _, num_units = evaluate_bet_signal(
        abs_edge=abs_edge,
        has_line=has_line,
        mode_label=eff_mode,
        home_point=eff_home_point,
        pred_spread=eff_pred_spread,
    )
    pick_role = classify_ats_side(eff_pred_spread, eff_home_point)
    su_pick = home_name if eff_pred_spread >= 0 else away_name

    ats_pick = "—"
    model_cover_edge = 0.0
    if has_line:
        model_cover_edge = eff_pred_spread + float(eff_home_point)
        if abs(model_cover_edge) < 0.05:
            ats_pick = "No Edge"
        elif model_cover_edge > 0:
            sign = "+" if eff_home_point > 0 else ""
            ats_pick = f"{home_name} {sign}{eff_home_point:.1f}"
        else:
            away_pt = -float(eff_home_point)
            sign = "+" if away_pt > 0 else ""
            ats_pick = f"{away_name} {sign}{away_pt:.1f}"

    clv_pts = _compute_clv_pts(eff_pred_spread, eff_home_point, eff_close_point) if has_line else np.nan

    h_score = game_dict.get("home_score")
    a_score = game_dict.get("away_score")

    final_score = "—"
    su_result = "Pending"
    ats_result = "Pending" if has_line else "No Line"
    cover_margin = np.nan
    net_units = 0.0

    if state == "post" and h_score is not None and a_score is not None:
        h_sc = int(h_score)
        a_sc = int(a_score)
        final_score = f"{away_name} {a_sc} - {home_name} {h_sc}"
        actual_margin = float(h_sc - a_sc)

        if actual_margin == 0:
            su_result = "Tie"
        elif (eff_pred_spread >= 0 and actual_margin > 0) or (eff_pred_spread < 0 and actual_margin < 0):
            su_result = "Win"
        else:
            su_result = "Loss"

        if has_line:
            cover_margin = actual_margin + float(eff_home_point)
            if abs(model_cover_edge) < 0.05:
                ats_result = "No Edge"
            elif abs(cover_margin) < 1e-6:
                ats_result = "Push"
                net_units = 0.0
            elif (model_cover_edge > 0 and cover_margin > 0) or (
                model_cover_edge < 0 and cover_margin < 0
            ):
                ats_result = "Win"
                net_units = float(num_units * (100.0 / 110.0))
            else:
                ats_result = "Loss"
                net_units = float(-num_units)

    locked_flag = bool(use_locked or (state == "pre" and has_line))

    return {
        "date": slate_date_str,
        "game_id": str(game_dict["game_id"]),
        "matchup": f"{away_name} @ {home_name}" + (" (N)" if game_dict.get("neutral_site") else ""),
        "home_name": home_name,
        "away_name": away_name,
        "neutral_site": bool(game_dict.get("neutral_site", False)),
        "state": state,
        "status_display": game_dict.get("status_display", ""),
        "pred_spread": eff_pred_spread,
        "open_home_point": eff_open_point if eff_open_point is not None else np.nan,
        "home_point": eff_home_point if has_line else np.nan,
        "close_home_point": eff_close_point if eff_close_point is not None else np.nan,
        "model_line": format_spread_text(home_name, away_name, eff_pred_spread),
        "open_line": open_str,
        "espn_line": mkt_str,
        "close_line": close_str,
        "value_edge": edge_str,
        "abs_edge": abs_edge,
        "bet_grade": grade_label,
        "pick_role": pick_role,
        "units_risked": float(num_units),
        "home_win_prob": eff_home_prob,
        "mode": eff_mode,
        "su_pick": su_pick,
        "ats_pick": ats_pick,
        "clv_pts": clv_pts,
        "home_score": h_sc if (state == "post" and h_score is not None) else np.nan,
        "away_score": a_sc if (state == "post" and a_score is not None) else np.nan,
        "final_score": final_score,
        "su_result": su_result,
        "ats_result": ats_result,
        "cover_margin": cover_margin,
        "net_units": net_units,
        "locked_pregame": locked_flag,
        "updated_at": datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M ET"),
    }


def _sync_games_to_tracker(
    target_date: date,
    slate_games: list[dict],
    team_by_id: dict[int, pd.Series],
    oos_lookup: dict[str, dict],
    margin_model: CalibratedMarginModel | Pipeline,
    win_model: Pipeline,
    residual_bundle: dict | None,
    use_market_prior: bool,
) -> pd.DataFrame:
    """Upsert all matched games for `target_date` into `daily_tracker_log.csv`."""
    log_df = _load_tracker_log()
    date_str = target_date.isoformat()

    existing_map: dict[str, dict] = {}
    if not log_df.empty:
        sub = log_df[log_df["date"] == date_str]
        for _, r in sub.iterrows():
            existing_map[str(r["game_id"])] = r.to_dict()

    new_rows: list[dict] = []
    for g in slate_games:
        h_row = team_by_id.get(g["home_id"])
        a_row = team_by_id.get(g["away_id"])
        if h_row is None or a_row is None:
            continue

        home_name = h_row["team_name"]
        away_name = a_row["team_name"]
        gid = str(g["game_id"])

        if g["state"] == "post" and gid in oos_lookup:
            oos = oos_lookup[gid]
            pred_spread = oos["pred_margin"]
            home_prob = oos["pred_home_prob"]
            mode_label = f"OOS ({oos['pred_mode']})"
        else:
            pred_spread, _, home_prob, mode_label = predict_matchup_rows(
                h_row=h_row,
                a_row=a_row,
                margin_model=margin_model,
                win_model=win_model,
                neutral_site=g["neutral_site"],
                game_date=target_date,
                home_point=g["home_point"],
                residual_bundle=residual_bundle,
                use_market_prior=use_market_prior,
            )

        row_dict = _build_tracker_row(
            slate_date_str=date_str,
            game_dict=g,
            home_name=home_name,
            away_name=away_name,
            pred_spread=pred_spread,
            home_point=g["home_point"],
            home_prob=home_prob,
            mode_label=mode_label,
            existing_row=existing_map.get(gid),
        )
        new_rows.append(row_dict)

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        if log_df.empty:
            combined = new_df[TRACKER_COLS]
        else:
            combined = pd.concat([log_df, new_df[TRACKER_COLS]], ignore_index=True)
        _save_tracker_log(combined)
        return _load_tracker_log()

    return log_df


def predict_matchup_rows(
    h_row: pd.Series,
    a_row: pd.Series,
    margin_model: CalibratedMarginModel | Pipeline,
    win_model: Pipeline,
    neutral_site: bool,
    game_date=None,
    home_point: float | None = None,
    residual_bundle: dict | None = None,
    use_market_prior: bool = True,
) -> tuple[float, float, float, str]:
    """Returns (final_pred_spread, raw_box_spread, home_win_prob, prediction_mode)."""
    feat_dict = build_feature_row(
        h_row, a_row, neutral_site=neutral_site, game_date=game_date
    )
    margin_cols = list(getattr(margin_model, "feature_names_in_", FEATURES))
    X_margin = pd.DataFrame([{c: feat_dict.get(c, 0.0) for c in margin_cols}])[margin_cols]
    raw_spread = float(margin_model.predict(X_margin)[0])

    win_cols = list(getattr(win_model, "feature_names_in_", margin_cols))
    X_win = pd.DataFrame([{c: feat_dict.get(c, 0.0) for c in win_cols}])[win_cols]
    box_win_prob = float(win_model.predict_proba(X_win)[0, 1])

    if use_market_prior and home_point is not None and pd.notna(home_point):
        final_spread, mode_label = predict_with_market_prior(
            feat_dict=feat_dict,
            raw_margin_pred=raw_spread,
            home_point=float(home_point),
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
                round(float(h_row.get("elo", 1500.0)), 1),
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
                round(float(a_row.get("elo", 1500.0)), 1),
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
    card_html = (
        '<div style="border:1px solid rgba(128,128,128,0.25);border-radius:10px;padding:12px 14px;min-height:112px;">'
        f'<div style="font-size:0.8rem;opacity:0.75;margin-bottom:6px;line-height:1.2;">{html.escape(title)}</div>'
        f'<div style="font-size:1.35rem;font-weight:700;line-height:1.25;white-space:normal;word-break:break-word;">{value_html}</div>'
        f'<div style="font-size:0.8rem;opacity:0.8;margin-top:6px;line-height:1.25;white-space:normal;">{html.escape(subtext)}</div>'
        "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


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
        help="Uses zero-centered Residual RidgeCV (once 150+ closing lines are archived) or a de-biased market blend so big favorites are not compressed toward zero.",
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
        st.session_state.pop("espn_odds_snapshot", None)
        st.rerun()


# ---------------------------------------------------------------------------
# Load Trained Pipeline & Active Season Ratings
# ---------------------------------------------------------------------------
train_seasons = tuple(range(2019, current_season + 1))
test_season = current_season - 1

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
    seasons=train_seasons,
    test_season=test_season,
    ewm_span=ewm_span,
    prior_weight=prior_weight,
    min_games=min_games,
    include_live_season_in_fit=include_live_season,
    archive_count=archived_spread_count,
    feature_schema=tuple(FEATURES),
)

active_stats_season = (
    current_season
    if (latest_stats["season"] == current_season).any()
    else int(latest_stats["season"].max())
)
stats_df = _ensure_writable_df(
    latest_stats[latest_stats["season"] == active_stats_season].copy()
)
stats_df["team_id"] = pd.to_numeric(stats_df["team_id"], errors="coerce").astype("Int64")
stats_df["elo"] = stats_df["team_id"].map(current_elos).fillna(1500.0)

team_by_id = {
    int(row["team_id"]): row
    for _, row in stats_df.dropna(subset=["team_id"]).iterrows()
}
team_names = sorted(stats_df["team_name"].dropna().unique().tolist())
team_by_name = {
    row["team_name"]: row
    for _, row in stats_df.dropna(subset=["team_name"]).iterrows()
}

st.caption(
    f"Box-score data through **{latest_date.strftime('%Y-%m-%d') if pd.notna(latest_date) else 'N/A'}** "
    f"• Holdout ({metrics['eval_season']}) MAE: **{metrics['mae']:.2f} pts** "
    f"• Win Acc: **{metrics['accuracy']:.1%}** "
    f"• Slope/Tail: **{metrics['live_scale_factor']:.2f}x / +{metrics['live_tail_gamma']:.4f}**"
)

tab_slate, tab_tracker, tab_matchup, tab_perf = st.tabs(
    [
        "Today's Slate & Live Lines",
        "Daily Tracker & Results",
        "Custom Matchup Simulator",
        "Model Performance",
    ]
)

today_et = datetime.now(ZoneInfo("America/New_York")).date()

# ---------------------------------------------------------------------------
# Tab 1: Daily ESPN Slate & Projections
# ---------------------------------------------------------------------------
with tab_slate:
    col_date, col_bf, col_filt = st.columns([2, 1.5, 1.5])
    with col_date:
        slate_date = st.date_input("Slate Date (ET)", value=today_et)
    with col_bf:
        st.write("")
        backfill_odds = st.checkbox("Backfill final game closing lines", value=False)
    with col_filt:
        st.write("")
        only_actionable = st.checkbox("Actionable edges only (hide Pass)", value=False)

    slate_games, espn_err = fetch_espn_scoreboard(
        slate_date, backfill_completed_odds=backfill_odds
    )
    if espn_err:
        st.warning(espn_err)

    if not slate_games:
        st.info("No D1 games found on ESPN for the selected date.")
    else:
        oos_lookup = (
            build_out_of_sample_lookup(
                games_df,
                track_season=current_season,
                ewm_span=ewm_span,
                prior_weight=prior_weight,
                min_games=min_games,
                use_market_prior=use_market_prior,
                archive_count=archived_spread_count,
                feature_schema=tuple(FEATURES),
            )
            if slate_date < today_et
            else {}
        )

        _sync_games_to_tracker(
            target_date=slate_date,
            slate_games=slate_games,
            team_by_id=team_by_id,
            oos_lookup=oos_lookup,
            margin_model=margin_model,
            win_model=win_model,
            residual_bundle=residual_bundle,
            use_market_prior=use_market_prior,
        )

        rows = []
        for g in slate_games:
            h_row = team_by_id.get(g["home_id"])
            a_row = team_by_id.get(g["away_id"])
            if h_row is None or a_row is None:
                continue

            home_name = h_row["team_name"]
            away_name = a_row["team_name"]

            if g["state"] == "post" and g["game_id"] in oos_lookup:
                oos = oos_lookup[g["game_id"]]
                pred_spread = oos["pred_margin"]
                home_prob = oos["pred_home_prob"]
                mode_label = f"OOS ({oos['pred_mode']})"
            else:
                pred_spread, _, home_prob, mode_label = predict_matchup_rows(
                    h_row=h_row,
                    a_row=a_row,
                    margin_model=margin_model,
                    win_model=win_model,
                    neutral_site=g["neutral_site"],
                    game_date=slate_date,
                    home_point=g["home_point"],
                    residual_bundle=residual_bundle,
                    use_market_prior=use_market_prior,
                )

            has_line = g["home_point"] is not None
            mkt_str, edge_str, abs_edge = format_market_and_edge(
                home_name, away_name, pred_spread, g["home_point"]
            )
            grade_label, unit_str, num_units = evaluate_bet_signal(
                abs_edge=abs_edge,
                has_line=has_line,
                mode_label=mode_label,
                home_point=g["home_point"],
                pred_spread=pred_spread,
            )
            pick_role = classify_ats_side(pred_spread, g["home_point"])

            fav_prob = home_prob if pred_spread >= 0 else (1.0 - home_prob)
            fav_name = home_name if pred_spread >= 0 else away_name

            rows.append(
                {
                    "Status / Tip": g["status_display"],
                    "Matchup": f"{away_name} @ {home_name}" + (" (N)" if g["neutral_site"] else ""),
                    "Model Line": format_spread_text(home_name, away_name, pred_spread),
                    "ESPN Line": mkt_str,
                    "Value / Edge": edge_str,
                    "Side": pick_role,
                    "Bet Grade": grade_label,
                    "1/4 Kelly": unit_str,
                    "Win Prob": f"{fav_name} {fav_prob:.1%} ({prob_to_american_odds(fav_prob)})",
                    "Mode": mode_label,
                    "_abs_edge": abs_edge,
                    "_units": num_units,
                }
            )

        if rows:
            slate_df = pd.DataFrame(rows).sort_values("_abs_edge", ascending=False)

            actionable_df = slate_df[slate_df["Bet Grade"].isin(["Play", "Lean"])]
            play_cnt = int((slate_df["Bet Grade"] == "Play").sum())
            lean_cnt = int((slate_df["Bet Grade"] == "Lean").sum())
            fav_picks = int((actionable_df["Side"] == "Favorite").sum())
            dog_picks = int((actionable_df["Side"] == "Underdog").sum())
            total_units = float(slate_df["_units"].sum())

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Play / Lean Picks", f"{play_cnt} Play • {lean_cnt} Lean")
            s2.metric("Actionable Side Split", f"{fav_picks} Fav / {dog_picks} Dog")
            s3.metric("Verify Injury Flags", int((slate_df["Bet Grade"] == "Verify Injury").sum()))
            s4.metric("Total 1/4 Kelly Exposure", f"{total_units:.2f}u")

            display_df = (
                slate_df[slate_df["Bet Grade"].isin(["Play", "Lean", "Verify Injury"])]
                if only_actionable
                else slate_df
            )

            st.dataframe(
                display_df.drop(columns=["_abs_edge", "_units"]),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Teams on today's ESPN slate have not yet met the minimum games filter.")

# ---------------------------------------------------------------------------
# Tab 2: Daily Tracker & Results (with Opening/Closing Spreads & CLV)
# ---------------------------------------------------------------------------
with tab_tracker:
    default_track_date = today_et - timedelta(days=1)
    tc1, tc2, tc3, tc4 = st.columns([1.6, 1.5, 1.5, 1.4])
    with tc1:
        track_date = st.date_input(
            "Tracker Date (ET)", value=default_track_date, key="tracker_date_input"
        )
    with tc2:
        grade_scope = st.selectbox(
            "Grade Filter",
            options=["Actionable (Play + Lean)", "Play Only", "All Games w/ Lines", "Verify Injury"],
            index=0,
        )
    with tc3:
        staking_mode = st.selectbox(
            "Unit Sizing Mode",
            options=["1/4 Kelly Units", "Flat 1.00u per Bet"],
            index=0,
        )
    with tc4:
        st.write("")
        sync_clicked = st.button("Sync & Settle Date", use_container_width=True)

    tracker_df = _load_tracker_log()
    track_date_str = track_date.isoformat()

    needs_sync = sync_clicked or tracker_df.empty or not (tracker_df["date"] == track_date_str).any()
    if not needs_sync:
        date_slice = tracker_df[tracker_df["date"] == track_date_str]
        if (date_slice["state"] != "post").any():
            needs_sync = True

    if needs_sync:
        t_games, t_err = fetch_espn_scoreboard(track_date, backfill_completed_odds=True)
        if t_err:
            st.warning(t_err)
        if t_games:
            t_oos = (
                build_out_of_sample_lookup(
                    games_df,
                    track_season=current_season,
                    ewm_span=ewm_span,
                    prior_weight=prior_weight,
                    min_games=min_games,
                    use_market_prior=use_market_prior,
                    archive_count=archived_spread_count,
                    feature_schema=tuple(FEATURES),
                )
                if track_date < today_et
                else {}
            )
            tracker_df = _sync_games_to_tracker(
                target_date=track_date,
                slate_games=t_games,
                team_by_id=team_by_id,
                oos_lookup=t_oos,
                margin_model=margin_model,
                win_model=win_model,
                residual_bundle=residual_bundle,
                use_market_prior=use_market_prior,
            )

    def _apply_grade_and_staking(df_in: pd.DataFrame) -> pd.DataFrame:
        if df_in.empty:
            return df_in.copy()
        df_out = df_in.copy()
        if grade_scope == "Actionable (Play + Lean)":
            df_out = df_out[df_out["bet_grade"].isin(["Play", "Lean"])]
        elif grade_scope == "Play Only":
            df_out = df_out[df_out["bet_grade"] == "Play"]
        elif grade_scope == "Verify Injury":
            df_out = df_out[df_out["bet_grade"] == "Verify Injury"]
        else:
            df_out = df_out[df_out["home_point"].notna()]

        if staking_mode == "Flat 1.00u per Bet":
            df_out["calc_risk"] = np.where(df_out["ats_pick"].isin(["—", "No Edge"]), 0.0, 1.0)
            df_out["calc_net"] = np.select(
                [df_out["ats_result"] == "Win", df_out["ats_result"] == "Loss"],
                [df_out["calc_risk"] * (100.0 / 110.0), -df_out["calc_risk"]],
                default=0.0,
            )
        else:
            df_out["calc_risk"] = df_out["units_risked"].fillna(0.0)
            df_out["calc_net"] = df_out["net_units"].fillna(0.0)
        return df_out

    def _summarize_ats(df_sub: pd.DataFrame) -> dict:
        settled = df_sub[df_sub["ats_result"].isin(["Win", "Loss", "Push"])]
        wins = int((settled["ats_result"] == "Win").sum())
        losses = int((settled["ats_result"] == "Loss").sum())
        pushes = int((settled["ats_result"] == "Push").sum())
        decided = wins + losses
        win_pct = (wins / decided) if decided > 0 else 0.0
        risked = float(settled["calc_risk"].sum())
        net = float(settled["calc_net"].sum())
        roi = (net / risked) if risked > 0 else 0.0

        su_settled = df_sub[df_sub["su_result"].isin(["Win", "Loss"])]
        su_w = int((su_settled["su_result"] == "Win").sum())
        su_l = int((su_settled["su_result"] == "Loss").sum())
        su_pct = (su_w / (su_w + su_l)) if (su_w + su_l) > 0 else 0.0

        clv_valid = df_sub[
            df_sub["clv_pts"].notna() & (~df_sub["ats_pick"].isin(["—", "No Edge"]))
        ]["clv_pts"]
        avg_clv = float(clv_valid.mean()) if not clv_valid.empty else np.nan
        beat_close_pct = float((clv_valid > 0.05).mean()) if not clv_valid.empty else np.nan

        return {
            "record": f"{wins}-{losses}" + (f"-{pushes}" if pushes > 0 else ""),
            "win_pct": win_pct,
            "net": net,
            "risked": risked,
            "roi": roi,
            "su_record": f"{su_w}-{su_l}",
            "su_pct": su_pct,
            "pending": int((df_sub["ats_result"] == "Pending").sum()),
            "avg_clv": avg_clv,
            "beat_close_pct": beat_close_pct,
            "clv_n": int(len(clv_valid)),
        }

    filtered_all = _apply_grade_and_staking(tracker_df)
    filtered_day = (
        filtered_all[filtered_all["date"] == track_date_str]
        if not filtered_all.empty
        else filtered_all
    )

    day_stats = _summarize_ats(filtered_day)
    cum_stats = _summarize_ats(filtered_all)

    st.subheader(f"Selected Date Summary ({track_date_str})")
    d1, d2, d3, d4, d5 = st.columns(5)
    d1.metric(
        "Day ATS Record",
        day_stats["record"],
        f"{day_stats['win_pct']:.1%} ATS ({day_stats['pending']} pending)",
    )
    d2.metric(
        "Day Net Units (-110)",
        f"{day_stats['net']:+.2f}u",
        f"Risked: {day_stats['risked']:.2f}u",
    )
    d3.metric(
        "Day Avg CLV",
        f"{day_stats['avg_clv']:+.2f} pts" if pd.notna(day_stats["avg_clv"]) else "—",
        f"{day_stats['beat_close_pct']:.0%} beat close ({day_stats['clv_n']} picks)"
        if pd.notna(day_stats["beat_close_pct"])
        else "No tracked lines",
    )
    d4.metric(
        "Cumulative Tracked ATS",
        cum_stats["record"],
        f"{cum_stats['win_pct']:.1%} across {tracker_df['date'].nunique() if not tracker_df.empty else 0} day(s)",
    )
    d5.metric(
        "Cumulative Net & CLV",
        f"{cum_stats['net']:+.2f}u",
        f"ROI: {cum_stats['roi']:+.1%} • CLV: {cum_stats['avg_clv']:+.2f} pts"
        if pd.notna(cum_stats["avg_clv"])
        else f"ROI: {cum_stats['roi']:+.1%} • SU: {cum_stats['su_record']}",
    )

    if not filtered_day.empty:
        day_table = filtered_day.sort_values("abs_edge", ascending=False).copy()
        day_table["Stake"] = day_table["calc_risk"].map(lambda u: f"{u:.2f}u")
        day_table["CLV"] = day_table.apply(
            lambda r: f"{r['clv_pts']:+.1f} pts"
            if pd.notna(r["clv_pts"]) and r["ats_pick"] not in ("—", "No Edge")
            else "—",
            axis=1,
        )
        day_table["Net P&L"] = day_table.apply(
            lambda r: f"{r['calc_net']:+.2f}u"
            if r["ats_result"] in ("Win", "Loss", "Push")
            else "—",
            axis=1,
        )
        day_table["ATS Pick"] = day_table["ats_pick"] + day_table["abs_edge"].map(
            lambda e: f" (+{e:.1f})" if pd.notna(e) and e >= 0.1 else ""
        )

        show_cols = [
            "status_display",
            "matchup",
            "model_line",
            "open_line",
            "espn_line",
            "close_line",
            "CLV",
            "ATS Pick",
            "pick_role",
            "bet_grade",
            "Stake",
            "final_score",
            "ats_result",
            "Net P&L",
        ]
        rename_map = {
            "status_display": "Status",
            "matchup": "Matchup",
            "model_line": "Model Line",
            "open_line": "Open Line",
            "espn_line": "Bet Line",
            "close_line": "Close Line",
            "pick_role": "Side",
            "bet_grade": "Grade",
            "final_score": "Final Score",
            "ats_result": "ATS Result",
        }
        st.dataframe(
            day_table[show_cols].rename(columns=rename_map),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(f"No games matching '{grade_scope}' found on {track_date_str}.")

    if not filtered_all.empty:
        settled_all = filtered_all[filtered_all["ats_result"].isin(["Win", "Loss", "Push"])]
        clv_all = filtered_all[
            filtered_all["clv_pts"].notna() & (~filtered_all["ats_pick"].isin(["—", "No Edge"]))
        ]

        if not settled_all.empty or not clv_all.empty:
            ch1, ch2 = st.columns(2)
            with ch1:
                if not settled_all.empty:
                    daily_curve = (
                        settled_all.groupby("date", as_index=True)["calc_net"]
                        .sum()
                        .sort_index()
                        .to_frame(name="Daily Net Units")
                    )
                    daily_curve["Cumulative Units"] = daily_curve["Daily Net Units"].cumsum()
                    st.subheader("Cumulative Tracked P&L (Units)")
                    st.line_chart(daily_curve)
            with ch2:
                if not clv_all.empty:
                    clv_curve = (
                        clv_all.groupby("date", as_index=True)["clv_pts"]
                        .mean()
                        .sort_index()
                        .to_frame(name="Daily Avg CLV (pts)")
                    )
                    clv_curve["Cumulative Avg CLV (pts)"] = (
                        clv_all.sort_values("date")
                        .groupby("date")["clv_pts"]
                        .agg(["sum", "count"])
                        .sort_index()
                        .cumsum()
                        .eval("sum / count")
                    )
                    st.subheader("Closing Line Value Trend (pts)")
                    st.line_chart(clv_curve)

        dl_col, clr_col = st.columns([2, 1])
        with dl_col:
            st.download_button(
                "Download Full Tracker CSV (with Open/Close & CLV)",
                data=tracker_df.to_csv(index=False).encode("utf-8"),
                file_name="cbb_daily_tracker.csv",
                mime="text/csv",
            )
        with clr_col:
            if st.button(f"Clear {track_date_str} from Log", use_container_width=True):
                remaining = tracker_df[tracker_df["date"] != track_date_str]
                _save_tracker_log(remaining)
                st.rerun()

# ---------------------------------------------------------------------------
# Tab 3: Custom Matchup Simulator
# ---------------------------------------------------------------------------
with tab_matchup:
    if len(team_names) >= 2:
        c1, c2, c3, c4 = st.columns([3, 3, 2, 2])
        with c1:
            away_sel = st.selectbox("Away Team", team_names, index=0)
        with c2:
            home_sel = st.selectbox("Home Team", team_names, index=1)
        with c3:
            neutral_sel = st.checkbox("Neutral Court", value=False)
        with c4:
            manual_spread_str = st.text_input(
                "Market Home Spread (optional)", placeholder="e.g. -4.5"
            )

        manual_hp = None
        if manual_spread_str.strip():
            try:
                manual_hp = float(manual_spread_str.strip())
            except ValueError:
                st.warning("Enter a numeric spread from the home team's perspective (e.g., -4.5).")

        h_row = team_by_name[home_sel]
        a_row = team_by_name[away_sel]
        sim_date = today_et

        final_sp, raw_sp, h_prob, mode_lbl = predict_matchup_rows(
            h_row=h_row,
            a_row=a_row,
            margin_model=margin_model,
            win_model=win_model,
            neutral_site=neutral_sel,
            game_date=sim_date,
            home_point=manual_hp,
            residual_bundle=residual_bundle,
            use_market_prior=use_market_prior,
        )
        mkt_str, edge_str, sim_abs_edge = format_market_and_edge(
            home_sel, away_sel, final_sp, manual_hp
        )
        sim_grade, sim_units, _ = evaluate_bet_signal(
            abs_edge=sim_abs_edge,
            has_line=(manual_hp is not None),
            mode_label=mode_lbl,
            home_point=manual_hp,
            pred_spread=final_sp,
        )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_card(
                "Projected Spread",
                html.escape(format_spread_text(home_sel, away_sel, final_sp)),
                f"Pure box-score: {format_spread_text(home_sel, away_sel, raw_sp)}",
            )
        with k2:
            render_card(
                f"{home_sel} Win Prob",
                f"{h_prob:.1%}",
                f"Fair ML: {prob_to_american_odds(h_prob)}",
            )
        with k3:
            render_card(
                f"{away_sel} Win Prob",
                f"{1.0 - h_prob:.1%}",
                f"Fair ML: {prob_to_american_odds(1.0 - h_prob)}",
            )
        with k4:
            render_card(
                "Market Edge & Signal",
                html.escape(f"{edge_str} • {sim_grade}"),
                f"Market: {mkt_str} • 1/4 Kelly: {sim_units} ({mode_lbl})",
            )

        st.subheader("Opponent-Adjusted Four Factors & Efficiency")
        comp_df = build_comparison_table(h_row, a_row, game_date=sim_date)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Tab 4: Holdout Validation Metrics
# ---------------------------------------------------------------------------
with tab_perf:
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_card(
            f"{metrics['eval_season']} Holdout MAE",
            f"{metrics['mae']:.2f} pts",
            f"RMSE: {metrics['rmse']:.2f} pts ({metrics['test_games']:,} games)",
        )
    with m2:
        render_card(
            "Straight-Up Accuracy",
            f"{metrics['accuracy']:.1%}",
            f"Brier Score: {metrics['brier']:.4f}",
        )
    with m3:
        render_card(
            "Log Loss & Tail Calibration",
            f"{metrics['log_loss']:.4f}",
            f"Slope: {metrics['scale_factor']:.2f}x • Tail γ: +{metrics['tail_gamma']:.4f}",
        )
    with m4:
        render_card(
            "Live Training Pool",
            f"{metrics['live_train_games']:,} games",
            f"Live Slope: {metrics['live_scale_factor']:.2f}x • Tail γ: +{metrics['live_tail_gamma']:.4f}",
        )

# END OF app.py
