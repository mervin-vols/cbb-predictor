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


@st.cache_resource(
    ttl=CACHE_TTL,
    show_spinner="Engineering opponent-adjusted features & calibrating RidgeCV...",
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
    calibration_version: str = "v2_rescaled",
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
    calibration_version: str = "v2_rescaled",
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
# Prediction, Market Edge, Bet Grading & UI Helpers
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
    stricter thresholds and unit caps when backing double-digit underdogs.
    Returns (grade_label, unit_display_str, numeric_units).
    """
    if not has_line:
        return "No Line", "—", 0.0

    is_box_only = "Box-Score" in mode_label
    is_residual = "Residual" in mode_label

    if is_box_only:
        pass_cut, lean_cut, play_max = 2.25, 3.25, 7.00
        eff_edge = 0.55 * abs_edge
    elif is_residual:
        pass_cut, lean_cut, play_max = 1.00, 1.50, 3.75
        eff_edge = abs_edge
    else:
        # Market Blend (75/25 Warmup) is scaled by 0.25x
        pass_cut, lean_cut, play_max = 0.90, 1.30, 2.50
        eff_edge = abs_edge

    # Big-spread underdog guard: require extra edge and cap stake when fading 10+ pt favorites
    is_big_underdog_play = False
    abs_mkt = abs(float(home_point)) if home_point is not None else 0.0
    if home_point is not None and pred_spread is not None and abs_mkt >= 10.0:
        vegas_home_margin = -float(home_point)
        # Backing away underdog when home is favored, or home underdog when away is favored
        if (home_point < 0 and pred_spread < vegas_home_margin) or (
            home_point > 0 and pred_spread > vegas_home_margin
        ):
            is_big_underdog_play = True
            excess_spread = abs_mkt - 10.0
            surcharge_rate = 0.12 if is_box_only else 0.045
            surcharge = surcharge_rate * excess_spread
            pass_cut += surcharge
            lean_cut += surcharge

    if abs_edge < pass_cut:
        return "Pass", "0.00u", 0.0

    if abs_edge > play_max:
        return "Verify Injury", "0.00u (Verify)", 0.0

    grade = "Lean" if abs_edge < lean_cut else "Play"

    # Logistic approximation to Normal CDF with CBB margin sigma = 11.0 pts
    z = eff_edge / 11.0
    p_cover = float(1.0 / (1.0 + np.exp(-1.702 * z)))
    payout_b = 100.0 / 110.0  # -110 odds
    full_kelly_pct = (p_cover - (1.0 - p_cover) / payout_b) * 100.0

    max_units = 3.00
    if is_big_underdog_play:
        max_units = 1.00 if abs_mkt >= 16.0 else 1.25

    quarter_kelly_units = float(np.clip(0.25 * full_kelly_pct, 0.0, max_units))

    return grade, f"{quarter_kelly_units:.2f}u", quarter_kelly_units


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
    f"• Dispersion Scale: **{metrics['live_scale_factor']:.2f}x**"
)

tab_slate, tab_matchup, tab_perf = st.tabs(
    ["Today's Slate & Live Lines", "Custom Matchup Simulator", "Model Performance"]
)

# ---------------------------------------------------------------------------
# Tab 1: Daily ESPN Slate & Projections
# ---------------------------------------------------------------------------
with tab_slate:
    today_et = datetime.now(ZoneInfo("America/New_York")).date()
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

            fav_prob = home_prob if pred_spread >= 0 else (1.0 - home_prob)
            fav_name = home_name if pred_spread >= 0 else away_name

            rows.append(
                {
                    "Status / Tip": g["status_display"],
                    "Matchup": f"{away_name} @ {home_name}" + (" (N)" if g["neutral_site"] else ""),
                    "Model Line": format_spread_text(home_name, away_name, pred_spread),
                    "ESPN Line": mkt_str,
                    "Value / Edge": edge_str,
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

            play_cnt = int((slate_df["Bet Grade"] == "Play").sum())
            lean_cnt = int((slate_df["Bet Grade"] == "Lean").sum())
            verify_cnt = int((slate_df["Bet Grade"] == "Verify Injury").sum())
            total_units = float(slate_df["_units"].sum())

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Play Grade Games", play_cnt)
            s2.metric("Lean Grade Games", lean_cnt)
            s3.metric("Verify Injury Flags", verify_cnt)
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
# Tab 2: Custom Matchup Simulator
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
        sim_date = datetime.now(ZoneInfo("America/New_York")).date()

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
# Tab 3: Holdout Validation Metrics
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
            "Log Loss & Dispersion",
            f"{metrics['log_loss']:.4f}",
            f"Alpha: {metrics['best_alpha']:.1f} • Scale: {metrics['scale_factor']:.2f}x",
        )
    with m4:
        render_card(
            "Live Training Pool",
            f"{metrics['live_train_games']:,} games",
            f"Live Alpha: {metrics['live_best_alpha']:.1f} • Scale: {metrics['live_scale_factor']:.2f}x",
        )
