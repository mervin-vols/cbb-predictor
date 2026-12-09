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
@st.cache_data(ttl=2
