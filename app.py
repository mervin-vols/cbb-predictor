import importlib.util
import io
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from urllib3.util.retry import Retry

FEATURES = [
    "elo_diff",
    "adj_off_diff",
    "adj_def_diff",
    "adj_net_diff",
    "expected_margin_raw",
    "two_pt_diff",
    "three_pt_diff",
    "three_pa_rate_diff",
    "ft_pct_diff",
    "tov_diff",
    "oreb_diff",
    "ftr_diff",
    "opp_two_pt_diff",
    "opp_three_pt_diff",
    "opp_tov_diff",
    "opp_oreb_diff",
    "opp_ftr_diff",
    "oreb_mismatch_diff",
    "tov_mismatch_diff",
    "pace_avg",
    "is_home_court",
    "rest_diff",
    "b2b_diff",
]

SDV_MBB_REPOS = [
    "sportsdataverse/sportsdataverse-data",
    "sportsdataverse/hoopR-mbb-data",
    "sportsdataverse/hoopR-data",
]
TEAM_BOX_TAG = "espn_mens_college_basketball_team_boxscores"

LEAGUE_AVG_EFF = 105.5
LEAGUE_AVG_3PT = 0.340
LEAGUE_AVG_FT = 0.715
LEAGUE_AVG_FF = np.array([0.500, 0.180, 0.285, 0.320], dtype=float)  # 2P%, TOV%, OREB%, FTR
HCA_EFF_HALF = 1.6  # ~3.2 pts/100 possessions total home-court advantage
BLOWOUT_CAP = 22.0
RESIDUAL_CAP = 18.0


def _ensure_writable_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a de-fragmented copy of `df` whose column buffers are guaranteed writeable.
    Prevents `ValueError: assignment destination is read-only` under pandas Copy-on-Write,
    PyArrow-backed dtypes, and `@st.cache_data` unpickled DataFrames.
    """
    idx = df.index.copy()
    cols_dict = {}
    for col in df.columns:
        s = df[col]
        if isinstance(s.dtype, pd.ArrowDtype) or str(s.dtype).endswith("[pyarrow]"):
            s = pd.Series(s.tolist(), index=idx, name=col)
        cols_dict[col] = np.array(s.to_numpy(), copy=True)
    return pd.DataFrame(cols_dict, index=idx)


def _has_parquet_engine() -> bool:
    return (
        importlib.util.find_spec("pyarrow") is not None
        or importlib.util.find_spec("fastparquet") is not None
    )


def _build_http_session() -> requests.Session:
    """Create a resilient HTTP session with retries and a standard User-Agent."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "*/*",
        }
    )
    retry = Retry(
        total=3,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _fetch_release_asset_map(session: requests.Session, repo: str, tag: str) -> dict[str, str]:
    """
    Discover exact release asset download URLs via GitHub's non-rate-limited
    expanded_assets endpoint first, falling back to the GitHub Releases API.
    """
    expanded_url = f"https://github.com/{repo}/releases/expanded_assets/{tag}"
    try:
        resp = session.get(expanded_url, timeout=10)
        if resp.status_code == 200:
            matches = re.findall(
                rf'href="(/{re.escape(repo)}/releases/download/[^"]+/([^"/]+))"',
                resp.text,
            )
            if matches:
                return {
                    fname: f"https://github.com{rel_path}"
                    for rel_path, fname in matches
                }
    except Exception:
        pass

    api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    try:
        resp = session.get(api_url, timeout=8)
        if resp.status_code == 200:
            assets = resp.json().get("assets", [])
            if assets:
                return {
                    str(a["name"]): str(a["browser_download_url"])
                    for a in assets
                    if a.get("name") and a.get("browser_download_url")
                }
    except Exception:
        pass

    return {}


def _to_bool_series(s: pd.Series) -> np.ndarray:
    """Safely convert boolean or string ('TRUE'/'FALSE'/'1'/'0') columns to a writeable bool array."""
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False).to_numpy(dtype=bool, copy=True)
    return (
        s.fillna(False)
        .astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "t", "yes"})
        .to_numpy(dtype=bool, copy=True)
    )


def _pick_col(df: pd.DataFrame, candidates: list[str], default: float = 0.0) -> pd.Series:
    """Return the first matching numeric column from `candidates`, or a default series."""
    for col in candidates:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(default).to_numpy(dtype=float, copy=True)
            return pd.Series(vals, index=df.index, dtype=float)
    return pd.Series(np.full(len(df), default, dtype=float), index=df.index, dtype=float)


def _resolve_team_names(df: pd.DataFrame) -> pd.Series:
    """Extract clean school short names (e.g. 'Tennessee', 'Kentucky') matching ESPN."""
    name_cols = [
        "team_short_display_name",
        "team_location",
        "team_display_name",
        "team_name",
    ]
    out = pd.Series("", index=df.index, dtype=str)
    for col in name_cols:
        if col in df.columns:
            vals = df[col].fillna("").astype(str).str.strip()
            out = out.where(out != "", vals)
    return out


def _cap_blowout_margin(margin, cap: float = BLOWOUT_CAP):
    """Apply smooth logarithmic diminishing returns beyond `cap` points."""
    abs_m = np.abs(margin)
    excess = np.maximum(0.0, abs_m - cap)
    capped_abs = np.where(abs_m <= cap, abs_m, cap + np.log1p(excess))
    return np.sign(margin) * capped_abs


def compute_days_rest(last_game_date, game_date=None) -> float:
    """Compute bounded days of rest [1.0, 7.0] between `last_game_date` and `game_date`."""
    if last_game_date is None or pd.isna(last_game_date) or game_date is None or pd.isna(game_date):
        return 4.0
    try:
        d_cur = pd.Timestamp(game_date).normalize()
        d_prev = pd.Timestamp(last_game_date).normalize()
        diff_days = (d_cur - d_prev).days
        if diff_days < 1:
            return 4.0
        return float(np.clip(diff_days, 1.0, 7.0))
    except Exception:
        return 4.0


def compute_sample_weights(df: pd.DataFrame, recency_decay: float = 0.85) -> np.ndarray:
    """
    Compute normalized training weights (mean = 1.0) favoring recent seasons
    and games where both teams have stabilized past early-season variance.
    """
    if df.empty:
        return np.array([], dtype=float)

    seasons = pd.to_numeric(df["season"], errors="coerce").fillna(2025.0).to_numpy(dtype=float, copy=True)
    max_season = float(np.max(seasons))
    recency_w = recency_decay ** np.maximum(0.0, max_season - seasons)

    if "games_played_home" in df.columns and "games_played_away" in df.columns:
        gp_h = pd.to_numeric(df["games_played_home"], errors="coerce").fillna(10.0).to_numpy(dtype=float, copy=True)
        gp_a = pd.to_numeric(df["games_played_away"], errors="coerce").fillna(10.0).to_numpy(dtype=float, copy=True)
        stability_w = np.clip(np.minimum(gp_h, gp_a) / 15.0, 0.25, 1.0)
    else:
        stability_w = np.ones(len(df), dtype=float)

    weights = recency_w * stability_w
    mean_w = float(np.mean(weights))
    return weights / mean_w if mean_w > 0 else np.ones(len(df), dtype=float)


def load_seasons(seasons: list[int]) -> pd.DataFrame:
    """
    Download SportsDataverse men's college basketball team box scores for `seasons`
    from `sportsdataverse/sportsdataverse-data` (`espn_mens_college_basketball_team_boxscores`).
    """
    if not _has_parquet_engine():
        raise ImportError(
            "No Parquet engine found. Install pyarrow (`pip install pyarrow`) "
            "and add `pyarrow` to requirements.txt."
        )

    session = _build_http_session()

    asset_maps: dict[str, dict[str, str]] = {}
    for repo in SDV_MBB_REPOS:
        amap = _fetch_release_asset_map(session, repo, TEAM_BOX_TAG)
        if amap:
            asset_maps[repo] = amap
            break

    frames: list[pd.DataFrame] = []
    errors: list[str] = []

    for season in sorted(set(seasons)):
        df = None
        parquet_err = ""
        extensions = [".parquet", ".csv.gz"]
        prefixes = ["team_box", "mbb_team_box"]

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
                    url = (
                        f"https://github.com/{repo}/releases/download/"
                        f"{TEAM_BOX_TAG}/{prefix}_{season}{ext}"
                    )
                    if not any(u == url for _, u in candidate_urls):
                        candidate_urls.append((ext, url))

        for ext, url in candidate_urls:
            try:
                resp = session.get(url, timeout=40)
                resp.raise_for_status()
                if ext == ".parquet":
                    df = pd.read_parquet(io.BytesIO(resp.content))
                else:
                    df = pd.read_csv(io.BytesIO(resp.content), compression="gzip", low_memory=False)
                if df is not None and not df.empty:
                    break
            except Exception as exc:
                if ext == ".parquet" and not parquet_err:
                    parquet_err = f"{url} -> {type(exc).__name__}: {exc}"
                df = None

        if df is not None and not df.empty:
            df = _ensure_writable_df(df)
            df["season"] = int(season)
            frames.append(df)
        else:
            errors.append(f"season {season} ({parquet_err or 'No matching asset found'})")

    if not frames:
        detail = " | ".join(errors) if errors else "Unknown network error"
        raise RuntimeError(f"No SportsDataverse season files could be downloaded: {detail}")

    return _ensure_writable_df(pd.concat(frames, ignore_index=True))


def _identify_d1_teams(df: pd.DataFrame) -> dict[int, set[int]]:
    """
    Identify Division I team IDs per season so non-D1 buy-game opponents
    do not distort possessions, efficiency, or Elo ratings.
    """
    counts = df.groupby(["season", "team_id"])["game_id"].nunique().reset_index(name="gp")
    established_d1 = set(counts[counts["gp"] >= 12]["team_id"].astype(int).unique())

    d1_by_season: dict[int, set[int]] = {}
    for season, grp in counts.groupby("season"):
        max_gp = int(grp["gp"].max())
        min_active_gp = max(3, int(round(0.35 * max_gp)))
        active_ids = set(grp[grp["gp"] >= min_active_gp]["team_id"].astype(int).unique())
        season_ids = set(grp["team_id"].astype(int).unique())
        d1_by_season[int(season)] = (season_ids & established_d1) | active_ids

    return d1_by_season


def _compute_season_opponent_adjusted_eff(
    season_df: pd.DataFrame,
    prior_off_map: dict[int, float],
    prior_def_map: dict[int, float],
    prior_off_ff_map: dict[int, np.ndarray],
    prior_def_ff_map: dict[int, np.ndarray],
    prior_weight: float = 4.0,
    n_iters: int = 8,
) -> tuple[
    pd.DataFrame,
    dict[int, float],
    dict[int, float],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
]:
    """
    Compute strictly leak-free, day-by-day iterative opponent-adjusted offensive
    and defensive efficiency AND opponent-adjusted Four Factors (2P%, TOV%, OREB%, FTR)
    blended with decaying transfer-adjusted preseason priors.
    """
    s_df = _ensure_writable_df(
        season_df.sort_values(["game_date", "game_id", "team_id"]).reset_index(drop=True)
    )
    league_eff = float(s_df["raw_off_eff"].mean()) if len(s_df) > 0 else LEAGUE_AVG_EFF
    if not np.isfinite(league_eff) or league_eff <= 50.0:
        league_eff = LEAGUE_AVG_EFF

    off_ff_cols = ["two_pt_pct", "tov_rate", "oreb_rate", "ft_rate"]
    def_ff_cols = ["opp_two_pt_pct", "opp_tov_rate", "opp_oreb_rate", "opp_ft_rate"]

    raw_off_ff = s_df[off_ff_cols].to_numpy(dtype=float, copy=True)
    raw_def_ff = s_df[def_ff_cols].to_numpy(dtype=float, copy=True)
    league_ff = np.nanmean(raw_off_ff, axis=0) if len(s_df) > 0 else LEAGUE_AVG_FF.copy()
    league_ff = np.where(np.isfinite(league_ff) & (league_ff > 0.01), league_ff, LEAGUE_AVG_FF)
    for k in range(4):
        raw_off_ff[:, k] = np.where(np.isfinite(raw_off_ff[:, k]), raw_off_ff[:, k], league_ff[k])
        raw_def_ff[:, k] = np.where(np.isfinite(raw_def_ff[:, k]), raw_def_ff[:, k], league_ff[k])

    teams = np.sort(s_df["team_id"].unique())
    n_teams = len(teams)
    team_to_idx = {int(tid): i for i, tid in enumerate(teams)}

    default_prior_off = league_eff - 1.5
    default_prior_def = league_eff + 1.5
    prior_off = np.array(
        [prior_off_map.get(int(tid), default_prior_off) for tid in teams], dtype=float
    )
    prior_def = np.array(
        [prior_def_map.get(int(tid), default_prior_def) for tid in teams], dtype=float
    )
    prior_off_ff = np.array(
        [prior_off_ff_map.get(int(tid), league_ff) for tid in teams], dtype=float
    )
    prior_def_ff = np.array(
        [prior_def_ff_map.get(int(tid), league_ff) for tid in teams], dtype=float
    )

    t_idx = s_df["team_id"].map(team_to_idx).to_numpy(dtype=np.int64, copy=True)
    o_idx = s_df["opponent_team_id"].map(team_to_idx).to_numpy(dtype=np.int64, copy=True)

    hca_signed = np.where(
        s_df["neutral_site"].to_numpy(dtype=bool, copy=True),
        0.0,
        np.where(s_df["is_home"].to_numpy(dtype=bool, copy=True), HCA_EFF_HALF, -HCA_EFF_HALF),
    )
    raw_off_neutral = s_df["raw_off_eff"].to_numpy(dtype=float, copy=True) - hca_signed
    raw_def_neutral = s_df["raw_def_eff"].to_numpy(dtype=float, copy=True) + hca_signed

    pre_adj_off = np.zeros(len(s_df), dtype=float)
    pre_adj_def = np.zeros(len(s_df), dtype=float)
    pre_adj_off_ff = np.zeros((len(s_df), 4), dtype=float)
    pre_adj_def_ff = np.zeros((len(s_df), 4), dtype=float)

    ff_prior_w = max(float(prior_weight), 2.5)
    dates = s_df["game_date"].to_numpy(copy=True)
    _, start_indices = np.unique(dates, return_index=True)

    for d_idx, start_pos in enumerate(start_indices):
        end_pos = start_indices[d_idx + 1] if d_idx + 1 < len(start_indices) else len(s_df)

        if start_pos == 0:
            adj_off = prior_off.copy()
            adj_def = prior_def.copy()
            adj_off_ff = prior_off_ff.copy()
            adj_def_ff = prior_def_ff.copy()
        else:
            t_slice = t_idx[:start_pos]
            o_slice = o_idx[:start_pos]
            off_slice = raw_off_neutral[:start_pos]
            def_slice = raw_def_neutral[:start_pos]
            off_ff_slice = raw_off_ff[:start_pos]
            def_ff_slice = raw_def_ff[:start_pos]

            gp = np.bincount(t_slice, minlength=n_teams).astype(float)
            adj_off = prior_off.copy()
            adj_def = prior_def.copy()
            adj_off_ff = prior_off_ff.copy()
            adj_def_ff = prior_def_ff.copy()

            for _ in range(n_iters):
                opp_def_safe = np.clip(adj_def[o_slice], 65.0, 150.0)
                opp_off_safe = np.clip(adj_off[o_slice], 65.0, 150.0)
                g_adj_off = off_slice * (league_eff / opp_def_safe)
                g_adj_def = def_slice * (league_eff / opp_off_safe)

                sum_off = np.bincount(t_slice, weights=g_adj_off, minlength=n_teams)
                sum_def = np.bincount(t_slice, weights=g_adj_def, minlength=n_teams)

                adj_off = (sum_off + prior_weight * prior_off) / (gp + prior_weight)
                adj_def = (sum_def + prior_weight * prior_def) / (gp + prior_weight)

                for k in range(4):
                    g_off_k = off_ff_slice[:, k] - (adj_def_ff[o_slice, k] - league_ff[k])
                    g_def_k = def_ff_slice[:, k] - (adj_off_ff[o_slice, k] - league_ff[k])
                    sum_off_k = np.bincount(t_slice, weights=g_off_k, minlength=n_teams)
                    sum_def_k = np.bincount(t_slice, weights=g_def_k, minlength=n_teams)
                    adj_off_ff[:, k] = np.clip(
                        (sum_off_k + ff_prior_w * prior_off_ff[:, k]) / (gp + ff_prior_w),
                        0.03,
                        0.85,
                    )
                    adj_def_ff[:, k] = np.clip(
                        (sum_def_k + ff_prior_w * prior_def_ff[:, k]) / (gp + ff_prior_w),
                        0.03,
                        0.85,
                    )

        today_teams = t_idx[start_pos:end_pos]
        pre_adj_off[start_pos:end_pos] = adj_off[today_teams]
        pre_adj_def[start_pos:end_pos] = adj_def[today_teams]
        pre_adj_off_ff[start_pos:end_pos] = adj_off_ff[today_teams]
        pre_adj_def_ff[start_pos:end_pos] = adj_def_ff[today_teams]

    gp_all = np.bincount(t_idx, minlength=n_teams).astype(float)
    final_off = prior_off.copy()
    final_def = prior_def.copy()
