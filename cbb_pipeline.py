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
from sklearn.pipeline import Pipeline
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
HCA_EFF_HALF = 2.35  # ~4.70 pts/100 possessions (~3.2 game pts) total home-court advantage
BLOWOUT_CAP = 34.0
RESIDUAL_CAP = 18.0
OFFSEASON_CARRYOVER = 0.45


class CalibratedMarginModel:
    """
    Wraps a RidgeCV margin pipeline and applies an out-of-sample variance-rescaling
    multiplier so predicted spreads match true game-margin dispersion instead of
    shrinking toward zero (which otherwise creates systematic underdog bias).
    """

    def __init__(self, pipeline: Pipeline, scale_factor: float = 1.0):
        self.pipeline = pipeline
        self.scale_factor = float(scale_factor)
        if hasattr(pipeline, "feature_names_in_"):
            self.feature_names_in_ = pipeline.feature_names_in_

    @property
    def alpha_(self) -> float:
        return float(self.pipeline.named_steps["ridge"].alpha_)

    def predict(self, X) -> np.ndarray:
        raw_pred = np.asarray(self.pipeline.predict(X), dtype=float)
        return raw_pred * self.scale_factor


def fit_calibrated_margin_model(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    alphas: np.ndarray | None = None,
) -> CalibratedMarginModel:
    """
    Fit a StandardScaler + RidgeCV pipeline and calibrate spread dispersion
    using chronological out-of-season predictions so favorites and underdogs are
    projected with realistic margin variance.
    """
    if alphas is None:
        alphas = np.logspace(0.5, 3.0, 25)

    w_full = compute_sample_weights(train_df)
    full_pipe = Pipeline(
        [("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=alphas))]
    )
    full_pipe.fit(
        train_df[feature_cols], train_df["point_margin"], ridge__sample_weight=w_full
    )

    seasons = sorted(train_df["season"].dropna().unique().tolist())
    oof_preds: list[np.ndarray] = []
    oof_actuals: list[np.ndarray] = []

    if len(seasons) >= 2:
        for val_s in seasons[1:]:
            tr_sub = train_df[train_df["season"] < val_s]
            va_sub = train_df[train_df["season"] == val_s]
            if len(tr_sub) < 100 or len(va_sub) < 50:
                continue
            w_sub = compute_sample_weights(tr_sub)
            sub_pipe = Pipeline(
                [("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=alphas))]
            )
            sub_pipe.fit(
                tr_sub[feature_cols], tr_sub["point_margin"], ridge__sample_weight=w_sub
            )
            oof_preds.append(
                np.asarray(sub_pipe.predict(va_sub[feature_cols]), dtype=float)
            )
            oof_actuals.append(va_sub["point_margin"].to_numpy(dtype=float, copy=True))

    if oof_preds:
        all_p = np.concatenate(oof_preds)
        all_y = np.concatenate(oof_actuals)
        pred_std = float(np.std(all_p))
        actual_std = float(np.std(all_y))
        scale_factor = (
            float(np.clip(actual_std / pred_std, 1.0, 1.75)) if pred_std > 1e-6 else 1.0
        )
    else:
        in_p = np.asarray(full_pipe.predict(train_df[feature_cols]), dtype=float)
        in_y = train_df["point_margin"].to_numpy(dtype=float, copy=True)
        pred_std = float(np.std(in_p))
        actual_std = float(np.std(in_y))
        scale_factor = (
            float(np.clip(actual_std / pred_std, 1.0, 1.75)) if pred_std > 1e-6 else 1.0
        )

    return CalibratedMarginModel(pipeline=full_pipe, scale_factor=scale_factor)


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
    blended with decaying preseason priors.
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
    final_off_ff = prior_off_ff.copy()
    final_def_ff = prior_def_ff.copy()

    for _ in range(n_iters):
        opp_def_safe = np.clip(final_def[o_idx], 65.0, 150.0)
        opp_off_safe = np.clip(final_off[o_idx], 65.0, 150.0)
        g_adj_off = raw_off_neutral * (league_eff / opp_def_safe)
        g_adj_def = raw_def_neutral * (league_eff / opp_off_safe)

        sum_off = np.bincount(t_idx, weights=g_adj_off, minlength=n_teams)
        sum_def = np.bincount(t_idx, weights=g_adj_def, minlength=n_teams)

        final_off = (sum_off + prior_weight * prior_off) / (gp_all + prior_weight)
        final_def = (sum_def + prior_weight * prior_def) / (gp_all + prior_weight)

        for k in range(4):
            g_off_k = raw_off_ff[:, k] - (final_def_ff[o_idx, k] - league_ff[k])
            g_def_k = raw_def_ff[:, k] - (final_off_ff[o_idx, k] - league_ff[k])
            sum_off_k = np.bincount(t_idx, weights=g_off_k, minlength=n_teams)
            sum_def_k = np.bincount(t_idx, weights=g_def_k, minlength=n_teams)
            final_off_ff[:, k] = np.clip(
                (sum_off_k + ff_prior_w * prior_off_ff[:, k]) / (gp_all + ff_prior_w),
                0.03,
                0.85,
            )
            final_def_ff[:, k] = np.clip(
                (sum_def_k + ff_prior_w * prior_def_ff[:, k]) / (gp_all + ff_prior_w),
                0.03,
                0.85,
            )

    end_off_map = {int(teams[i]): float(final_off[i]) for i in range(n_teams)}
    end_def_map = {int(teams[i]): float(final_def[i]) for i in range(n_teams)}
    end_off_ff_map = {int(teams[i]): final_off_ff[i].copy() for i in range(n_teams)}
    end_def_ff_map = {int(teams[i]): final_def_ff[i].copy() for i in range(n_teams)}

    carry = OFFSEASON_CARRYOVER
    revert = 1.0 - carry
    next_prior_off = {
        tid: carry * val + revert * league_eff for tid, val in end_off_map.items()
    }
    next_prior_def = {
        tid: carry * val + revert * league_eff for tid, val in end_def_map.items()
    }
    next_prior_off_ff = {
        tid: carry * val + revert * league_ff for tid, val in end_off_ff_map.items()
    }
    next_prior_def_ff = {
        tid: carry * val + revert * league_ff for tid, val in end_def_ff_map.items()
    }

    cur_adj_off = s_df["team_id"].map(end_off_map).to_numpy(dtype=float, copy=True)
    cur_adj_def = s_df["team_id"].map(end_def_map).to_numpy(dtype=float, copy=True)

    new_cols: dict[str, np.ndarray] = {
        "pre_adj_off": pre_adj_off,
        "pre_adj_def": pre_adj_def,
        "pre_adj_net": pre_adj_off - pre_adj_def,
        "cur_adj_off": cur_adj_off,
        "cur_adj_def": cur_adj_def,
        "cur_adj_net": cur_adj_off - cur_adj_def,
    }
    for k, col in enumerate(off_ff_cols):
        new_cols[f"pre_adj_{col}"] = pre_adj_off_ff[:, k]
        new_cols[f"cur_adj_{col}"] = s_df["team_id"].map(
            lambda tid, idx=k: float(end_off_ff_map[int(tid)][idx])
        ).to_numpy(dtype=float, copy=True)
    for k, col in enumerate(def_ff_cols):
        new_cols[f"pre_adj_{col}"] = pre_adj_def_ff[:, k]
        new_cols[f"cur_adj_{col}"] = s_df["team_id"].map(
            lambda tid, idx=k: float(end_def_ff_map[int(tid)][idx])
        ).to_numpy(dtype=float, copy=True)

    s_df = pd.concat([s_df, pd.DataFrame(new_cols, index=s_df.index)], axis=1)
    return s_df, next_prior_off, next_prior_def, next_prior_off_ff, next_prior_def_ff


def engineer_team_rolling_features(
    raw: pd.DataFrame,
    ewm_span: int = 10,
    prior_weight: float = 4.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Clean raw team box scores, filter non-D1 matchups, normalize overtime pace,
    compute leak-free pre-game opponent-adjusted efficiency and Four Factors with
    decaying preseason priors, empirical-Bayes 3PT/FT shooting, and rest differentials.
    """
    df = _ensure_writable_df(raw)
    df["game_id"] = df["game_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce").dt.normalize()
    df["team_id"] = pd.to_numeric(df["team_id"], errors="coerce")
    df["opponent_team_id"] = pd.to_numeric(df["opponent_team_id"], errors="coerce")
    df = df.dropna(subset=["game_date", "team_id", "opponent_team_id"]).copy()
    df["team_id"] = df["team_id"].astype(int)
    df["opponent_team_id"] = df["opponent_team_id"].astype(int)
    df["team_name"] = _resolve_team_names(df)

    d1_by_season = _identify_d1_teams(df)
    keep_mask = df.apply(
        lambda r: (
            int(r["team_id"]) in d1_by_season.get(int(r["season"]), set())
            and int(r["opponent_team_id"]) in d1_by_season.get(int(r["season"]), set())
        ),
        axis=1,
    )
    df = df[keep_mask].copy()

    df = df.drop_duplicates(subset=["season", "game_id", "team_id"], keep="last")
    game_counts = df.groupby(["season", "game_id"])["team_id"].transform("count")
    df = df[game_counts == 2].copy()

    home_away = df.get("team_home_away", pd.Series("away", index=df.index)).astype(str).str.lower()
    df["is_home"] = (home_away == "home").to_numpy(dtype=bool, copy=True)
    df["neutral_site"] = (
        _to_bool_series(df["neutral_site"]) if "neutral_site" in df.columns else False
    )

    # Detect overtime games to scale tempo back to 40 regulation minutes
    ot_periods = pd.Series(np.zeros(len(df), dtype=float), index=df.index, dtype=float)
    detected_ot_col = False
    for p_col in ["periods", "period", "num_periods"]:
        if p_col in df.columns:
            p_vals = pd.to_numeric(df[p_col], errors="coerce")
            if p_vals.notna().any():
                ot_periods = (p_vals.fillna(2.0) - 2.0).clip(lower=0.0)
                detected_ot_col = True
                break
    if not detected_ot_col:
        for m_col in ["team_minutes", "minutes"]:
            if m_col in df.columns:
                m_vals = pd.to_numeric(df[m_col], errors="coerce")
                if m_vals.notna().any():
                    ot_periods = np.round((m_vals.fillna(200.0) - 200.0) / 25.0).clip(lower=0.0)
                    break

    df["is_ot"] = (ot_periods > 0.0).to_numpy(dtype=bool, copy=True)
    df["game_minutes"] = 40.0 + 5.0 * ot_periods

    df["pts"] = _pick_col(df, ["team_score", "points"])
    df["fgm"] = _pick_col(df, ["field_goals_made"])
    df["fga"] = _pick_col(df, ["field_goals_attempted"])
    df["tpm"] = _pick_col(df, ["three_point_field_goals_made"])
    df["tpa"] = _pick_col(df, ["three_point_field_goals_attempted"])
    df["ftm"] = _pick_col(df, ["free_throws_made"])
    df["fta"] = _pick_col(df, ["free_throws_attempted"])
    df["oreb"] = _pick_col(df, ["offensive_rebounds"])
    df["dreb"] = _pick_col(df, ["defensive_rebounds"])
    df["tov"] = _pick_col(df, ["turnovers", "total_turnovers"])

    df = df[(df["pts"] > 0) & (df["fga"] > 0)].copy()
    game_counts = df.groupby(["season", "game_id"])["team_id"].transform("count")
    df = df[game_counts == 2].copy()

    opp_cols = df[
        [
            "season",
            "game_id",
            "team_id",
            "pts",
            "fgm",
            "fga",
            "tpm",
            "tpa",
            "fta",
            "oreb",
            "dreb",
            "tov",
        ]
    ].rename(
        columns={
            "team_id": "opponent_team_id",
            "pts": "opp_pts",
            "fgm": "opp_fgm",
            "fga": "opp_fga",
            "tpm": "opp_tpm",
            "tpa": "opp_tpa",
            "fta": "opp_fta",
            "oreb": "opp_oreb",
            "dreb": "opp_dreb",
            "tov": "opp_tov",
        }
    )
    df = df.merge(opp_cols, on=["season", "game_id", "opponent_team_id"], how="inner")

    team_poss = df["fga"] - df["oreb"] + df["tov"] + 0.475 * df["fta"]
    opp_poss = df["opp_fga"] - df["opp_oreb"] + df["opp_tov"] + 0.475 * df["opp_fta"]
    raw_poss = (0.5 * (team_poss + opp_poss)).clip(lower=45.0)

    # Per-possession efficiency uses actual game possessions; tempo uses 40-min scaled possessions
    df["raw_off_eff"] = (100.0 * df["pts"] / raw_poss).clip(45.0, 165.0)
    df["raw_def_eff"] = (100.0 * df["opp_pts"] / raw_poss).clip(45.0, 165.0)
    df["poss"] = (raw_poss * (40.0 / df["game_minutes"])).clip(lower=45.0)

    two_m = (df["fgm"] - df["tpm"]).clip(lower=0.0)
    two_a = (df["fga"] - df["tpa"]).clip(lower=1.0)
    df["two_pt_pct"] = two_m / two_a
    df["three_pt_pct"] = df["tpm"] / df["tpa"].clip(lower=1.0)
    df["three_pa_rate"] = df["tpa"] / df["fga"].clip(lower=1.0)
    df["ft_pct"] = np.where(df["fta"] > 0, df["ftm"] / df["fta"], np.nan)
    df["efg_pct"] = (df["fgm"] + 0.5 * df["tpm"]) / df["fga"].clip(lower=1.0)
    df["tov_rate"] = df["tov"] / raw_poss
    df["oreb_rate"] = df["oreb"] / (df["oreb"] + df["opp_dreb"]).clip(lower=1.0)
    df["ft_rate"] = df["fta"] / df["fga"].clip(lower=1.0)

    opp_two_m = (df["opp_fgm"] - df["opp_tpm"]).clip(lower=0.0)
    opp_two_a = (df["opp_fga"] - df["opp_tpa"]).clip(lower=1.0)
    df["opp_two_pt_pct"] = opp_two_m / opp_two_a
    df["opp_three_pt_pct"] = df["opp_tpm"] / df["opp_tpa"].clip(lower=1.0)
    df["opp_efg_pct"] = (df["opp_fgm"] + 0.5 * df["opp_tpm"]) / df["opp_fga"].clip(lower=1.0)
    df["opp_tov_rate"] = df["opp_tov"] / raw_poss
    df["opp_oreb_rate"] = df["opp_oreb"] / (df["opp_oreb"] + df["dreb"]).clip(lower=1.0)
    df["opp_ft_rate"] = df["opp_fta"] / df["opp_fga"].clip(lower=1.0)

    df = df.sort_values(["season", "game_date", "game_id", "team_id"]).reset_index(drop=True)

    prev_game_date = df.groupby(["season", "team_id"])["game_date"].shift(1)
    df["days_rest"] = (df["game_date"] - prev_game_date).dt.days.fillna(7.0).clip(1.0, 7.0)
    df["is_b2b"] = (df["days_rest"] == 1.0).astype(float)
    df["games_played"] = df.groupby(["season", "team_id"]).cumcount()

    stat_cols = [
        "raw_off_eff",
        "raw_def_eff",
        "two_pt_pct",
        "three_pt_pct",
        "three_pa_rate",
        "ft_pct",
        "efg_pct",
        "tov_rate",
        "oreb_rate",
        "ft_rate",
        "opp_two_pt_pct",
        "opp_three_pt_pct",
        "opp_efg_pct",
        "opp_tov_rate",
        "opp_oreb_rate",
        "opp_ft_rate",
        "poss",
    ]

    grouped = df.groupby(["season", "team_id"], group_keys=False)
    rolling_dict = {}
    for col in stat_cols:
        rolling_dict[f"roll_{col}"] = grouped[col].transform(
            lambda s: s.shift(1).ewm(span=ewm_span, min_periods=1).mean()
        )
        rolling_dict[f"cur_{col}"] = grouped[col].transform(
            lambda s: s.ewm(span=ewm_span, min_periods=1).mean()
        )
    df = pd.concat([df, pd.DataFrame(rolling_dict, index=df.index)], axis=1)

    gp_pre = df["games_played"].astype(float)
    gp_cur = gp_pre + 1.0
    reg_dict = {
        "roll_reg_three_pt_pct": (
            gp_pre * df["roll_three_pt_pct"].fillna(LEAGUE_AVG_3PT) + 12.0 * LEAGUE_AVG_3PT
        )
        / (gp_pre + 12.0),
        "roll_reg_opp_three_pt_pct": (
            gp_pre * df["roll_opp_three_pt_pct"].fillna(LEAGUE_AVG_3PT) + 12.0 * LEAGUE_AVG_3PT
        )
        / (gp_pre + 12.0),
        "roll_reg_ft_pct": (
            gp_pre * df["roll_ft_pct"].fillna(LEAGUE_AVG_FT) + 10.0 * LEAGUE_AVG_FT
        )
        / (gp_pre + 10.0),
        "cur_reg_three_pt_pct": (
            gp_cur * df["cur_three_pt_pct"].fillna(LEAGUE_AVG_3PT) + 12.0 * LEAGUE_AVG_3PT
        )
        / (gp_cur + 12.0),
        "cur_reg_opp_three_pt_pct": (
            gp_cur * df["cur_opp_three_pt_pct"].fillna(LEAGUE_AVG_3PT) + 12.0 * LEAGUE_AVG_3PT
        )
        / (gp_cur + 12.0),
        "cur_reg_ft_pct": (
            gp_cur * df["cur_ft_pct"].fillna(LEAGUE_AVG_FT) + 10.0 * LEAGUE_AVG_FT
        )
        / (gp_cur + 10.0),
    }
    df = pd.concat([df, pd.DataFrame(reg_dict, index=df.index)], axis=1)

    season_frames: list[pd.DataFrame] = []
    prior_off_map: dict[int, float] = {}
    prior_def_map: dict[int, float] = {}
    prior_off_ff_map: dict[int, np.ndarray] = {}
    prior_def_ff_map: dict[int, np.ndarray] = {}

    for season in sorted(df["season"].unique()):
        s_slice = df[df["season"] == season].copy()
        (
            s_adj,
            prior_off_map,
            prior_def_map,
            prior_off_ff_map,
            prior_def_ff_map,
        ) = _compute_season_opponent_adjusted_eff(
            s_slice,
            prior_off_map=prior_off_map,
            prior_def_map=prior_def_map,
            prior_off_ff_map=prior_off_ff_map,
            prior_def_ff_map=prior_def_ff_map,
            prior_weight=prior_weight,
            n_iters=8,
        )
        season_frames.append(s_adj)

    rolled = _ensure_writable_df(pd.concat(season_frames, ignore_index=True))
    rolled = rolled.sort_values(["season", "game_date", "game_id", "team_id"]).reset_index(drop=True)

    latest_rows = (
        rolled.sort_values(["season", "game_date", "game_id"])
        .groupby(["season", "team_id"], as_index=False)
        .last()
    )

    latest_stats = _ensure_writable_df(
        pd.DataFrame(
            {
                "season": latest_rows["season"],
                "team_id": latest_rows["team_id"],
                "team_name": latest_rows["team_name"],
                "games_played": latest_rows["games_played"] + 1,
                "last_game_date": latest_rows["game_date"],
                "adj_off_eff": latest_rows["cur_adj_off"],
                "adj_def_eff": latest_rows["cur_adj_def"],
                "adj_net_eff": latest_rows["cur_adj_net"],
                "roll_off_eff": latest_rows["cur_raw_off_eff"],
                "roll_def_eff": latest_rows["cur_raw_def_eff"],
                "roll_two_pt_pct": latest_rows["cur_adj_two_pt_pct"],
                "roll_three_pt_pct": latest_rows["cur_reg_three_pt_pct"],
                "roll_three_pa_rate": latest_rows["cur_three_pa_rate"],
                "roll_ft_pct": latest_rows["cur_reg_ft_pct"],
                "roll_efg_pct": latest_rows["cur_efg_pct"],
                "roll_tov_rate": latest_rows["cur_adj_tov_rate"],
                "roll_oreb_rate": latest_rows["cur_adj_oreb_rate"],
                "roll_ft_rate": latest_rows["cur_adj_ft_rate"],
                "roll_opp_two_pt_pct": latest_rows["cur_adj_opp_two_pt_pct"],
                "roll_opp_three_pt_pct": latest_rows["cur_reg_opp_three_pt_pct"],
                "roll_opp_efg_pct": latest_rows["cur_opp_efg_pct"],
                "roll_opp_tov_rate": latest_rows["cur_adj_opp_tov_rate"],
                "roll_opp_oreb_rate": latest_rows["cur_adj_opp_oreb_rate"],
                "roll_opp_ft_rate": latest_rows["cur_adj_opp_ft_rate"],
                "roll_poss": latest_rows["cur_poss"],
            }
        )
    )
    return rolled, latest_stats


def build_matchups_with_elo(rolled: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, float]]:
    """
    Pair team-level pre-game features into single game rows, compute leak-free
    pre-game Elo ratings with offseason regression, and engineer matchup features.
    """
    df = _ensure_writable_df(rolled)
    home_df = df[df["is_home"]].copy()
    away_df = df[~df["is_home"]].copy()

    # Fallback for neutral-site games where both rows might be flagged away
    paired_ids = set(zip(home_df["season"], home_df["game_id"]))
    unpaired = df[~df.set_index(["season", "game_id"]).index.isin(paired_ids)].copy()
    if not unpaired.empty:
        unpaired = unpaired.sort_values(["season", "game_date", "game_id", "team_id"])
        unpaired["row_rank"] = unpaired.groupby(["season", "game_id"]).cumcount()
        home_df = pd.concat([home_df, unpaired[unpaired["row_rank"] == 0]], ignore_index=True)
        away_df = pd.concat([away_df, unpaired[unpaired["row_rank"] == 1]], ignore_index=True)

    merged = home_df.merge(
        away_df,
        on=["season", "game_id"],
        suffixes=("_home", "_away"),
        how="inner",
    )
    merged = merged.sort_values(["season", "game_date_home", "game_id"]).reset_index(drop=True)

    elos: dict[int, float] = {}
    last_season: int | None = None
    home_elo_pre = np.zeros(len(merged), dtype=float)
    away_elo_pre = np.zeros(len(merged), dtype=float)

    for i, row in merged.iterrows():
        s = int(row["season"])
        if last_season is not None and s != last_season:
            elos = {tid: 0.75 * r + 0.25 * 1500.0 for tid, r in elos.items()}
        last_season = s

        hid = int(row["team_id_home"])
        aid = int(row["team_id_away"])
        h_elo = elos.get(hid, 1500.0)
        a_elo = elos.get(aid, 1500.0)

        home_elo_pre[i] = h_elo
        away_elo_pre[i] = a_elo

        neutral = bool(row["neutral_site_home"])
        hca_elo = 0.0 if neutral else 75.0
        exp_home = 1.0 / (1.0 + 10.0 ** ((a_elo - (h_elo + hca_elo)) / 400.0))

        margin = float(row["pts_home"] - row["pts_away"])
        actual_home = 1.0 if margin > 0 else 0.0
        elo_diff_winner = (h_elo + hca_elo - a_elo) if margin > 0 else (a_elo - (h_elo + hca_elo))
        mov_mult = ((abs(margin) + 3.0) ** 0.8) / (7.5 + 0.006 * max(0.0, elo_diff_winner))
        delta = 20.0 * mov_mult * (actual_home - exp_home)

        elos[hid] = h_elo + delta
        elos[aid] = a_elo - delta

    neutral_arr = merged["neutral_site_home"].to_numpy(dtype=bool, copy=True)
    is_home_court = np.where(neutral_arr, 0.0, 1.0)
    pace_avg = 0.5 * (
        merged["roll_poss_home"].fillna(68.0).to_numpy(dtype=float, copy=True)
        + merged["roll_poss_away"].fillna(68.0).to_numpy(dtype=float, copy=True)
    )
    adj_net_diff = (
        merged["pre_adj_net_home"].to_numpy(dtype=float, copy=True)
        - merged["pre_adj_net_away"].to_numpy(dtype=float, copy=True)
    )
    expected_margin_raw = adj_net_diff * (pace_avg / 100.0) + (2.0 * HCA_EFF_HALF * is_home_court)
    raw_point_margin = (
        merged["pts_home"].to_numpy(dtype=float, copy=True)
        - merged["pts_away"].to_numpy(dtype=float, copy=True)
    )

    h_oreb = merged["pre_adj_oreb_rate_home"].to_numpy(dtype=float, copy=True)
    a_oreb = merged["pre_adj_oreb_rate_away"].to_numpy(dtype=float, copy=True)
    h_opp_oreb = merged["pre_adj_opp_oreb_rate_home"].to_numpy(dtype=float, copy=True)
    a_opp_oreb = merged["pre_adj_opp_oreb_rate_away"].to_numpy(dtype=float, copy=True)

    h_tov = merged["pre_adj_tov_rate_home"].to_numpy(dtype=float, copy=True)
    a_tov = merged["pre_adj_tov_rate_away"].to_numpy(dtype=float, copy=True)
    h_opp_tov = merged["pre_adj_opp_tov_rate_home"].to_numpy(dtype=float, copy=True)
    a_opp_tov = merged["pre_adj_opp_tov_rate_away"].to_numpy(dtype=float, copy=True)

    games = pd.DataFrame(
        {
            "season": merged["season"],
            "game_id": merged["game_id"],
            "game_date": merged["game_date_home"],
            "home_id": merged["team_id_home"],
            "away_id": merged["team_id_away"],
            "home_name": merged["team_name_home"],
            "away_name": merged["team_name_away"],
            "neutral_site": neutral_arr,
            "games_played_home": merged["games_played_home"],
            "games_played_away": merged["games_played_away"],
            "raw_point_margin": raw_point_margin,
            "point_margin": _cap_blowout_margin(raw_point_margin, BLOWOUT_CAP),
            "home_win": (raw_point_margin > 0).astype(int),
            "elo_diff": home_elo_pre - away_elo_pre,
            "adj_off_diff": merged["pre_adj_off_home"] - merged["pre_adj_off_away"],
            "adj_def_diff": merged["pre_adj_def_home"] - merged["pre_adj_def_away"],
            "adj_net_diff": adj_net_diff,
            "expected_margin_raw": expected_margin_raw,
            "two_pt_diff": merged["pre_adj_two_pt_pct_home"] - merged["pre_adj_two_pt_pct_away"],
            "three_pt_diff": merged["roll_reg_three_pt_pct_home"] - merged["roll_reg_three_pt_pct_away"],
            "three_pa_rate_diff": merged["roll_three_pa_rate_home"] - merged["roll_three_pa_rate_away"],
            "ft_pct_diff": merged["roll_reg_ft_pct_home"] - merged["roll_reg_ft_pct_away"],
            "tov_diff": h_tov - a_tov,
            "oreb_diff": h_oreb - a_oreb,
            "ftr_diff": merged["pre_adj_ft_rate_home"] - merged["pre_adj_ft_rate_away"],
            "opp_two_pt_diff": merged["pre_adj_opp_two_pt_pct_home"] - merged["pre_adj_opp_two_pt_pct_away"],
            "opp_three_pt_diff": merged["roll_reg_opp_three_pt_pct_home"] - merged["roll_reg_opp_three_pt_pct_away"],
            "opp_tov_diff": h_opp_tov - a_opp_tov,
            "opp_oreb_diff": h_opp_oreb - a_opp_oreb,
            "opp_ftr_diff": merged["pre_adj_opp_ft_rate_home"] - merged["pre_adj_opp_ft_rate_away"],
            "oreb_mismatch_diff": (h_oreb + a_opp_oreb) - (a_oreb + h_opp_oreb),
            "tov_mismatch_diff": (h_tov + a_opp_tov) - (a_tov + h_opp_tov),
            "pace_avg": pace_avg,
            "is_home_court": is_home_court,
            "rest_diff": merged["days_rest_home"] - merged["days_rest_away"],
            "b2b_diff": merged["is_b2b_home"] - merged["is_b2b_away"],
        }
    )
    return _ensure_writable_df(games), elos


def build_feature_row(
    h_row: pd.Series,
    a_row: pd.Series,
    neutral_site: bool = False,
    game_date=None,
) -> dict[str, float]:
    """Build a single inference feature dictionary matching `FEATURES`."""
    is_home_court = 0.0 if neutral_site else 1.0
    h_pace = float(h_row.get("roll_poss", 68.0))
    a_pace = float(a_row.get("roll_poss", 68.0))
    pace_avg = 0.5 * (h_pace + a_pace)

    h_net = float(h_row["adj_net_eff"])
    a_net = float(a_row["adj_net_eff"])
    adj_net_diff = h_net - a_net
    expected_margin_raw = adj_net_diff * (pace_avg / 100.0) + (2.0 * HCA_EFF_HALF * is_home_court)

    h_rest = compute_days_rest(h_row.get("last_game_date"), game_date)
    a_rest = compute_days_rest(a_row.get("last_game_date"), game_date)

    h_oreb = float(h_row["roll_oreb_rate"])
    a_oreb = float(a_row["roll_oreb_rate"])
    h_opp_oreb = float(h_row["roll_opp_oreb_rate"])
    a_opp_oreb = float(a_row["roll_opp_oreb_rate"])

    h_tov = float(h_row["roll_tov_rate"])
    a_tov = float(a_row["roll_tov_rate"])
    h_opp_tov = float(h_row["roll_opp_tov_rate"])
    a_opp_tov = float(a_row["roll_opp_tov_rate"])

    return {
        "elo_diff": float(h_row.get("elo", 1500.0)) - float(a_row.get("elo", 1500.0)),
        "adj_off_diff": float(h_row["adj_off_eff"]) - float(a_row["adj_off_eff"]),
        "adj_def_diff": float(h_row["adj_def_eff"]) - float(a_row["adj_def_eff"]),
        "adj_net_diff": adj_net_diff,
        "expected_margin_raw": expected_margin_raw,
        "two_pt_diff": float(h_row["roll_two_pt_pct"]) - float(a_row["roll_two_pt_pct"]),
        "three_pt_diff": float(h_row["roll_three_pt_pct"]) - float(a_row["roll_three_pt_pct"]),
        "three_pa_rate_diff": float(h_row["roll_three_pa_rate"]) - float(a_row["roll_three_pa_rate"]),
        "ft_pct_diff": float(h_row.get("roll_ft_pct", LEAGUE_AVG_FT))
        - float(a_row.get("roll_ft_pct", LEAGUE_AVG_FT)),
        "tov_diff": h_tov - a_tov,
        "oreb_diff": h_oreb - a_oreb,
        "ftr_diff": float(h_row["roll_ft_rate"]) - float(a_row["roll_ft_rate"]),
        "opp_two_pt_diff": float(h_row["roll_opp_two_pt_pct"]) - float(a_row["roll_opp_two_pt_pct"]),
        "opp_three_pt_diff": float(h_row["roll_opp_three_pt_pct"]) - float(a_row["roll_opp_three_pt_pct"]),
        "opp_tov_diff": h_opp_tov - a_opp_tov,
        "opp_oreb_diff": h_opp_oreb - a_opp_oreb,
        "opp_ftr_diff": float(h_row.get("roll_opp_ft_rate", 0.32))
        - float(a_row.get("roll_opp_ft_rate", 0.32)),
        "oreb_mismatch_diff": (h_oreb + a_opp_oreb) - (a_oreb + h_opp_oreb),
        "tov_mismatch_diff": (h_tov + a_opp_tov) - (a_tov + h_opp_tov),
        "pace_avg": pace_avg,
        "is_home_court": is_home_court,
        "rest_diff": h_rest - a_rest,
        "b2b_diff": (1.0 if h_rest == 1.0 else 0.0) - (1.0 if a_rest == 1.0 else 0.0),
    }


def archive_closing_spreads(snapshot: dict[str, dict], archive_path: Path) -> None:
    """Persist captured ESPN pre-game/closing home spreads into a deduplicated CSV archive."""
    if not snapshot:
        return

    existing: dict[str, dict] = {}
    if archive_path.exists():
        try:
            old_df = pd.read_csv(archive_path, dtype={"game_id": str})
            for _, r in old_df.iterrows():
                gid = str(r.get("game_id", "")).replace(".0", "").strip()
                hp = pd.to_numeric(r.get("home_point"), errors="coerce")
                if gid and pd.notna(hp):
                    existing[gid] = {
                        "game_id": gid,
                        "home_point": float(hp),
                        "provider": str(r.get("provider", "ESPN")),
                        "updated_at": str(r.get("updated_at", "")),
                    }
        except Exception:
            existing = {}

    now_iso = datetime.now(timezone.utc).isoformat()
    changed = False
    for raw_gid, entry in snapshot.items():
        gid = str(raw_gid).replace(".0", "").strip()
        hp = entry.get("home_point") if isinstance(entry, dict) else None
        if not gid or hp is None:
            continue
        try:
            hp_val = float(hp)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(hp_val):
            continue

        prov = str(entry.get("provider") or "ESPN")
        if gid not in existing or existing[gid]["home_point"] != hp_val:
            existing[gid] = {
                "game_id": gid,
                "home_point": hp_val,
                "provider": prov,
                "updated_at": now_iso,
            }
            changed = True

    if changed and existing:
        try:
            out_df = pd.DataFrame(list(existing.values()))
            out_df.to_csv(archive_path, index=False)
        except Exception:
            pass


def load_closing_spreads_archive(archive_path: Path) -> pd.DataFrame:
    """Load archived closing/pre-game ESPN spreads from disk."""
    cols = ["game_id", "home_point", "provider"]
    if not archive_path.exists():
        return pd.DataFrame(columns=cols)
    try:
        df = pd.read_csv(archive_path, dtype={"game_id": str})
        if df.empty or "game_id" not in df.columns or "home_point" not in df.columns:
            return pd.DataFrame(columns=cols)
        df["game_id"] = df["game_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
        df["home_point"] = pd.to_numeric(df["home_point"], errors="coerce")
        df = df.dropna(subset=["game_id", "home_point"]).drop_duplicates(subset=["game_id"], keep="last")
        if "provider" not in df.columns:
            df["provider"] = "ESPN"
        return df[cols].reset_index(drop=True)
    except Exception:
        return pd.DataFrame(columns=cols)


def train_residual_model(
    train_df: pd.DataFrame,
    spreads_archive: pd.DataFrame,
    feature_cols: list[str],
    min_samples: int = 150,
) -> dict | None:
    """
    Fit a regularized RidgeCV model on market residuals (actual_margin - vegas_home_margin)
    once at least `min_samples` historical games have archived closing spreads.
    """
    if train_df.empty or spreads_archive.empty:
        return None

    df = train_df.copy()
    df["game_id_str"] = df["game_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    merged = df.merge(
        spreads_archive[["game_id", "home_point"]],
        left_on="game_id_str",
        right_on="game_id",
        how="inner",
    ).dropna(subset=feature_cols + ["point_margin", "home_point"])

    if len(merged) < min_samples:
        return None

    vegas_home_margin = -merged["home_point"].to_numpy(dtype=float, copy=True)
    actual_margin = merged["point_margin"].to_numpy(dtype=float, copy=True)
    residual_target = np.clip(actual_margin - vegas_home_margin, -RESIDUAL_CAP, RESIDUAL_CAP)

    w = compute_sample_weights(merged)
    res_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(1.0, 3.5, 25))),
        ]
    )
    res_pipe.fit(merged[feature_cols], residual_target, ridge__sample_weight=w)

    return {
        "model": res_pipe,
        "feature_cols": list(feature_cols),
        "n_samples": int(len(merged)),
    }


def predict_with_market_prior(
    feat_dict: dict[str, float],
    raw_margin_pred: float,
    home_point: float,
    residual_bundle: dict | None = None,
) -> tuple[float, str]:
    """
    Anchor box-score projection to ESPN's spread using either the trained
    Residual RidgeCV model (when 150+ lines are archived) or a 75/25 market warmup blend.
    """
    vegas_home_margin = -float(home_point)

    if residual_bundle is not None and "model" in residual_bundle:
        cols = residual_bundle.get("feature_cols", FEATURES)
        X_row = pd.DataFrame([{c: float(feat_dict.get(c, 0.0)) for c in cols}])[cols]
        pred_res = float(residual_bundle["model"].predict(X_row)[0])
        pred_res = float(np.clip(pred_res, -RESIDUAL_CAP, RESIDUAL_CAP))
        final_margin = vegas_home_margin + pred_res
        n_samp = residual_bundle.get("n_samples", 0)
        return final_margin, f"Market + Residual Ridge (n={n_samp})"

    final_margin = 0.75 * vegas_home_margin + 0.25 * float(raw_margin_pred)
    return final_margin, "Market Blend (75/25 Warmup)"
