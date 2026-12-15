import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from urllib3.util.retry import Retry

SDV_MBB_REPOS = (
    "sportsdataverse/sportsdataverse-mbb-data",
    "sportsdataverse/hoopR-mbb-data",
)

LEAGUE_AVG_EFF = 105.0
LEAGUE_AVG_3PT = 0.340
LEAGUE_AVG_FT = 0.715
THREE_PT_PRIOR_ATT = 25.0
FT_PRIOR_ATT = 15.0

FEATURES = [
    "net_eff_diff",
    "off_vs_def_home",
    "off_vs_def_away",
    "elo_diff",
    "two_pt_diff",
    "three_pt_diff",
    "three_pa_rate_diff",
    "ft_pct_diff",
    "tov_rate_diff",
    "oreb_rate_diff",
    "ft_rate_diff",
    "opp_two_pt_diff",
    "opp_three_pt_diff",
    "opp_tov_rate_diff",
    "opp_oreb_rate_diff",
    "tempo_avg",
    "rest_diff",
    "home_court",
]


# ---------------------------------------------------------------------------
# HTTP, Parquet & DataFrame Safety Utilities
# ---------------------------------------------------------------------------
def _build_http_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (compatible; NCAA-CBB-Predictor/1.0)",
            "Accept": "application/octet-stream, application/json, */*",
        }
    )
    return session


def _has_parquet_engine() -> bool:
    for mod in ("pyarrow", "fastparquet"):
        try:
            __import__(mod)
            return True
        except ImportError:
            continue
    return False


def _ensure_writable_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None:
        return pd.DataFrame()
    out = df.copy(deep=True)
    for col in out.columns:
        arr = out[col].to_numpy(copy=False)
        if isinstance(arr, np.ndarray) and not arr.flags.writeable:
            out[col] = arr.copy()
    return out


def _to_bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).astype(float) != 0.0
    return (
        s.astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "t", "yes", "y"})
    )


def _fetch_release_asset_map(
    session: requests.Session, repo: str, tag: str
) -> dict[str, str]:
    """Query GitHub release metadata; returns empty dict on 403 rate-limit or 404."""
    url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    try:
        resp = session.get(url, timeout=12)
        if resp.status_code != 200:
            return {}
        assets = resp.json().get("assets", [])
        return {
            a["name"]: a["browser_download_url"]
            for a in assets
            if "name" in a and "browser_download_url" in a
        }
    except Exception:
        return {}


def _download_single_season_box(
    session: requests.Session,
    season: int,
    has_parquet: bool,
    asset_maps: dict[tuple[str, str], dict[str, str]],
) -> tuple[pd.DataFrame | None, str]:
    tags = (
        "espn_mens_college_basketball_team_boxscores",
        "mbb_team_box",
    )
    prefixes = ("team_box", "mbb_team_box", "team_boxscore")
    extensions = (".parquet", ".csv.gz") if has_parquet else (".csv.gz", ".parquet")

    candidate_urls: list[tuple[str, str]] = []

    # 1. Direct GitHub release CDN URLs first (bypasses api.github.com 60 req/hr IP limit)
    for repo in SDV_MBB_REPOS:
        for tag in tags:
            for ext in extensions:
                for prefix in prefixes:
                    url = f"https://github.com/{repo}/releases/download/{tag}/{prefix}_{season}{ext}"
                    candidate_urls.append((ext, url))

    # 2. Fallback to GitHub Release API asset maps if direct URLs miss
    for repo in SDV_MBB_REPOS:
        for tag in tags:
            key = (repo, tag)
            if key not in asset_maps:
                asset_maps[key] = _fetch_release_asset_map(session, repo, tag)
            amap = asset_maps[key]
            for ext in extensions:
                for prefix in prefixes:
                    fname = f"{prefix}_{season}{ext}"
                    if fname in amap:
                        pair = (ext, amap[fname])
                        if pair not in candidate_urls:
                            candidate_urls.append(pair)

    last_err = "No matching release asset found"
    for ext, url in candidate_urls:
        if ext == ".parquet" and not has_parquet:
            last_err = "pyarrow/fastparquet not installed for .parquet files"
            continue
        try:
            resp = session.get(url, timeout=30)
            if resp.status_code == 404:
                last_err = f"404 Not Found ({url})"
                continue
            resp.raise_for_status()
            if ext == ".parquet":
                df = pd.read_parquet(io.BytesIO(resp.content))
            else:
                df = pd.read_csv(
                    io.BytesIO(resp.content), compression="gzip", low_memory=False
                )
            if df is not None and not df.empty:
                df = _ensure_writable_df(df)
                if "season" not in df.columns:
                    df["season"] = int(season)
                return df, ""
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"

    return None, last_err


def load_seasons(seasons: list[int]) -> pd.DataFrame:
    """
    Download SportsDataverse team box scores for `seasons`.
    Skips seasons not yet uploaded (e.g. an early-season future year) rather than
    crashing the entire pipeline; raises RuntimeError only if zero seasons load.
    """
    session = _build_http_session()
    has_parquet = _has_parquet_engine()
    asset_maps: dict[tuple[str, str], dict[str, str]] = {}

    frames: list[pd.DataFrame] = []
    errors: dict[int, str] = {}

    for s in sorted({int(x) for x in seasons}):
        df_s, err_msg = _download_single_season_box(
            session=session,
            season=s,
            has_parquet=has_parquet,
            asset_maps=asset_maps,
        )
        if df_s is not None and not df_s.empty:
            frames.append(df_s)
        else:
            errors[s] = err_msg

    if not frames:
        detail = "; ".join(f"{s}: {msg}" for s, msg in errors.items())
        raise RuntimeError(
            f"Unable to download SportsDataverse team box scores for {seasons}. "
            f"Parquet engine available={has_parquet}. Details: {detail}"
        )

    combined = pd.concat(frames, ignore_index=True)
    return _ensure_writable_df(combined)


# ---------------------------------------------------------------------------
# Feature Engineering: 3PT-Luck-Adjusted Four Factors & Causal Efficiency
# ---------------------------------------------------------------------------
def compute_days_rest(last_game_date, game_date) -> int:
    if last_game_date is None or game_date is None or pd.isna(last_game_date) or pd.isna(game_date):
        return 4
    try:
        d1 = pd.to_datetime(last_game_date).date()
        d2 = pd.to_datetime(game_date).date()
        return int(np.clip((d2 - d1).days, 0, 14))
    except Exception:
        return 4


def _pick_col(df: pd.DataFrame, candidates: tuple[str, ...], default=np.nan) -> pd.Series:
    for c in candidates:
        if c in df.columns:
            return df[c]
    return pd.Series(default, index=df.index)


def engineer_team_rolling_features(
    raw: pd.DataFrame, ewm_span: int = 10, prior_weight: float = 4.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build strictly causal, exponentially weighted, 3PT-luck-adjusted Four Factors
    and opponent-adjusted offensive/defensive efficiency ratings.
    Returns (team_games_df, latest_team_stats_df).
    """
    df = _ensure_writable_df(raw)

    tdf = pd.DataFrame(index=df.index)
    tdf["season"] = pd.to_numeric(_pick_col(df, ("season",)), errors="coerce").astype("Int64")
    tdf["game_id"] = (
        _pick_col(df, ("game_id", "id"))
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
    )
    tdf["team_id"] = pd.to_numeric(_pick_col(df, ("team_id",)), errors="coerce").astype("Int64")

    raw_date = _pick_col(df, ("game_date", "game_date_time", "date"))
    tdf["game_date"] = pd.to_datetime(raw_date, errors="coerce").dt.tz_localize(None)

    name_series = _pick_col(
        df,
        (
            "team_short_display_name",
            "team_display_name",
            "team_location",
            "team_name",
        ),
        default="Unknown",
    )
    tdf["team_name"] = name_series.fillna("Unknown").astype(str).str.strip()

    ha_series = _pick_col(df, ("team_home_away", "home_away"), default="").astype(str).str.lower().str.strip()
    tdf["is_home"] = ha_series == "home"

    if "neutral_site" in df.columns:
        tdf["neutral_site"] = _to_bool_series(df["neutral_site"])
    else:
        tdf["neutral_site"] = False

    tdf["pts"] = pd.to_numeric(_pick_col(df, ("team_score", "points", "score")), errors="coerce")
    tdf["fgm"] = pd.to_numeric(_pick_col(df, ("field_goals_made", "fgm")), errors="coerce").fillna(0.0)
    tdf["fga"] = pd.to_numeric(_pick_col(df, ("field_goals_attempted", "fga")), errors="coerce").fillna(0.0)
    tdf["tpm"] = pd.to_numeric(
        _pick_col(df, ("three_point_field_goals_made", "fg3m", "tpm")), errors="coerce"
    ).fillna(0.0)
    tdf["tpa"] = pd.to_numeric(
        _pick_col(df, ("three_point_field_goals_attempted", "fg3a", "tpa")), errors="coerce"
    ).fillna(0.0)
    tdf["ftm"] = pd.to_numeric(_pick_col(df, ("free_throws_made", "ftm")), errors="coerce").fillna(0.0)
    tdf["fta"] = pd.to_numeric(_pick_col(df, ("free_throws_attempted", "fta")), errors="coerce").fillna(0.0)
    tdf["oreb"] = pd.to_numeric(_pick_col(df, ("offensive_rebounds", "oreb")), errors="coerce").fillna(0.0)
    tdf["dreb"] = pd.to_numeric(_pick_col(df, ("defensive_rebounds", "dreb")), errors="coerce").fillna(0.0)
    tdf["tov"] = pd.to_numeric(
        _pick_col(df, ("turnovers", "total_turnovers", "tov")), errors="coerce"
    ).fillna(0.0)

    tdf = tdf.dropna(subset=["season", "game_id", "team_id", "game_date", "pts"]).copy()
    tdf["season"] = tdf["season"].astype(int)
    tdf["team_id"] = tdf["team_id"].astype(int)
    tdf = tdf.drop_duplicates(subset=["season", "game_id", "team_id"], keep="last")

    # Pair each team row with its opponent in the same game
    opp_cols = [
        "season",
        "game_id",
        "team_id",
        "pts",
        "fgm",
        "fga",
        "tpm",
        "tpa",
        "ftm",
        "fta",
        "oreb",
        "dreb",
        "tov",
    ]
    opp_df = tdf[opp_cols].rename(
        columns={
            "team_id": "opp_id",
            "pts": "opp_pts",
            "fgm": "opp_fgm",
            "fga": "opp_fga",
            "tpm": "opp_tpm",
            "tpa": "opp_tpa",
            "ftm": "opp_ftm",
            "fta": "opp_fta",
            "oreb": "opp_oreb",
            "dreb": "opp_dreb",
            "tov": "opp_tov",
        }
    )

    paired = tdf.merge(opp_df, on=["season", "game_id"], how="inner")
    paired = paired[paired["team_id"] != paired["opp_id"]].copy()
    paired = paired.drop_duplicates(subset=["season", "game_id", "team_id"], keep="first")

    # Oliver possessions & single-game Four Factors
    team_poss = paired["fga"] - paired["oreb"] + paired["tov"] + 0.44 * paired["fta"]
    opp_poss = paired["opp_fga"] - paired["opp_oreb"] + paired["opp_tov"] + 0.44 * paired["opp_fta"]
    paired["poss"] = np.clip(0.5 * (team_poss + opp_poss), 45.0, 110.0)

    paired["raw_off_eff"] = 100.0 * paired["pts"] / paired["poss"]
    paired["raw_def_eff"] = 100.0 * paired["opp_pts"] / paired["poss"]

    two_m = np.maximum(paired["fgm"] - paired["tpm"], 0.0)
    two_a = np.maximum(paired["fga"] - paired["tpa"], 1.0)
    paired["two_pt_pct"] = np.clip(two_m / two_a, 0.25, 0.80)
    paired["three_pt_pct"] = (paired["tpm"] + THREE_PT_PRIOR_ATT * LEAGUE_AVG_3PT) / (
        paired["tpa"] + THREE_PT_PRIOR_ATT
    )
    paired["three_pa_rate"] = np.clip(paired["tpa"] / np.maximum(paired["fga"], 1.0), 0.10, 0.70)
    paired["ft_pct"] = (paired["ftm"] + FT_PRIOR_ATT * LEAGUE_AVG_FT) / (
        paired["fta"] + FT_PRIOR_ATT
    )
    paired["tov_rate"] = np.clip(paired["tov"] / paired["poss"], 0.05, 0.40)
    paired["oreb_rate"] = np.clip(
        paired["oreb"] / np.maximum(paired["oreb"] + paired["opp_dreb"], 1.0), 0.05, 0.60
    )
    paired["ft_rate"] = np.clip(paired["fta"] / np.maximum(paired["fga"], 1.0), 0.05, 0.80)

    opp_two_m = np.maximum(paired["opp_fgm"] - paired["opp_tpm"], 0.0)
    opp_two_a = np.maximum(paired["opp_fga"] - paired["opp_tpa"], 1.0)
    paired["opp_two_pt_pct"] = np.clip(opp_two_m / opp_two_a, 0.25, 0.80)
    paired["opp_three_pt_pct"] = (paired["opp_tpm"] + THREE_PT_PRIOR_ATT * LEAGUE_AVG_3PT) / (
        paired["opp_tpa"] + THREE_PT_PRIOR_ATT
    )
    paired["opp_tov_rate"] = np.clip(paired["opp_tov"] / paired["poss"], 0.05, 0.40)
    paired["opp_oreb_rate"] = np.clip(
        paired["opp_oreb"] / np.maximum(paired["opp_oreb"] + paired["dreb"], 1.0), 0.05, 0.60
    )

    paired = paired.sort_values(["season", "team_id", "game_date", "game_id"]).reset_index(drop=True)
    grp = paired.groupby(["season", "team_id"], sort=False)

    paired["games_played"] = grp.cumcount()
    paired["prev_game_date"] = grp["game_date"].shift(1)

    roll_map = {
        "two_pt_pct": ("roll_two_pt_pct", 0.500),
        "three_pt_pct": ("roll_three_pt_pct", LEAGUE_AVG_3PT),
        "three_pa_rate": ("roll_three_pa_rate", 0.375),
        "ft_pct": ("roll_ft_pct", LEAGUE_AVG_FT),
        "tov_rate": ("roll_tov_rate", 0.175),
        "oreb_rate": ("roll_oreb_rate", 0.285),
        "ft_rate": ("roll_ft_rate", 0.310),
        "opp_two_pt_pct": ("roll_opp_two_pt_pct", 0.500),
        "opp_three_pt_pct": ("roll_opp_three_pt_pct", LEAGUE_AVG_3PT),
        "opp_tov_rate": ("roll_opp_tov_rate", 0.175),
        "opp_oreb_rate": ("roll_opp_oreb_rate", 0.285),
        "poss": ("roll_poss", 68.0),
    }

    post_roll_cols: dict[str, pd.Series] = {}
    for src_col, (dst_col, default_val) in roll_map.items():
        ewm_post = grp[src_col].transform(lambda s: s.ewm(span=ewm_span, adjust=False).mean())
        post_roll_cols[dst_col] = ewm_post
        paired[dst_col] = ewm_post.groupby([paired["season"], paired["team_id"]]).shift(1).fillna(default_val)

    # Strictly causal opponent-adjusted efficiency with preseason prior decay
    prior_off_by_team_season: dict[tuple[int, int], float] = {}
    prior_def_by_team_season: dict[tuple[int, int], float] = {}

    seasons_sorted = sorted(paired["season"].unique())
    season_frames: list[pd.DataFrame] = []

    for s in seasons_sorted:
        sdf = paired[paired["season"] == s].copy()
        sdf["prior_off"] = [
            prior_off_by_team_season.get((s, int(tid)), LEAGUE_AVG_EFF) for tid in sdf["team_id"]
        ]
        sdf["prior_def"] = [
            prior_def_by_team_season.get((s, int(tid)), LEAGUE_AVG_EFF) for tid in sdf["team_id"]
        ]

        # Initialize pre-game ratings from regressed prior-season ratings
        sdf["adj_off_eff"] = sdf["prior_off"]
        sdf["adj_def_eff"] = sdf["prior_def"]

        w_curr = sdf["games_played"] / (sdf["games_played"] + max(float(prior_weight), 0.0) + 1e-9)
        if prior_weight == 0:
            w_curr = np.where(sdf["games_played"] > 0, 1.0, 0.0)

        for _ in range(3):
            opp_ratings = sdf[["game_id", "team_id", "adj_off_eff", "adj_def_eff"]].rename(
                columns={
                    "team_id": "opp_id",
                    "adj_off_eff": "opp_pre_off",
                    "adj_def_eff": "opp_pre_def",
                }
            )
            tmp = sdf[["game_id", "team_id", "raw_off_eff", "raw_def_eff"]].merge(
                opp_ratings, on=["game_id", "team_id"], how="left"
            )
            # Note: merge on (game_id, opp_id)
            tmp = sdf[["game_id", "team_id", "opp_id", "raw_off_eff", "raw_def_eff"]].merge(
                opp_ratings, on=["game_id", "opp_id"], how="left"
            )
            adj_off_game = tmp["raw_off_eff"] - (
                tmp["opp_pre_def"].fillna(LEAGUE_AVG_EFF) - LEAGUE_AVG_EFF
            )
            adj_def_game = tmp["raw_def_eff"] - (
                tmp["opp_pre_off"].fillna(LEAGUE_AVG_EFF) - LEAGUE_AVG_EFF
            )

            sdf["_adj_off_game"] = adj_off_game.to_numpy()
            sdf["_adj_def_game"] = adj_def_game.to_numpy()

            s_grp = sdf.groupby("team_id", sort=False)
            post_off = s_grp["_adj_off_game"].transform(
                lambda x: x.ewm(span=ewm_span, adjust=False).mean()
            )
            post_def = s_grp["_adj_def_game"].transform(
                lambda x: x.ewm(span=ewm_span, adjust=False).mean()
            )
            pre_off = post_off.groupby(sdf["team_id"]).shift(1).fillna(sdf["prior_off"])
            pre_def = post_def.groupby(sdf["team_id"]).shift(1).fillna(sdf["prior_def"])

            sdf["adj_off_eff"] = w_curr * pre_off + (1.0 - w_curr) * sdf["prior_off"]
            sdf["adj_def_eff"] = w_curr * pre_def + (1.0 - w_curr) * sdf["prior_def"]
            sdf["_post_off_eff"] = post_off
            sdf["_post_def_eff"] = post_def

        sdf["adj_net_eff"] = sdf["adj_off_eff"] - sdf["adj_def_eff"]

        # Store regressed end-of-season ratings as priors for season s + 1
        end_rows = sdf.groupby("team_id", as_index=False).last()
        for _, er in end_rows.iterrows():
            tid = int(er["team_id"])
            gp_end = float(er["games_played"] + 1)
            w_end = gp_end / (gp_end + max(float(prior_weight), 0.0) + 1e-9)
            final_off = w_end * float(er["_post_off_eff"]) + (1.0 - w_end) * float(er["prior_off"])
            final_def = w_end * float(er["_post_def_eff"]) + (1.0 - w_end) * float(er["prior_def"])
            # 35% offseason mean reversion
            prior_off_by_team_season[(s + 1, tid)] = 0.65 * final_off + 0.35 * LEAGUE_AVG_EFF
            prior_def_by_team_season[(s + 1, tid)] = 0.65 * final_def + 0.35 * LEAGUE_AVG_EFF

        season_frames.append(sdf)

    rolled = pd.concat(season_frames, ignore_index=True)

    # Build post-game latest_stats per (season, team_id) for live slate & simulator
    for dst_col, post_series in post_roll_cols.items():
        rolled[f"_post_{dst_col}"] = post_series.to_numpy()

    latest_grp = rolled.sort_values(["season", "team_id", "game_date", "game_id"]).groupby(
        ["season", "team_id"], as_index=False
    ).last()

    latest_stats = pd.DataFrame(
        {
            "season": latest_grp["season"].astype(int),
            "team_id": latest_grp["team_id"].astype(int),
            "team_name": latest_grp["team_name"],
            "last_game_date": latest_grp["game_date"],
            "games_played": latest_grp["games_played"].astype(int) + 1,
        }
    )

    gp_tot = latest_stats["games_played"].astype(float)
    w_tot = gp_tot / (gp_tot + max(float(prior_weight), 0.0) + 1e-9)
    if prior_weight == 0:
        w_tot = 1.0

    latest_stats["adj_off_eff"] = (
        w_tot * latest_grp["_post_off_eff"] + (1.0 - w_tot) * latest_grp["prior_off"]
    )
    latest_stats["adj_def_eff"] = (
        w_tot * latest_grp["_post_def_eff"] + (1.0 - w_tot) * latest_grp["prior_def"]
    )
    latest_stats["adj_net_eff"] = latest_stats["adj_off_eff"] - latest_stats["adj_def_eff"]

    for _, (dst_col, _) in roll_map.items():
        latest_stats[dst_col] = latest_grp[f"_post_{dst_col}"]

    drop_tmp = [c for c in rolled.columns if c.startswith("_post_") or c.startswith("_adj_")]
    rolled = rolled.drop(columns=drop_tmp, errors="ignore")

    return _ensure_writable_df(rolled), _ensure_writable_df(latest_stats)


def build_matchups_with_elo(
    rolled: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[int, float]]:
    """
    Construct one row per historical game (home vs. away) with strictly causal Elo
    ratings and matchup differential features.
    Returns (games_df, current_elos_by_team_id).
    """
    df = _ensure_writable_df(rolled)
    home_df = df[df["is_home"]].copy()
    away_df = df[~df["is_home"]].copy()

    # Fallback if a neutral-site game had neither team tagged as "home"
    matched_ids = set(home_df["game_id"]) & set(away_df["game_id"])
    unmatched = df[~df["game_id"].isin(matched_ids)].sort_values(["game_id", "team_id"])
    if not unmatched.empty:
        first_side = unmatched.groupby("game_id", as_index=False).first()
        second_side = unmatched.groupby("game_id", as_index=False).last()
        second_side = second_side[second_side["team_id"] != first_side["team_id"]]
        home_df = pd.concat([home_df, first_side], ignore_index=True)
        away_df = pd.concat([away_df, second_side], ignore_index=True)

    home_df = home_df.drop_duplicates(subset=["season", "game_id"], keep="first")
    away_df = away_df.drop_duplicates(subset=["season", "game_id"], keep="first")

    m = home_df.merge(
        away_df,
        on=["season", "game_id"],
        suffixes=("_home", "_away"),
        how="inner",
    )
    m = m[m["team_id_home"] != m["team_id_away"]].copy()
    m = m.sort_values(["season", "game_date_home", "game_id"]).reset_index(drop=True)

    # Sequential causal Elo updates across seasons
    elos: dict[int, float] = {}
    last_season_seen: int | None = None
    elo_home_pre = np.empty(len(m), dtype=float)
    elo_away_pre = np.empty(len(m), dtype=float)

    h_ids = m["team_id_home"].astype(int).to_numpy()
    a_ids = m["team_id_away"].astype(int).to_numpy()
    seasons_arr = m["season"].astype(int).to_numpy()
    neutral_arr = m["neutral_site_home"].astype(bool).to_numpy()
    margins_arr = (m["pts_home"] - m["pts_away"]).astype(float).to_numpy()

    for i in range(len(m)):
        s = int(seasons_arr[i])
        if last_season_seen is not None and s != last_season_seen:
            elos = {tid: 0.75 * val + 0.25 * 1500.0 for tid, val in elos.items()}
        last_season_seen = s

        hid = int(h_ids[i])
        aid = int(a_ids[i])
        eh = elos.get(hid, 1500.0)
        ea = elos.get(aid, 1500.0)
        elo_home_pre[i] = eh
        elo_away_pre[i] = ea

        hca_elo = 0.0 if neutral_arr[i] else 95.0
        exp_h = 1.0 / (1.0 + 10.0 ** ((ea - (eh + hca_elo)) / 400.0))
        actual_h = 1.0 if margins_arr[i] > 0 else (0.5 if margins_arr[i] == 0 else 0.0)
        mov_mult = np.log(abs(margins_arr[i]) + 1.0) * (2.2 / ((abs(eh - ea) * 0.001) + 2.2))
        delta = 20.0 * mov_mult * (actual_h - exp_h)

        elos[hid] = eh + delta
        elos[aid] = ea - delta

    h_rest = np.array(
        [
            compute_days_rest(lg, gd)
            for lg, gd in zip(m["prev_game_date_home"], m["game_date_home"])
        ],
        dtype=float,
    )
    a_rest = np.array(
        [
            compute_days_rest(lg, gd)
            for lg, gd in zip(m["prev_game_date_away"], m["game_date_away"])
        ],
        dtype=float,
    )

    games = pd.DataFrame(
        {
            "season": m["season"].astype(int),
            "game_id": m["game_id"].astype(str),
            "game_date": m["game_date_home"],
            "home_id": h_ids,
            "away_id": a_ids,
            "home_name": m["team_name_home"],
            "away_name": m["team_name_away"],
            "neutral_site": neutral_arr,
            "games_played_home": m["games_played_home"].astype(int),
            "games_played_away": m["games_played_away"].astype(int),
            "raw_point_margin": margins_arr,
            "point_margin": np.clip(margins_arr, -38.0, 38.0),
            "home_win": (margins_arr > 0).astype(int),
            "net_eff_diff": m["adj_net_eff_home"] - m["adj_net_eff_away"],
            "off_vs_def_home": m["adj_off_eff_home"] - m["adj_def_eff_away"],
            "off_vs_def_away": m["adj_off_eff_away"] - m["adj_def_eff_home"],
            "elo_diff": elo_home_pre - elo_away_pre,
            "two_pt_diff": m["roll_two_pt_pct_home"] - m["roll_two_pt_pct_away"],
            "three_pt_diff": m["roll_three_pt_pct_home"] - m["roll_three_pt_pct_away"],
            "three_pa_rate_diff": m["roll_three_pa_rate_home"] - m["roll_three_pa_rate_away"],
            "ft_pct_diff": m["roll_ft_pct_home"] - m["roll_ft_pct_away"],
            "tov_rate_diff": m["roll_tov_rate_home"] - m["roll_tov_rate_away"],
            "oreb_rate_diff": m["roll_oreb_rate_home"] - m["roll_oreb_rate_away"],
            "ft_rate_diff": m["roll_ft_rate_home"] - m["roll_ft_rate_away"],
            "opp_two_pt_diff": m["roll_opp_two_pt_pct_home"] - m["roll_opp_two_pt_pct_away"],
            "opp_three_pt_diff": m["roll_opp_three_pt_pct_home"] - m["roll_opp_three_pt_pct_away"],
            "opp_tov_rate_diff": m["roll_opp_tov_rate_home"] - m["roll_opp_tov_rate_away"],
            "opp_oreb_rate_diff": m["roll_opp_oreb_rate_home"] - m["roll_opp_oreb_rate_away"],
            "tempo_avg": 0.5 * (m["roll_poss_home"] + m["roll_poss_away"]),
            "rest_diff": np.clip(h_rest, 0, 10) - np.clip(a_rest, 0, 10),
            "home_court": np.where(neutral_arr, 0.0, 1.0),
        }
    )

    return _ensure_writable_df(games), elos


def build_feature_row(
    h_row: pd.Series,
    a_row: pd.Series,
    neutral_site: bool = False,
    game_date=None,
) -> dict[str, float]:
    h_rest = compute_days_rest(h_row.get("last_game_date"), game_date)
    a_rest = compute_days_rest(a_row.get("last_game_date"), game_date)

    return {
        "net_eff_diff": float(h_row["adj_net_eff"] - a_row["adj_net_eff"]),
        "off_vs_def_home": float(h_row["adj_off_eff"] - a_row["adj_def_eff"]),
        "off_vs_def_away": float(a_row["adj_off_eff"] - h_row["adj_def_eff"]),
        "elo_diff": float(h_row.get("elo", 1500.0) - a_row.get("elo", 1500.0)),
        "two_pt_diff": float(h_row["roll_two_pt_pct"] - a_row["roll_two_pt_pct"]),
        "three_pt_diff": float(h_row["roll_three_pt_pct"] - a_row["roll_three_pt_pct"]),
        "three_pa_rate_diff": float(h_row["roll_three_pa_rate"] - a_row["roll_three_pa_rate"]),
        "ft_pct_diff": float(
            h_row.get("roll_ft_pct", LEAGUE_AVG_FT) - a_row.get("roll_ft_pct", LEAGUE_AVG_FT)
        ),
        "tov_rate_diff": float(h_row["roll_tov_rate"] - a_row["roll_tov_rate"]),
        "oreb_rate_diff": float(h_row["roll_oreb_rate"] - a_row["roll_oreb_rate"]),
        "ft_rate_diff": float(h_row["roll_ft_rate"] - a_row["roll_ft_rate"]),
        "opp_two_pt_diff": float(h_row["roll_opp_two_pt_pct"] - a_row["roll_opp_two_pt_pct"]),
        "opp_three_pt_diff": float(
            h_row["roll_opp_three_pt_pct"] - a_row["roll_opp_three_pt_pct"]
        ),
        "opp_tov_rate_diff": float(h_row["roll_opp_tov_rate"] - a_row["roll_opp_tov_rate"]),
        "opp_oreb_rate_diff": float(h_row["roll_opp_oreb_rate"] - a_row["roll_opp_oreb_rate"]),
        "tempo_avg": float(0.5 * (h_row["roll_poss"] + a_row["roll_poss"])),
        "rest_diff": float(np.clip(h_rest, 0, 10) - np.clip(a_rest, 0, 10)),
        "home_court": 0.0 if neutral_site else 1.0,
    }


# ---------------------------------------------------------------------------
# Sample Weighting, Margin Calibration & Market-Prior Residual Models
# ---------------------------------------------------------------------------
def compute_sample_weights(df: pd.DataFrame) -> np.ndarray:
    if df.empty or "season" not in df.columns:
        return np.ones(len(df), dtype=float)
    max_s = float(df["season"].max())
    age = np.maximum(max_s - df["season"].astype(float).to_numpy(), 0.0)
    return np.power(0.85, age)


class CalibratedMarginModel:
    """
    RidgeCV margin regressor with out-of-fold slope & cubic tail debiasing so
    large favorites are not compressed toward zero by L2 regularization.
    """

    def __init__(self, pipe: Pipeline, feature_cols: list[str], scale_factor: float = 1.0, tail_gamma: float = 0.0):
        self.pipe = pipe
        self.feature_names_in_ = np.array(feature_cols)
        self.alpha_ = float(pipe.named_steps["ridge"].alpha_)
        self.scale_factor = float(scale_factor)
        self.tail_gamma = float(tail_gamma)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_ordered = X[list(self.feature_names_in_)]
        raw = self.pipe.predict(X_ordered)
        return self.scale_factor * raw + self.tail_gamma * np.power(raw, 3)


def fit_calibrated_margin_model(
    train: pd.DataFrame, feat_cols: list[str], alphas=None
) -> CalibratedMarginModel:
    if alphas is None:
        alphas = np.logspace(0.5, 3.0, 25)

    X = train[feat_cols].copy()
    y = train["point_margin"].astype(float).to_numpy()
    y_raw_target = (
        train["raw_point_margin"].astype(float).to_numpy()
        if "raw_point_margin" in train.columns
        else y
    )
    w = compute_sample_weights(train)

    pipe = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=alphas))])
    pipe.fit(X, y, ridge__sample_weight=w)

    # Out-of-fold slope & tail calibration
    scale_factor = 1.04
    tail_gamma = 0.0
    if len(train) >= 200:
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        oof_raw = np.zeros(len(train), dtype=float)
        best_alpha = float(pipe.named_steps["ridge"].alpha_)
        for tr_idx, va_idx in kf.split(X):
            fold_pipe = Pipeline(
                [("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=[best_alpha]))]
            )
            fold_pipe.fit(X.iloc[tr_idx], y[tr_idx], ridge__sample_weight=w[tr_idx])
            oof_raw[va_idx] = fold_pipe.predict(X.iloc[va_idx])

        design = np.column_stack([oof_raw, np.power(oof_raw, 3)])
        sw = np.sqrt(w)
        coef, _, _, _ = np.linalg.lstsq(design * sw[:, None], y_raw_target * sw, rcond=None)
        scale_factor = float(np.clip(coef[0], 1.0, 1.35))
        tail_gamma = float(np.clip(coef[1], 0.0, 0.00045))

    return CalibratedMarginModel(
        pipe=pipe,
        feature_cols=feat_cols,
        scale_factor=scale_factor,
        tail_gamma=tail_gamma,
    )


def archive_closing_spreads(snapshot: dict[str, dict], archive_path: Path) -> None:
    if not snapshot:
        return
    rows = []
    for gid, info in snapshot.items():
        hp = info.get("close_home_point")
        if hp is None:
            hp = info.get("home_point")
        if hp is None:
            continue
        try:
            rows.append(
                {
                    "game_id": str(gid).replace(".0", "").strip(),
                    "home_point": float(hp),
                    "open_home_point": float(info["open_home_point"])
                    if info.get("open_home_point") is not None
                    else float(hp),
                    "provider": str(info.get("provider", "ESPN")),
                }
            )
        except (TypeError, ValueError):
            continue

    if not rows:
        return

    new_df = pd.DataFrame(rows)
    if archive_path.exists():
        try:
            old_df = pd.read_csv(archive_path, dtype={"game_id": str})
            combined = pd.concat([old_df, new_df], ignore_index=True)
        except Exception:
            combined = new_df
    else:
        combined = new_df

    combined["game_id"] = combined["game_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    combined = combined.drop_duplicates(subset=["game_id"], keep="last").reset_index(drop=True)
    try:
        combined.to_csv(archive_path, index=False)
    except Exception:
        pass


def load_closing_spreads_archive(archive_path: Path) -> pd.DataFrame:
    if not archive_path.exists():
        return pd.DataFrame(columns=["game_id", "home_point", "open_home_point", "provider"])
    try:
        df = pd.read_csv(archive_path, dtype={"game_id": str})
        df["game_id"] = df["game_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
        df["home_point"] = pd.to_numeric(df["home_point"], errors="coerce")
        return df.dropna(subset=["game_id", "home_point"]).drop_duplicates(
            subset=["game_id"], keep="last"
        )
    except Exception:
        return pd.DataFrame(columns=["game_id", "home_point", "open_home_point", "provider"])


def train_residual_model(
    train_df: pd.DataFrame,
    spreads_archive: pd.DataFrame,
    feature_cols: list[str],
    min_samples: int = 150,
) -> dict | None:
    """
    Train a zero-centered RidgeCV residual model predicting (Actual Margin - Market Spread)
    once at least `min_samples` closing lines are archived.
    """
    if spreads_archive.empty or train_df.empty:
        return None

    df = train_df.copy()
    df["game_id"] = df["game_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    merged = df.merge(spreads_archive[["game_id", "home_point"]], on="game_id", how="inner")
    if len(merged) < min_samples:
        return None

    vegas_home_margin = -merged["home_point"].astype(float)
    actual_margin = (
        merged["raw_point_margin"].astype(float)
        if "raw_point_margin" in merged.columns
        else merged["point_margin"].astype(float)
    )
    residual_target = actual_margin - vegas_home_margin

    X = merged[feature_cols].copy()
    pipe = Pipeline(
        [("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=np.logspace(1.0, 4.0, 25)))]
    )
    pipe.fit(X, residual_target)

    return {
        "pipe": pipe,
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
    Anchor box-score projection to ESPN's spread (which prices injuries/lineups),
    using Residual RidgeCV when available or a de-biased market-prior blend.
    """
    vegas_home_margin = -float(home_point)

    if residual_bundle is not None and "pipe" in residual_bundle:
        cols = residual_bundle["feature_cols"]
        X_row = pd.DataFrame([{c: feat_dict.get(c, 0.0) for c in cols}])[cols]
        pred_resid = float(np.clip(residual_bundle["pipe"].predict(X_row)[0], -4.5, 4.5))
        return vegas_home_margin + pred_resid, f"Market + Residual Ridge ({residual_bundle['n_samples']}g)"

    # De-biased blend: preserve 72% market prior + 28% box-score projection without compressing big spreads
    blended = 0.72 * vegas_home_margin + 0.28 * float(raw_margin_pred)
    return float(blended), "Market Prior Blend"
