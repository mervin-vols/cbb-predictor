from __future__ import annotations

import io
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from urllib3.util.retry import Retry

SDV_MBB_REPOS = [
    "sportsdataverse/sportsdataverse-mbb-data",
    "sportsdataverse/hoopR-mbb-data",
]

LEAGUE_AVG_EFF = 103.5
LEAGUE_AVG_POSS = 68.5
LEAGUE_AVG_2PT = 0.500
LEAGUE_AVG_3PT = 0.338
LEAGUE_AVG_3PA_RATE = 0.375
LEAGUE_AVG_FT = 0.715
LEAGUE_AVG_TOV = 0.178
LEAGUE_AVG_OREB = 0.285
LEAGUE_AVG_FTR = 0.310

FEATURES = [
    "adj_net_diff",
    "adj_off_diff",
    "adj_def_diff",
    "expected_margin_raw",
    "elo_diff",
    "is_home_court",
    "rest_diff",
    "two_pt_edge_home",
    "two_pt_edge_away",
    "three_pt_diff",
    "three_pa_rate_diff",
    "ft_pct_diff",
    "tov_edge_home",
    "tov_edge_away",
    "oreb_edge_home",
    "oreb_edge_away",
    "ftr_diff",
    "expected_tempo",
]

RESIDUAL_FEATURES = [
    "expected_tempo",
    "oreb_edge_home",
    "oreb_edge_away",
    "tov_edge_home",
    "tov_edge_away",
    "three_pa_rate_diff",
    "rest_diff",
    "elo_vs_eff_gap",
    "abs_vegas_spread",
    "vegas_home_margin",
]


# ---------------------------------------------------------------------------
# HTTP & DataFrame Utilities
# ---------------------------------------------------------------------------
def _build_http_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.6,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _ensure_writable_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if isinstance(out[col].dtype, pd.ArrowDtype):
            out[col] = out[col].to_numpy()
    return out


def _to_bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "t", "yes"])


def _has_parquet_engine() -> bool:
    try:
        import pyarrow  # noqa: F401

        return True
    except ImportError:
        try:
            import fastparquet  # noqa: F401

            return True
        except ImportError:
            return False


def _fetch_release_asset_map(
    session: requests.Session, repo: str, tag: str
) -> dict[str, str]:
    url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    try:
        resp = session.get(url, timeout=15)
        if resp.status_code != 200:
            return {}
        assets = resp.json().get("assets", [])
        return {a["name"]: a["browser_download_url"] for a in assets if "name" in a}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Closing Spreads Archive Helpers
# ---------------------------------------------------------------------------
def archive_closing_spreads(snapshot: dict[str, dict], archive_path: Path) -> None:
    """Persist captured ESPN pre-game/closing spreads to CSV for residual training."""
    if not snapshot:
        return
    rows = []
    for gid, info in snapshot.items():
        if not isinstance(info, dict):
            continue
        hp = info.get("close_home_point")
        if hp is None:
            hp = info.get("home_point")
        if hp is not None:
            try:
                rows.append(
                    {
                        "game_id": str(gid).replace(".0", "").strip(),
                        "home_point": float(hp),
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
            old_df["game_id"] = old_df["game_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
            old_df["home_point"] = pd.to_numeric(old_df["home_point"], errors="coerce")
            combined = pd.concat([old_df[["game_id", "home_point"]], new_df], ignore_index=True)
        except Exception:
            combined = new_df
    else:
        combined = new_df

    combined = combined.dropna(subset=["game_id", "home_point"]).drop_duplicates(
        subset=["game_id"], keep="last"
    )
    try:
        combined.to_csv(archive_path, index=False)
    except Exception:
        pass


def load_closing_spreads_archive(archive_path: Path) -> pd.DataFrame:
    if not archive_path.exists():
        return pd.DataFrame(columns=["game_id", "home_point"])
    try:
        df = pd.read_csv(archive_path, dtype={"game_id": str})
        df["game_id"] = df["game_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
        df["home_point"] = pd.to_numeric(df["home_point"], errors="coerce")
        return df.dropna(subset=["game_id", "home_point"]).drop_duplicates(
            subset=["game_id"], keep="last"
        )
    except Exception:
        return pd.DataFrame(columns=["game_id", "home_point"])


# ---------------------------------------------------------------------------
# SportsDataverse Season Box-Score Loader
# ---------------------------------------------------------------------------
def _download_single_season_box(session: requests.Session, season: int) -> pd.DataFrame:
    tag = "espn_mens_college_basketball_team_boxscores"
    prefixes = ["team_box", "mbb_team_box"]
    extensions = [".parquet", ".csv.gz"] if _has_parquet_engine() else [".csv.gz"]

    candidate_urls: list[tuple[str, str]] = []
    for repo in SDV_MBB_REPOS:
        amap = _fetch_release_asset_map(session, repo, tag)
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
            resp = session.get(url, timeout=45)
            resp.raise_for_status()
            if ext == ".parquet":
                df = pd.read_parquet(io.BytesIO(resp.content))
            else:
                df = pd.read_csv(io.BytesIO(resp.content), compression="gzip", low_memory=False)
            if df is not None and not df.empty:
                df["season"] = season
                return _ensure_writable_df(df)
        except Exception:
            continue

    return pd.DataFrame()


def load_seasons(seasons: list[int]) -> pd.DataFrame:
    """Download and normalize D1 team box-score rows across requested seasons."""
    session = _build_http_session()
    frames = []
    for s in seasons:
        df_s = _download_single_season_box(session, int(s))
        if not df_s.empty:
            frames.append(df_s)

    if not frames:
        raise RuntimeError(f"Unable to download SportsDataverse team box scores for {seasons}.")

    raw = pd.concat(frames, ignore_index=True)
    raw = _ensure_writable_df(raw)

    col_aliases = {
        "team_name": ["team_short_display_name", "team_display_name", "team_location", "team_name"],
        "pts": ["team_score", "points", "pts"],
        "opp_pts": ["opponent_team_score", "opponent_score", "opp_pts"],
        "fgm": ["field_goals_made", "fgm"],
        "fga": ["field_goals_attempted", "fga"],
        "tpm": ["three_point_field_goals_made", "three_pt_made", "fg3m", "tpm"],
        "tpa": ["three_point_field_goals_attempted", "three_pt_attempted", "fg3a", "tpa"],
        "ftm": ["free_throws_made", "ftm"],
        "fta": ["free_throws_attempted", "fta"],
        "oreb": ["offensive_rebounds", "oreb"],
        "dreb": ["defensive_rebounds", "dreb"],
        "tov": ["turnovers", "total_turnovers", "tov"],
    }

    for target, candidates in col_aliases.items():
        if target not in raw.columns:
            for c in candidates:
                if c in raw.columns:
                    raw[target] = raw[c]
                    break

    raw["game_id"] = raw["game_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    raw["team_id"] = pd.to_numeric(raw["team_id"], errors="coerce")
    opp_col = "opponent_team_id" if "opponent_team_id" in raw.columns else "opponent_id"
    raw["opponent_team_id"] = pd.to_numeric(raw[opp_col], errors="coerce")

    if "game_date" not in raw.columns and "game_date_time" in raw.columns:
        raw["game_date"] = pd.to_datetime(raw["game_date_time"], errors="coerce").dt.strftime("%Y-%m-%d")
    raw["game_date"] = pd.to_datetime(raw["game_date"], errors="coerce")

    raw["is_home"] = raw["team_home_away"].astype(str).str.lower().eq("home") if "team_home_away" in raw.columns else False
    raw["neutral_site"] = _to_bool_series(raw["neutral_site"]) if "neutral_site" in raw.columns else False

    num_cols = ["pts", "opp_pts", "fgm", "fga", "tpm", "tpa", "ftm", "fta", "oreb", "dreb", "tov"]
    for c in num_cols:
        raw[c] = pd.to_numeric(raw.get(c, 0.0), errors="coerce").fillna(0.0)

    raw = raw.dropna(subset=["game_id", "team_id", "opponent_team_id", "game_date"]).copy()
    raw["team_id"] = raw["team_id"].astype(int)
    raw["opponent_team_id"] = raw["opponent_team_id"].astype(int)

    # Filter out non-D1 opponents using season game counts (>= 12 games in full seasons, >= 4 in live)
    d1_ids_by_season: dict[int, set[int]] = {}
    for s, grp in raw.groupby("season"):
        counts = grp["team_id"].value_counts()
        min_d1_gp = 4 if int(s) == int(raw["season"].max()) else 12
        d1_ids_by_season[int(s)] = set(counts[counts >= min_d1_gp].index.tolist())

    keep_mask = [
        (tid in d1_ids_by_season.get(int(s), set())) and (oid in d1_ids_by_season.get(int(s), set()))
        for s, tid, oid in zip(raw["season"], raw["team_id"], raw["opponent_team_id"])
    ]
    raw = raw[keep_mask].copy()
    raw = raw.drop_duplicates(subset=["season", "game_id", "team_id"], keep="last")
    return raw.sort_values(["season", "game_date", "game_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Opponent-Adjusted Rolling Efficiency & Four Factors (with 3PT Luck Removal)
# ---------------------------------------------------------------------------
def _compute_season_adj_efficiency(
    season_df: pd.DataFrame,
    prior_off_map: dict[int, float],
    prior_def_map: dict[int, float],
    prior_weight: float,
    n_iters: int = 12,
) -> tuple[dict[int, float], dict[int, float]]:
    """
    Iterative opponent-adjusted offensive & defensive efficiency using
    3-point luck-adjusted points so hot/cold shooting streaks do not distort ratings.
    """
    teams = sorted(season_df["team_id"].unique().tolist())
    if not teams:
        return {}, {}

    adj_off = {t: prior_off_map.get(t, LEAGUE_AVG_EFF) for t in teams}
    adj_def = {t: prior_def_map.get(t, LEAGUE_AVG_EFF) for t in teams}

    t_arr = season_df["team_id"].to_numpy()
    o_arr = season_df["opponent_team_id"].to_numpy()
    raw_o_eff = season_df["luck_off_eff"].to_numpy()
    raw_d_eff = season_df["luck_def_eff"].to_numpy()

    for _ in range(n_iters):
        opp_d_vec = np.array([adj_def.get(o, LEAGUE_AVG_EFF) for o in o_arr])
        opp_o_vec = np.array([adj_off.get(o, LEAGUE_AVG_EFF) for o in o_arr])

        # Opponent-adjusted game performance centered around LEAGUE_AVG_EFF
        game_adj_o = raw_o_eff + (LEAGUE_AVG_EFF - opp_d_vec)
        game_adj_d = raw_d_eff + (LEAGUE_AVG_EFF - opp_o_vec)

        df_tmp = pd.DataFrame({"t": t_arr, "ao": game_adj_o, "ad": game_adj_d})
        grp = df_tmp.groupby("t").agg(n=("ao", "count"), mean_ao=("ao", "mean"), mean_ad=("ad", "mean"))

        for t, row in grp.iterrows():
            n = float(row["n"])
            w = n / (n + max(float(prior_weight), 0.1))
            p_o = prior_off_map.get(int(t), LEAGUE_AVG_EFF)
            p_d = prior_def_map.get(int(t), LEAGUE_AVG_EFF)
            adj_off[int(t)] = w * float(row["mean_ao"]) + (1.0 - w) * p_o
            adj_def[int(t)] = w * float(row["mean_ad"]) + (1.0 - w) * p_d

    return adj_off, adj_def


def engineer_team_rolling_features(
    raw: pd.DataFrame,
    ewm_span: int = 10,
    prior_weight: float = 4.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute leak-free pre-game rolling Four Factors, 3PT luck-adjusted efficiencies,
    and end-of-dataset team snapshots for live slate predictions.
    """
    df = raw.copy().sort_values(["season", "game_date", "game_id"]).reset_index(drop=True)

    # Possessions & Four Factors
    df["poss"] = (df["fga"] - df["oreb"] + df["tov"] + 0.475 * df["fta"]).clip(lower=45.0)
    two_pa = (df["fga"] - df["tpa"]).clip(lower=1.0)
    two_pm = (df["fgm"] - df["tpm"]).clip(lower=0.0)
    df["two_pt_pct"] = (two_pm / two_pa).clip(0.25, 0.80)
    df["three_pa_rate"] = (df["tpa"] / df["fga"].clip(lower=1.0)).clip(0.05, 0.75)
    df["tov_rate"] = (df["tov"] / df["poss"]).clip(0.05, 0.40)
    df["ft_rate"] = (df["fta"] / df["fga"].clip(lower=1.0)).clip(0.05, 0.85)

    # Empirical-Bayes regressed 3PT% & FT% per team-season (causal expanding prior)
    df["cum_tpm"] = df.groupby(["season", "team_id"])["tpm"].cumsum() - df["tpm"]
    df["cum_tpa"] = df.groupby(["season", "team_id"])["tpa"].cumsum() - df["tpa"]
    df["reg_three_pt_pct"] = (df["cum_tpm"] + 120.0 * LEAGUE_AVG_3PT) / (df["cum_tpa"] + 120.0)

    df["cum_ftm"] = df.groupby(["season", "team_id"])["ftm"].cumsum() - df["ftm"]
    df["cum_fta"] = df.groupby(["season", "team_id"])["fta"].cumsum() - df["fta"]
    df["reg_ft_pct"] = (df["cum_ftm"] + 80.0 * LEAGUE_AVG_FT) / (df["cum_fta"] + 80.0)

    # 3-Point Luck-Adjusted Points (70% expected 3PT makes + 30% actual points)
    expected_pts_3pt = df["pts"] - 3.0 * df["tpm"] + 3.0 * df["tpa"] * df["reg_three_pt_pct"]
    df["pts_luck_adj"] = 0.70 * expected_pts_3pt + 0.30 * df["pts"]

    # Attach opponent box-score stats for rebounding & defensive Four Factors
    opp_cols = df[
        [
            "season",
            "game_id",
            "team_id",
            "pts_luck_adj",
            "poss",
            "two_pt_pct",
            "reg_three_pt_pct",
            "tov_rate",
            "oreb",
            "dreb",
        ]
    ].rename(
        columns={
            "team_id": "opponent_team_id",
            "pts_luck_adj": "opp_pts_luck_adj",
            "poss": "opp_poss",
            "two_pt_pct": "opp_two_pt_pct",
            "reg_three_pt_pct": "opp_three_pt_pct",
            "tov_rate": "opp_tov_rate",
            "oreb": "opp_oreb",
            "dreb": "opp_dreb",
        }
    )
    df = df.merge(opp_cols, on=["season", "game_id", "opponent_team_id"], how="left")

    df["oreb_rate"] = (df["oreb"] / (df["oreb"] + df["opp_dreb"].fillna(22.0)).clip(lower=1.0)).clip(0.05, 0.65)
    df["opp_oreb_rate"] = (
        df["opp_oreb"].fillna(9.0)
        / (df["opp_oreb"].fillna(9.0) + df["dreb"]).clip(lower=1.0)
    ).clip(0.05, 0.65)

    avg_game_poss = 0.5 * (df["poss"] + df["opp_poss"].fillna(df["poss"]))
    df["luck_off_eff"] = 100.0 * df["pts_luck_adj"] / avg_game_poss
    df["luck_def_eff"] = 100.0 * df["opp_pts_luck_adj"].fillna(df["opp_pts"]) / avg_game_poss

    # Causal rolling EWMA features (shifted by 1 game so every game row sees ONLY prior games)
    roll_specs = {
        "roll_two_pt_pct": ("two_pt_pct", LEAGUE_AVG_2PT),
        "roll_three_pa_rate": ("three_pa_rate", LEAGUE_AVG_3PA_RATE),
        "roll_tov_rate": ("tov_rate", LEAGUE_AVG_TOV),
        "roll_oreb_rate": ("oreb_rate", LEAGUE_AVG_OREB),
        "roll_ft_rate": ("ft_rate", LEAGUE_AVG_FTR),
        "roll_opp_two_pt_pct": ("opp_two_pt_pct", LEAGUE_AVG_2PT),
        "roll_opp_three_pt_pct": ("opp_three_pt_pct", LEAGUE_AVG_3PT),
        "roll_opp_tov_rate": ("opp_tov_rate", LEAGUE_AVG_TOV),
        "roll_opp_oreb_rate": ("opp_oreb_rate", LEAGUE_AVG_OREB),
        "roll_poss": ("poss", LEAGUE_AVG_POSS),
    }

    df["games_played"] = df.groupby(["season", "team_id"]).cumcount()
    df["last_game_date"] = df.groupby(["season", "team_id"])["game_date"].shift(1)
    df["roll_three_pt_pct"] = df["reg_three_pt_pct"]
    df["roll_ft_pct"] = df["reg_ft_pct"]

    for out_col, (src_col, prior_val) in roll_specs.items():
        ewm_shifted = (
            df.groupby(["season", "team_id"])[src_col]
            .transform(lambda s: s.ewm(span=ewm_span, min_periods=1).mean().shift(1))
        )
        gp = df["games_played"].to_numpy()
        blend = gp / (gp + max(float(prior_weight), 1.0))
        df[out_col] = np.where(
            gp == 0,
            prior_val,
            blend * ewm_shifted.fillna(prior_val).to_numpy() + (1.0 - blend) * prior_val,
        )

    # Season-by-season opponent-adjusted efficiency with 45% prior-season carryover
    seasons_sorted = sorted(df["season"].unique().tolist())
    prior_off_map: dict[int, float] = {}
    prior_def_map: dict[int, float] = {}

    df["adj_off_eff"] = LEAGUE_AVG_EFF
    df["adj_def_eff"] = LEAGUE_AVG_EFF

    latest_rows: list[dict] = []

    for s in seasons_sorted:
        s_mask = df["season"] == s
        s_df = df[s_mask].copy()

        # Causal expanding opponent-adjusted efficiency by date within the season
        unique_dates = sorted(s_df["game_date"].unique().tolist())
        curr_off = dict(prior_off_map)
        curr_def = dict(prior_def_map)

        date_off_map: dict[tuple[pd.Timestamp, int], float] = {}
        date_def_map: dict[tuple[pd.Timestamp, int], float] = {}

        for d in unique_dates:
            day_teams = s_df[s_df["game_date"] == d]["team_id"].unique()
            for tid in day_teams:
                date_off_map[(d, int(tid))] = curr_off.get(int(tid), LEAGUE_AVG_EFF)
                date_def_map[(d, int(tid))] = curr_def.get(int(tid), LEAGUE_AVG_EFF)

            thru_df = s_df[s_df["game_date"] <= d]
            curr_off, curr_def = _compute_season_adj_efficiency(
                thru_df, prior_off_map, prior_def_map, prior_weight=prior_weight, n_iters=8
            )

        # Full-season converged ratings for live slate snapshots
        final_off, final_def = _compute_season_adj_efficiency(
            s_df, prior_off_map, prior_def_map, prior_weight=prior_weight, n_iters=14
        )

        df.loc[s_mask, "adj_off_eff"] = [
            date_off_map.get((d, int(tid)), LEAGUE_AVG_EFF)
            for d, tid in zip(s_df["game_date"], s_df["team_id"])
        ]
        df.loc[s_mask, "adj_def_eff"] = [
            date_def_map.get((d, int(tid)), LEAGUE_AVG_EFF)
            for d, tid in zip(s_df["game_date"], s_df["team_id"])
        ]

        # Build end-of-season team snapshot (including all completed games)
        for tid, t_grp in s_df.groupby("team_id"):
            tid_int = int(tid)
            last_r = t_grp.iloc[-1]
            gp_total = len(t_grp)
            blend_end = gp_total / (gp_total + max(float(prior_weight), 1.0))

            snap = {
                "season": int(s),
                "team_id": tid_int,
                "team_name": last_r["team_name"],
                "games_played": gp_total,
                "last_game_date": last_r["game_date"],
                "adj_off_eff": final_off.get(tid_int, LEAGUE_AVG_EFF),
                "adj_def_eff": final_def.get(tid_int, LEAGUE_AVG_EFF),
                "adj_net_eff": final_off.get(tid_int, LEAGUE_AVG_EFF) - final_def.get(tid_int, LEAGUE_AVG_EFF),
                "roll_three_pt_pct": float(
                    (t_grp["tpm"].sum() + 120.0 * LEAGUE_AVG_3PT) / (t_grp["tpa"].sum() + 120.0)
                ),
                "roll_ft_pct": float(
                    (t_grp["ftm"].sum() + 80.0 * LEAGUE_AVG_FT) / (t_grp["fta"].sum() + 80.0)
                ),
            }
            for out_col, (src_col, prior_val) in roll_specs.items():
                ewm_val = float(t_grp[src_col].ewm(span=ewm_span, min_periods=1).mean().iloc[-1])
                snap[out_col] = blend_end * ewm_val + (1.0 - blend_end) * prior_val
            latest_rows.append(snap)

        # Carry over 45% toward next season's prior
        prior_off_map = {
            tid: 0.45 * val + 0.55 * LEAGUE_AVG_EFF for tid, val in final_off.items()
        }
        prior_def_map = {
            tid: 0.45 * val + 0.55 * LEAGUE_AVG_EFF for tid, val in final_def.items()
        }

    df["adj_net_eff"] = df["adj_off_eff"] - df["adj_def_eff"]
    latest_stats = pd.DataFrame(latest_rows)
    return df, latest_stats


# ---------------------------------------------------------------------------
# Feature Assembly & Dynamic Elo Matchups
# ---------------------------------------------------------------------------
def compute_days_rest(last_game_date, game_date) -> float:
    if last_game_date is None or game_date is None or pd.isna(last_game_date) or pd.isna(game_date):
        return 4.0
    d1 = pd.to_datetime(last_game_date).date()
    d2 = pd.to_datetime(game_date).date()
    return float(np.clip((d2 - d1).days, 1, 10))


def build_feature_row(
    h_row: pd.Series | dict,
    a_row: pd.Series | dict,
    neutral_site: bool = False,
    game_date=None,
) -> dict[str, float]:
    h_off = float(h_row.get("adj_off_eff", LEAGUE_AVG_EFF))
    h_def = float(h_row.get("adj_def_eff", LEAGUE_AVG_EFF))
    a_off = float(a_row.get("adj_off_eff", LEAGUE_AVG_EFF))
    a_def = float(a_row.get("adj_def_eff", LEAGUE_AVG_EFF))

    h_net = h_off - h_def
    a_net = a_off - a_def

    h_poss = float(h_row.get("roll_poss", LEAGUE_AVG_POSS))
    a_poss = float(a_row.get("roll_poss", LEAGUE_AVG_POSS))
    exp_tempo = 0.5 * (h_poss + a_poss)

    is_hc = 0.0 if neutral_site else 1.0
    hca_pts = 3.35 * is_hc
    expected_margin_raw = ((h_net - a_net) * (exp_tempo / 100.0)) + hca_pts

    h_rest = compute_days_rest(h_row.get("last_game_date"), game_date)
    a_rest = compute_days_rest(a_row.get("last_game_date"), game_date)
    rest_diff = float(np.clip(h_rest - a_rest, -5.0, 5.0))

    h_elo = float(h_row.get("elo", 1500.0))
    a_elo = float(a_row.get("elo", 1500.0))

    return {
        "adj_net_diff": h_net - a_net,
        "adj_off_diff": h_off - a_off,
        "adj_def_diff": a_def - h_def,
        "expected_margin_raw": expected_margin_raw,
        "elo_diff": (h_elo - a_elo) + (68.0 * is_hc),
        "is_home_court": is_hc,
        "rest_diff": rest_diff,
        "two_pt_edge_home": float(h_row.get("roll_two_pt_pct", LEAGUE_AVG_2PT))
        - float(a_row.get("roll_opp_two_pt_pct", LEAGUE_AVG_2PT)),
        "two_pt_edge_away": float(a_row.get("roll_two_pt_pct", LEAGUE_AVG_2PT))
        - float(h_row.get("roll_opp_two_pt_pct", LEAGUE_AVG_2PT)),
        "three_pt_diff": float(h_row.get("roll_three_pt_pct", LEAGUE_AVG_3PT))
        - float(a_row.get("roll_three_pt_pct", LEAGUE_AVG_3PT)),
        "three_pa_rate_diff": float(h_row.get("roll_three_pa_rate", LEAGUE_AVG_3PA_RATE))
        - float(a_row.get("roll_three_pa_rate", LEAGUE_AVG_3PA_RATE)),
        "ft_pct_diff": float(h_row.get("roll_ft_pct", LEAGUE_AVG_FT))
        - float(a_row.get("roll_ft_pct", LEAGUE_AVG_FT)),
        "tov_edge_home": float(a_row.get("roll_opp_tov_rate", LEAGUE_AVG_TOV))
        - float(h_row.get("roll_tov_rate", LEAGUE_AVG_TOV)),
        "tov_edge_away": float(h_row.get("roll_opp_tov_rate", LEAGUE_AVG_TOV))
        - float(a_row.get("roll_tov_rate", LEAGUE_AVG_TOV)),
        "oreb_edge_home": float(h_row.get("roll_oreb_rate", LEAGUE_AVG_OREB))
        - float(a_row.get("roll_opp_oreb_rate", LEAGUE_AVG_OREB)),
        "oreb_edge_away": float(a_row.get("roll_oreb_rate", LEAGUE_AVG_OREB))
        - float(h_row.get("roll_opp_oreb_rate", LEAGUE_AVG_OREB)),
        "ftr_diff": float(h_row.get("roll_ft_rate", LEAGUE_AVG_FTR))
        - float(a_row.get("roll_ft_rate", LEAGUE_AVG_FTR)),
        "expected_tempo": exp_tempo,
    }


def build_matchups_with_elo(
    rolled: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[int, float]]:
    """Pair home/away team rows into single game rows and update dynamic Elo ratings."""
    home_df = rolled[rolled["is_home"]].copy()
    away_df = rolled[~rolled["is_home"]].copy()

    # Handle games where neither row was flagged home (neutral site fallback)
    paired_ids = set(home_df["game_id"]).intersection(set(away_df["game_id"]))
    unpaired = rolled[~rolled["game_id"].isin(paired_ids)].copy()
    if not unpaired.empty:
        unpaired = unpaired.sort_values(["game_id", "team_id"])
        u_first = unpaired.groupby("game_id").nth(0).reset_index()
        u_second = unpaired.groupby("game_id").nth(1).reset_index()
        home_df = pd.concat([home_df, u_first], ignore_index=True)
        away_df = pd.concat([away_df, u_second], ignore_index=True)

    merged = home_df.merge(
        away_df,
        on=["season", "game_id"],
        suffixes=("_home", "_away"),
    ).sort_values(["season", "game_date_home", "game_id"]).reset_index(drop=True)

    elos: dict[int, float] = {}
    last_season = None
    matchup_rows: list[dict] = []

    for _, r in merged.iterrows():
        s = int(r["season"])
        if last_season is not None and s != last_season:
            elos = {tid: 0.65 * val + 0.35 * 1500.0 for tid, val in elos.items()}
        last_season = s

        hid = int(r["team_id_home"])
        aid = int(r["team_id_away"])
        h_elo = elos.get(hid, 1500.0)
        a_elo = elos.get(aid, 1500.0)

        neutral = bool(r["neutral_site_home"])
        g_date = r["game_date_home"]

        h_dict = {
            "adj_off_eff": r["adj_off_eff_home"],
            "adj_def_eff": r["adj_def_eff_home"],
            "roll_poss": r["roll_poss_home"],
            "last_game_date": r["last_game_date_home"],
            "elo": h_elo,
            "roll_two_pt_pct": r["roll_two_pt_pct_home"],
            "roll_opp_two_pt_pct": r["roll_opp_two_pt_pct_home"],
            "roll_three_pt_pct": r["roll_three_pt_pct_home"],
            "roll_three_pa_rate": r["roll_three_pa_rate_home"],
            "roll_ft_pct": r["roll_ft_pct_home"],
            "roll_tov_rate": r["roll_tov_rate_home"],
            "roll_opp_tov_rate": r["roll_opp_tov_rate_home"],
            "roll_oreb_rate": r["roll_oreb_rate_home"],
            "roll_opp_oreb_rate": r["roll_opp_oreb_rate_home"],
            "roll_ft_rate": r["roll_ft_rate_home"],
        }
        a_dict = {
            "adj_off_eff": r["adj_off_eff_away"],
            "adj_def_eff": r["adj_def_eff_away"],
            "roll_poss": r["roll_poss_away"],
            "last_game_date": r["last_game_date_away"],
            "elo": a_elo,
            "roll_two_pt_pct": r["roll_two_pt_pct_away"],
            "roll_opp_two_pt_pct": r["roll_opp_two_pt_pct_away"],
            "roll_three_pt_pct": r["roll_three_pt_pct_away"],
            "roll_three_pa_rate": r["roll_three_pa_rate_away"],
            "roll_ft_pct": r["roll_ft_pct_away"],
            "roll_tov_rate": r["roll_tov_rate_away"],
            "roll_opp_tov_rate": r["roll_opp_tov_rate_away"],
            "roll_oreb_rate": r["roll_oreb_rate_away"],
            "roll_opp_oreb_rate": r["roll_opp_oreb_rate_away"],
            "roll_ft_rate": r["roll_ft_rate_away"],
        }

        feats = build_feature_row(h_dict, a_dict, neutral_site=neutral, game_date=g_date)
        raw_margin = float(r["pts_home"] - r["pts_away"])
        clipped_margin = float(np.clip(raw_margin, -28.0, 28.0))
        home_win = 1 if raw_margin > 0 else 0

        row_out = {
            "season": s,
            "game_id": str(r["game_id"]),
            "game_date": g_date,
            "home_id": hid,
            "away_id": aid,
            "games_played_home": int(r["games_played_home"]),
            "games_played_away": int(r["games_played_away"]),
            "raw_point_margin": raw_margin,
            "point_margin": clipped_margin,
            "home_win": home_win,
            **feats,
        }
        matchup_rows.append(row_out)

        # Post-game Elo update
        hca_elo = 0.0 if neutral else 68.0
        exp_h = 1.0 / (1.0 + 10.0 ** (-((h_elo - a_elo) + hca_elo) / 400.0))
        mov_mult = np.log(abs(raw_margin) + 1.0) * (2.2 / (0.001 * abs((h_elo - a_elo) + hca_elo) + 2.2))
        delta_elo = 22.0 * mov_mult * (home_win - exp_h)
        elos[hid] = h_elo + delta_elo
        elos[aid] = a_elo - delta_elo

    return pd.DataFrame(matchup_rows), elos


def compute_sample_weights(df: pd.DataFrame) -> np.ndarray:
    """Recency-weighted sample weights emphasizing recent seasons and late-season form."""
    if df.empty:
        return np.array([])
    max_season = int(df["season"].max())
    season_age = (max_season - df["season"].to_numpy()).clip(min=0)
    season_w = 0.82 ** season_age
    gp_avg = 0.5 * (df["games_played_home"].to_numpy() + df["games_played_away"].to_numpy())
    gp_w = np.clip(gp_avg / 15.0, 0.55, 1.15)
    return season_w * gp_w


# ---------------------------------------------------------------------------
# Calibrated Margin Ensemble (RidgeCV + Huber + Tail De-Compression)
# ---------------------------------------------------------------------------
class CalibratedMarginModel:
    """
    Ensemble of RidgeCV + HuberRegressor calibrated with out-of-fold linear slope
    AND non-linear tail expansion so big favorite margins are not under-predicted.
    """

    def __init__(
        self,
        ridge_pipe: Pipeline,
        huber_pipe: Pipeline,
        feature_names: list[str],
        scale_factor: float = 1.0,
        tail_gamma: float = 0.0,
    ):
        self.ridge_pipe = ridge_pipe
        self.huber_pipe = huber_pipe
        self.feature_names_in_ = list(feature_names)
        self.scale_factor = float(scale_factor)
        self.tail_gamma = float(tail_gamma)
        self.alpha_ = float(ridge_pipe.named_steps["ridge"].alpha_)

    def _raw_ensemble(self, X: pd.DataFrame) -> np.ndarray:
        X_ordered = X[self.feature_names_in_]
        p_ridge = self.ridge_pipe.predict(X_ordered)
        p_huber = self.huber_pipe.predict(X_ordered)
        return 0.55 * p_ridge + 0.45 * p_huber

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raw = self._raw_ensemble(X)
        # Expand compressed large margins without shifting zero-point symmetry
        return self.scale_factor * raw + self.tail_gamma * raw * np.abs(raw)


def fit_calibrated_margin_model(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    alphas: np.ndarray | None = None,
) -> CalibratedMarginModel:
    if alphas is None:
        alphas = np.logspace(0.5, 3.0, 25)

    X = train_df[feature_cols]
    y = train_df["point_margin"].to_numpy()
    y_raw = (
        train_df["raw_point_margin"].to_numpy()
        if "raw_point_margin" in train_df.columns
        else y
    )
    w = compute_sample_weights(train_df)

    # Expanding-window OOF predictions by season to calibrate slope & tail expansion
    seasons = sorted(train_df["season"].unique().tolist())
    oof_preds: list[np.ndarray] = []
    oof_targets: list[np.ndarray] = []

    if len(seasons) >= 3:
        for val_s in seasons[1:]:
            tr_mask = (train_df["season"] < val_s).to_numpy()
            va_mask = (train_df["season"] == val_s).to_numpy()
            if tr_mask.sum() < 200 or va_mask.sum() < 50:
                continue

            r_tmp = Pipeline(
                [("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=alphas))]
            )
            h_tmp = Pipeline(
                [("scaler", StandardScaler()), ("huber", HuberRegressor(alpha=20.0, max_iter=500))]
            )
            r_tmp.fit(X.iloc[tr_mask], y[tr_mask], ridge__sample_weight=w[tr_mask])
            h_tmp.fit(X.iloc[tr_mask], y[tr_mask], huber__sample_weight=w[tr_mask])

            p_va = 0.55 * r_tmp.predict(X.iloc[va_mask]) + 0.45 * h_tmp.predict(X.iloc[va_mask])
            oof_preds.append(p_va)
            oof_targets.append(y_raw[va_mask])

    scale_factor = 1.08
    tail_gamma = 0.0045
    if oof_preds:
        p_all = np.concatenate(oof_preds)
        t_all = np.concatenate(oof_targets)
        # Fit y_raw ≈ scale * p + tail_gamma * p * |p| (with mild regularization on tail_gamma)
        design = np.column_stack([p_all, p_all * np.abs(p_all)])
        reg_mat = np.diag([1.0, 2500.0])
        beta = np.linalg.solve(design.T @ design + reg_mat, design.T @ t_all)
        scale_factor = float(np.clip(beta[0], 0.95, 1.35))
        tail_gamma = float(np.clip(beta[1], 0.0, 0.012))

    ridge_full = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=alphas))])
    huber_full = Pipeline(
        [("scaler", StandardScaler()), ("huber", HuberRegressor(alpha=20.0, max_iter=500))]
    )
    ridge_full.fit(X, y, ridge__sample_weight=w)
    huber_full.fit(X, y, huber__sample_weight=w)

    return CalibratedMarginModel(
        ridge_pipe=ridge_full,
        huber_pipe=huber_full,
        feature_names=feature_cols,
        scale_factor=scale_factor,
        tail_gamma=tail_gamma,
    )


# ---------------------------------------------------------------------------
# Zero-Centered Market Residual Model & Anti-Underdog-Bias Blending
# ---------------------------------------------------------------------------
def _build_residual_feature_row(
    feat_dict: dict[str, float],
    raw_margin_pred: float,
    home_point: float,
) -> dict[str, float]:
    vegas_home_margin = -float(home_point)
    elo_implied_margin = float(feat_dict.get("elo_diff", 0.0)) / 26.5
    eff_implied_margin = float(feat_dict.get("expected_margin_raw", raw_margin_pred))
    return {
        "expected_tempo": float(feat_dict.get("expected_tempo", LEAGUE_AVG_POSS)),
        "oreb_edge_home": float(feat_dict.get("oreb_edge_home", 0.0)),
        "oreb_edge_away": float(feat_dict.get("oreb_edge_away", 0.0)),
        "tov_edge_home": float(feat_dict.get("tov_edge_home", 0.0)),
        "tov_edge_away": float(feat_dict.get("tov_edge_away", 0.0)),
        "three_pa_rate_diff": float(feat_dict.get("three_pa_rate_diff", 0.0)),
        "rest_diff": float(feat_dict.get("rest_diff", 0.0)),
        "elo_vs_eff_gap": elo_implied_margin - eff_implied_margin,
        "abs_vegas_spread": abs(vegas_home_margin),
        "vegas_home_margin": vegas_home_margin,
    }


def train_residual_model(
    train_games: pd.DataFrame,
    spreads_archive: pd.DataFrame,
    feature_cols: list[str] | None = None,
    min_samples: int = 150,
) -> dict | None:
    """
    Train a zero-centered residual model (actual_margin - vegas_home_margin) on archived
    closing lines, removing mean favorite/underdog bias so picks split cleanly across sides.
    """
    if spreads_archive is None or len(spreads_archive) < min_samples or train_games.empty:
        return None

    g_df = train_games.copy()
    g_df["game_id"] = g_df["game_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    merged = g_df.merge(spreads_archive, on="game_id", how="inner")
    if len(merged) < min_samples:
        return None

    actual_col = "raw_point_margin" if "raw_point_margin" in merged.columns else "point_margin"
    vegas_home_margin = -merged["home_point"].to_numpy(dtype=float)
    residual_target = np.clip(merged[actual_col].to_numpy(dtype=float) - vegas_home_margin, -24.0, 24.0)

    res_rows = [
        _build_residual_feature_row(r.to_dict(), float(r.get("expected_margin_raw", 0.0)), float(r["home_point"]))
        for _, r in merged.iterrows()
    ]
    X_res = pd.DataFrame(res_rows)[RESIDUAL_FEATURES]

    pipe = Pipeline(
        [("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=np.logspace(1.0, 3.5, 20)))]
    )
    pipe.fit(X_res, residual_target)

    in_preds = pipe.predict(X_res)
    # Zero-center residual predictions separately for home favorites vs. away favorites
    home_fav_mask = vegas_home_margin >= 0
    home_fav_offset = float(np.mean(in_preds[home_fav_mask])) if home_fav_mask.any() else 0.0
    away_fav_offset = float(np.mean(in_preds[~home_fav_mask])) if (~home_fav_mask).any() else 0.0

    return {
        "model": pipe,
        "features": RESIDUAL_FEATURES,
        "n_samples": len(merged),
        "home_fav_offset": home_fav_offset,
        "away_fav_offset": away_fav_offset,
    }


def predict_with_market_prior(
    feat_dict: dict[str, float],
    raw_margin_pred: float,
    home_point: float,
    residual_bundle: dict | None = None,
) -> tuple[float, str]:
    """
    Combine market line with box-score signals while correcting the classic
    box-score shrinkage bias that otherwise over-selects underdogs.
    """
    vegas_home_margin = -float(home_point)

    if residual_bundle is not None and "model" in residual_bundle:
        res_row = _build_residual_feature_row(feat_dict, raw_margin_pred, home_point)
        X_res = pd.DataFrame([res_row])[residual_bundle["features"]]
        raw_res = float(residual_bundle["model"].predict(X_res)[0])
        offset = (
            residual_bundle.get("home_fav_offset", 0.0)
            if vegas_home_margin >= 0
            else residual_bundle.get("away_fav_offset", 0.0)
        )
        adj_res = float(np.clip(raw_res - offset, -3.5, 3.5))
        return vegas_home_margin + adj_res, "Market + Residual Ridge"

    # Variance-align raw box-score margin so big spreads aren't systematically compressed
    raw_aligned = float(raw_margin_pred) * 1.12
    diff = raw_aligned - vegas_home_margin

    # Check whether disagreement is simply box-score shrinkage toward 0 (backing the underdog)
    is_underdog_compression = (
        abs(vegas_home_margin) >= 3.0
        and abs(raw_aligned) < abs(vegas_home_margin)
        and np.sign(raw_aligned) == np.sign(vegas_home_margin)
    )

    # Damp pure underdog-compression disagreements (0.14x); keep full 0.28x weight on favorite covers & flips
    weight = 0.14 if is_underdog_compression else 0.28
    final_margin = vegas_home_margin + weight * diff
    return float(final_margin), "Market Blend (De-Biased)"
