"""Forecast how many news articles a stock gets per day, with the articles themselves as context.

Reads the FNSPID dataset from Hugging Face (downloaded once, then cached).
"""

import os
from dataclasses import dataclass

import pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files

from cfevals.benchmarks.base import Benchmark, Series

DATASET = "sabareesh88/FNSPID_nasdaq"
MAX_ROWS_READ = 5000  # rows scanned from the start of the dataset, all symbols
MAX_ARTICLES = 500  # articles kept for the chosen symbol


@dataclass(kw_only=True)
class FNSPID(Benchmark):
    symbol: str
    horizon: int
    min_history: int
    max_history: int | None = None

    def load(self) -> list[Series]:
        rows = _read_first_rows()
        rows = rows[rows["Stock_symbol"].str.upper() == self.symbol]
        rows = rows.assign(
            time=pd.to_datetime(rows["Date"], utc=True, errors="coerce").dt.tz_convert(None),
            text=[_article_text(*pair) for pair in zip(rows["Article_title"], rows["Lsa_summary"])],
        )
        articles = rows[rows["time"].notna() & (rows["text"] != "")].head(MAX_ARTICLES)
        if articles.empty:
            raise ValueError(f"No FNSPID articles for {self.symbol!r} in the first {MAX_ROWS_READ} rows")

        per_day = articles.groupby(articles["time"].dt.normalize()).size().asfreq("D", fill_value=0)
        # A day's count is only known once the day is over, so that is the time it gets.
        day_ends = per_day.index + pd.Timedelta("1D") - pd.Timedelta("1s")
        return [
            Series(
                id=f"fnspid-{self.symbol}",
                times=day_ends.to_pydatetime().tolist(),
                values=per_day.astype(float).tolist(),
                context=list(zip(articles["time"].tolist(), articles["text"])),
                features={"weekday": per_day.index.weekday.astype(float).tolist()},
                seasonal_period=7,
                horizon=self.horizon,
                min_history=self.min_history,
                max_history=self.max_history,
            )
        ]


def _read_first_rows() -> pd.DataFrame:
    """Read parquet files in name order until MAX_ROWS_READ rows are collected."""
    files = sorted(f for f in list_repo_files(DATASET, repo_type="dataset") if f.startswith("data/train-"))
    frames, count = [], 0
    for file in files:
        path = hf_hub_download(DATASET, file, repo_type="dataset", cache_dir=os.environ.get("CFEVALS_CACHE"))
        frames.append(pd.read_parquet(path, columns=["Date", "Stock_symbol", "Article_title", "Lsa_summary"]))
        count += len(frames[-1])
        if count >= MAX_ROWS_READ:
            break
    return pd.concat(frames).head(MAX_ROWS_READ).fillna("")


def _article_text(title: str, summary: str) -> str:
    parts = [title.strip(), summary.strip()]
    return " | ".join(part for part in parts if part and part.upper() != "N/A")
