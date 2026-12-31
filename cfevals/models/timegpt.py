from cfevals.models.base import Forecast, Model, Past, api_key

LEVELS = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]


class TimeGPT(Model):
    """Nixtla's hosted time-series model. Uses the dates and values, not the text or features.

    Each forecast is one paid API call.
    """

    def __init__(self, version: str = "timegpt-2.1"):
        from nixtla import NixtlaClient  # needs `uv sync --extra timegpt`

        self.client = NixtlaClient(api_key=api_key("NIXTLA_API_KEY"))
        self.version = version

    def predict(self, past: Past) -> Forecast:
        import pandas as pd

        times = pd.DatetimeIndex(past.times + past.future_times)
        table = self.client.forecast(
            pd.DataFrame({"ds": past.times, "y": past.values}),
            h=past.horizon,
            freq=pd.infer_freq(times),
            quantiles=LEVELS,
            model=self.version,
        )
        return Forecast.from_quantiles(
            point=table["TimeGPT"],
            levels=LEVELS,
            quantiles=[table[f"TimeGPT-q-{round(level * 100)}"] for level in LEVELS],
        )
