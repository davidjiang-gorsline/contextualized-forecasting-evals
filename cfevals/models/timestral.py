from cfevals.models.base import Forecast, Model, Past


class Timestral(Model):
    """Mistral's pretrained time-series model. Uses the values and features, not the text."""

    def __init__(self, version: str = "mistralai/Timestral-123M"):
        from timestral import TimestralForecaster  # needs `uv sync --extra timestral`

        self.version = version
        self.forecaster = TimestralForecaster.from_pretrained(version)

    def predict(self, past: Past) -> Forecast:
        import torch

        features = torch.tensor([list(past.features.values())]) if past.features else None
        forecast = self.forecaster.forecast(
            torch.tensor(past.values), prediction_length=past.horizon, past_covariates=features
        )
        return Forecast.from_quantiles(
            point=forecast.median[0, 0].tolist(),
            levels=list(forecast.quantile_levels),
            quantiles=forecast.quantiles[0, 0].T.tolist(),
        )
