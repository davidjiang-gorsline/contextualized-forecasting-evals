from cfevals.models.base import Forecast, Model, Past


class Chronos(Model):
    """Amazon's pretrained time-series model. Uses the values only, not the text."""

    def __init__(self, version: str = "amazon/chronos-t5-small"):
        from chronos import ChronosPipeline  # needs `uv sync --extra chronos`

        self.version = version
        self.pipeline = ChronosPipeline.from_pretrained(version)

    def predict(self, past: Past) -> Forecast:
        import torch

        samples = self.pipeline.predict(torch.tensor(past.values), prediction_length=past.horizon)[0]
        return Forecast(point=samples.mean(dim=0).tolist(), samples=samples.tolist())
