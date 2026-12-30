from cfevals.models.base import Forecast, Model, Past


class Naive(Model):
    """Repeats the last value. The baseline to beat."""

    def predict(self, past: Past) -> Forecast:
        return Forecast(point=[past.values[-1]] * past.horizon)
