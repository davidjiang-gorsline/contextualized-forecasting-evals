"""Every model by name. A model is a class with one method:

predict(history, context, features, horizon) -> Forecast
"""

import json

from cfevals.task import Forecast


class Naive:
    """Repeats the last value. The baseline to beat."""

    def predict(self, history, context, features, horizon) -> Forecast:
        return Forecast(point=[history[-1]] * horizon)


class Chronos:
    """Amazon's pretrained time-series model. Ignores context and features."""

    def __init__(self):
        from chronos import ChronosPipeline  # needs `uv sync --extra chronos`

        self.pipeline = ChronosPipeline.from_pretrained("amazon/chronos-t5-small")

    def predict(self, history, context, features, horizon) -> Forecast:
        import torch

        samples = self.pipeline.predict(torch.tensor(history), prediction_length=horizon)[0]
        return Forecast(point=samples.mean(dim=0).tolist(), samples=samples.tolist())


class OpenAIChat:
    """Asks a chat model for a forecast, giving it the history, features and context as text."""

    max_attempts = 3
    max_context_items = 64  # only the most recent ones go in the prompt

    def __init__(self, model: str):
        from openai import OpenAI  # needs `uv sync --extra openai` and OPENAI_API_KEY

        self.model = model
        self.client = OpenAI()

    def predict(self, history, context, features, horizon) -> Forecast:
        lines = ["You are a forecasting model.", f"History: {history}", f"Horizon: {horizon}"]
        if features:
            lines.append(f"Features: {features}")
        lines.append("Context:")
        lines += [f"- {item}" for item in context[-self.max_context_items :]]
        lines.append(
            "Return JSON with keys: point_forecast (list), quantiles (dict) or samples (list of lists), "
            "and optional justification (string)."
        )
        messages = [
            {"role": "system", "content": "You are a forecasting assistant that returns JSON only."},
            {"role": "user", "content": "\n".join(lines)},
        ]
        for _ in range(self.max_attempts):
            response = self.client.chat.completions.create(model=self.model, messages=messages, temperature=0)
            reply = response.choices[0].message.content or ""
            try:
                return _parse_reply(reply)
            except (ValueError, KeyError, TypeError) as exc:
                error = exc
                messages += [
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": "Return ONLY valid JSON with point_forecast."},
                ]
        raise RuntimeError(f"{self.model} gave no usable forecast in {self.max_attempts} attempts: {error!r}")


def _parse_reply(reply: str) -> Forecast:
    data = json.loads(reply[reply.find("{") : reply.rfind("}") + 1])
    # Quantiles are scored as if they were samples.
    samples = data.get("samples") or list((data.get("quantiles") or {}).values())
    if samples and not isinstance(samples[0], list):
        samples = [samples]
    return Forecast(
        point=[float(value) for value in data["point_forecast"]],
        samples=[[float(value) for value in path] for path in samples] or None,
        justification=data.get("justification"),
    )


MODELS = {
    "naive": Naive,
    "chronos-t5-small": Chronos,
    "gpt-4o-mini": lambda: OpenAIChat("gpt-4o-mini"),
}
