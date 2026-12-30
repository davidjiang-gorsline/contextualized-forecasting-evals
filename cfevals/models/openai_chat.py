import json

from cfevals.interfaces import Forecast, Model, Past


class OpenAIChat(Model):
    """Asks an OpenAI chat model for a forecast, giving it the dates, values, features and text."""

    max_attempts = 3
    max_context_items = 64  # only the most recent ones go in the prompt

    def __init__(self, version: str = "gpt-4o-mini"):
        from openai import OpenAI  # needs `uv sync --extra openai` and OPENAI_API_KEY

        self.version = version
        self.client = OpenAI()
        # Zero makes answers as repeatable as possible, but newer models refuse the setting.
        self.options = {"temperature": 0} if version.startswith("gpt-4") else {}

    def predict(self, past: Past) -> Forecast:
        messages = [
            {"role": "system", "content": "You are a forecasting assistant that returns JSON only."},
            {"role": "user", "content": _prompt(past, self.max_context_items)},
        ]
        for _ in range(self.max_attempts):
            response = self.client.chat.completions.create(model=self.version, messages=messages, **self.options)
            reply = response.choices[0].message.content or ""
            try:
                return _parse_reply(reply, past.horizon)
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                error = exc
                messages += [
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": f"That was not usable ({exc!r}). Return ONLY the JSON asked for."},
                ]
        raise RuntimeError(f"{self.version} gave no usable forecast in {self.max_attempts} attempts: {error!r}")


def _prompt(past: Past, max_context_items: int) -> str:
    lines = ["Known so far:"]
    lines += [f"- [{time}] {text}" for time, text in past.context[-max_context_items:]]
    lines.append("History:")
    lines += [f"({time}, {value})" for time, value in zip(past.times, past.values)]
    for name, numbers in past.features.items():
        lines.append(f"{name}, on the same dates: {numbers}")
    lines.append(f"Forecast the value at each of these {past.horizon} dates:")
    lines += [str(time) for time in past.future_times]
    lines.append(
        f"Return JSON with keys: point_forecast (list of {past.horizon} numbers), "
        f'quantiles (object from level, such as "0.1", to a list of {past.horizon} numbers), '
        "and optionally justification (string)."
    )
    return "\n".join(lines)


def _parse_reply(reply: str, horizon: int) -> Forecast:
    data = json.loads(reply[reply.find("{") : reply.rfind("}") + 1])
    point = [float(value) for value in data["point_forecast"]]
    quantiles = data.get("quantiles") or {}
    if any(len(row) != horizon for row in [point, *quantiles.values()]):
        raise ValueError(f"every list must have {horizon} numbers")
    if not quantiles:
        return Forecast(point, justification=data.get("justification"))
    levels = [float(level) for level in quantiles]
    return Forecast.from_quantiles(point, levels, list(quantiles.values()), data.get("justification"))
