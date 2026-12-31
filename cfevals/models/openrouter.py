import json

from cfevals.models.base import Forecast, Model, Past, api_key


class OpenRouter(Model):
    """Asks any chat model on OpenRouter for a forecast, giving it the dates, values, features and text.

    `version` is the model's id on https://openrouter.ai/models.
    """

    max_attempts = 3
    max_context_items = 64  # only the most recent ones go in the prompt

    def __init__(self, version: str = "openai/gpt-6-luna"):
        from openai import OpenAI  # OpenRouter speaks OpenAI's API; needs `uv sync --extra openrouter`

        self.version = version
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key("OPENROUTER_API_KEY"),
            max_retries=8,  # providers are often briefly rate limited, above all for free models
        )

    def predict(self, past: Past) -> Forecast:
        messages = [
            {"role": "system", "content": "You are a forecasting assistant that returns JSON only."},
            {"role": "user", "content": _prompt(past, self.max_context_items)},
        ]
        for _ in range(self.max_attempts):
            # Zero makes answers as repeatable as possible. OpenRouter drops it for models that don't support it.
            response = self.client.chat.completions.create(model=self.version, messages=messages, temperature=0)
            # OpenRouter reports a failure part-way through as a normal response, and asking again would not fix it.
            if not response.choices or response.choices[0].finish_reason in ("error", "length", "content_filter"):
                raise RuntimeError(f"{self.version} did not finish its answer: {response.model_dump_json()}")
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
