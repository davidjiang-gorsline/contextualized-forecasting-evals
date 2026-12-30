"""Every model by name. Each entry is a Model subclass.

`--model chronos` uses the class's default version; `--model chronos:amazon/chronos-t5-large` picks another.
"""

from cfevals.interfaces import Model
from cfevals.models.chronos import Chronos
from cfevals.models.naive import Naive
from cfevals.models.openai_chat import OpenAIChat
from cfevals.models.timegpt import TimeGPT
from cfevals.models.timestral import Timestral

MODELS = {
    "naive": Naive,
    "openai": OpenAIChat,
    "chronos": Chronos,
    "timestral": Timestral,
    "timegpt": TimeGPT,
}


def load_model(name: str) -> Model:
    family, _, version = name.partition(":")
    return MODELS[family](version) if version else MODELS[family]()
