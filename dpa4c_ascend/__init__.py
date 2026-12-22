"""DPA4C inference for Ascend. Importing this package does not initialize a device."""

__version__ = "0.1.0+pt2fp32"


def __getattr__(name: str):
    if name == "Predictor":
        from .engine import Predictor

        return Predictor
    raise AttributeError(name)


__all__ = ["Predictor"]
