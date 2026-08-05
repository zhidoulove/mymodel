"""DinoUNet package.

Heavy nnU-Net API imports are lazy so lightweight scripts can import
`dinounet.dinov3.*` without pulling the full training stack.
"""

__all__ = ["plan_and_preprocess", "training", "evaluate"]


def __getattr__(name):
    if name in __all__:
        from dinounet.api import plan_and_preprocess, training, evaluate

        mapping = {
            "plan_and_preprocess": plan_and_preprocess,
            "training": training,
            "evaluate": evaluate,
        }
        return mapping[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
