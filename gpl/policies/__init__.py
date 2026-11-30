"""Prompt and response formats of the supported policies."""
from importlib import import_module


def get(name, images=None):
    """Return the module of a policy, with its number of screenshots in a prompt replaced if one is given."""
    policy = import_module(f"{__name__}.{name}")
    if images:
        policy.IMAGES = images
    return policy
