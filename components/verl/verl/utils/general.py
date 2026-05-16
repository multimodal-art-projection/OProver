#!/usr/bin/env python3
"""
General utilities for verl

Adapted from steptron.utils.general.
"""

import importlib.util
import sys
from pathlib import Path


def get_object_from_file(file_path, object_name):
    """
    Dynamically import and return an object from a Python file.

    Args:
        file_path: Path to the Python file
        object_name: Name of the object to load (e.g., "Exp")

    Returns:
        The loaded object
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    spec = importlib.util.spec_from_file_location("dynamic_module", file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["dynamic_module"] = module
    spec.loader.exec_module(module)

    if not hasattr(module, object_name):
        raise AttributeError(f"Object '{object_name}' not found in module: {file_path}")

    return getattr(module, object_name)



