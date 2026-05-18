"""Small IO helpers for experiment scripts."""

import json
import os
import shutil

import yaml


def load_config(path):
    with open(path, "r") as handle:
        return yaml.safe_load(handle)


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def write_json(path, data):
    with open(path, "w") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)


def copy_config(config_path, output_dir):
    ensure_dir(output_dir)
    shutil.copy2(config_path, os.path.join(output_dir, "config_used.yaml"))
