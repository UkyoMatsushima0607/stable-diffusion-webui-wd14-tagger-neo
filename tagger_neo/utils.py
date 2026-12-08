"""Utility functions for the tagger module"""
import os

from typing import List, Dict
from pathlib import Path

from modules import shared, scripts  # pylint: disable=import-error
from modules.shared import models_path  # pylint: disable=import-error

default_onnx_path = Path(models_path, 'TaggerOnnx')
from tagger_neo.preset import Preset  # pylint: disable=import-error
from tagger_neo.interrogator import Interrogator  # pylint: disable=E0401
from tagger_neo.interrogator import WaifuDiffusionInterrogator  # pylint: disable=E0401 # noqa: E501
from tagger_neo.taggers import (  # pylint: disable=import-error
    scan_local, taggers)

preset = Preset(Path(scripts.basedir(), 'presets'))


def wd_tagger(name: str, repo: str) -> Dict[str, Interrogator]:
    """ a SmilingWolf tagger; its key (used by the api) is the repo name """
    return {repo: WaifuDiffusionInterrogator(
        name, repo_id=f'SmilingWolf/{repo}')}


# the first one is the default, so newest and most accurate come first
interrogators: Dict[str, Interrogator] = {
    **wd_tagger('WD EVA02 Large v3', 'wd-eva02-large-tagger-v3'),
    **wd_tagger('WD ViT Large v3', 'wd-vit-large-tagger-v3'),
    **wd_tagger('WD SwinV2 v3', 'wd-swinv2-tagger-v3'),
    # taggers of other makers, each with tags and categories of its own
    **taggers(),
}


def refresh_interrogators() -> List[str]:
    """Refreshes the interrogators list, returns the keys in display order"""
    # scan for local onnx models: a folder with one .onnx and its tags
    onnx_path = getattr(shared.cmd_opts, 'onnxtagger_path', None)
    if onnx_path is None:
        onnx_path = default_onnx_path
    os.makedirs(onnx_path, exist_ok=True)

    scan_local(onnx_path, interrogators)

    return list(interrogators.keys())


def split_str(string: str, separator=',') -> List[str]:
    return [x.strip() for x in string.split(separator) if x]
