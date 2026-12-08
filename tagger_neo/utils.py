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
    OnnxTagger, find_local, local_tagger, taggers)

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

    for path in os.scandir(onnx_path):
        if not path.is_dir():
            print(f"Warning: {path.path} is not a directory, skipped")
            continue

        onnx_files = [x for x in os.scandir(path) if x.name.endswith('.onnx')]
        if len(onnx_files) != 1:
            print(f"Warning: {path.path} requires exactly one .onnx model, "
                  "skipped")
            continue

        names = [x.name for x in os.scandir(path) if x.is_file()]
        model_file = str(Path(path, onnx_files[0].name))
        # a folder named like a built-in model replaces its download
        local = interrogators.get(path.name)

        if isinstance(local, OnnxTagger) and local.repo_id:
            found = find_local(path.path, names, path.name)
            if found is None:
                print(f"Warning: {path.path} has no file with the tags of "
                      f"{local.name}, skipped")
            else:
                local.use_local(model_file, found[1])
            continue

        found = find_local(path.path, names)
        if found is not None:
            # one of the taggers that are not WD taggers
            kind, tags_file = found
            if not isinstance(local, OnnxTagger) or \
                    local.spec != interrogators[kind].spec:
                local = local_tagger(path.name, kind)
                interrogators[path.name] = local
            local.use_local(model_file, tags_file)
            continue

        csv = [name for name in names if name.endswith('.csv')]
        if len(csv) == 0:
            print(f"Warning: {path.path} has no file with the tags of the "
                  "model, skipped")
            continue

        # selected_tags.csv first, then anything that looks like it
        csv.sort(key=lambda k: (k != 'selected_tags.csv',
                                'tag' not in k.lower(), k))

        if not isinstance(local, WaifuDiffusionInterrogator):
            local = WaifuDiffusionInterrogator(path.name)
            interrogators[path.name] = local

        local.is_hf = False
        local.local_model = model_file
        local.local_tags = str(Path(path, csv[0]))

    return list(interrogators.keys())


def split_str(string: str, separator=',') -> List[str]:
    return [x.strip() for x in string.split(separator) if x]
