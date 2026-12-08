"""Utility functions for the tagger module"""
import os

from typing import List, Dict
from pathlib import Path

from modules import shared, scripts  # pylint: disable=import-error
from modules.shared import models_path  # pylint: disable=import-error

default_onnx_path = Path(models_path, 'TaggerOnnx')
from tagger_neo.preset import Preset  # pylint: disable=import-error
from tagger_neo.interrogator import Interrogator, MLDanbooruInterrogator  # pylint: disable=E0401 # noqa: E501
from tagger_neo.interrogator import WaifuDiffusionInterrogator  # pylint: disable=E0401 # noqa: E501
from tagger_neo.taggers import taggers  # pylint: disable=import-error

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
    **wd_tagger('WD ConvNeXT v3', 'wd-convnext-tagger-v3'),
    **wd_tagger('WD ViT v3', 'wd-vit-tagger-v3'),
    **wd_tagger('WD14 MOAT v2', 'wd-v1-4-moat-tagger-v2'),
    **wd_tagger('WD14 SwinV2 v2', 'wd-v1-4-swinv2-tagger-v2'),
    **wd_tagger('WD14 ConvNeXTV2 v2', 'wd-v1-4-convnextv2-tagger-v2'),
    **wd_tagger('WD14 ConvNeXT v2', 'wd-v1-4-convnext-tagger-v2'),
    **wd_tagger('WD14 ViT v2', 'wd-v1-4-vit-tagger-v2'),
    # taggers of other makers, each with tags and categories of its own
    **taggers(),
    'mld-caformer.dec-5-97527': MLDanbooruInterrogator(
        'ML-Danbooru Caformer dec-5-97527',
        repo_id='deepghs/ml-danbooru-onnx',
        model_path='ml_caformer_m36_dec-5-97527.onnx'
    ),
    'mld-tresnetd.6-30000': MLDanbooruInterrogator(
        'ML-Danbooru TResNet-D 6-30000',
        repo_id='deepghs/ml-danbooru-onnx',
        model_path='TResnet-D-FLq_ema_6-30000.onnx'
    ),
}


def refresh_interrogators() -> List[str]:
    """Refreshes the interrogators list, returns the keys in display order"""
    # scan for local onnx models: a folder with one .onnx and its tags .csv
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

        csv = [x.name for x in os.scandir(path) if x.name.endswith('.csv')]
        if len(csv) == 0:
            print(f"Warning: {path.path} has no selected tags .csv file, "
                  "skipped")
            continue

        # selected_tags.csv first, then anything that looks like it
        csv.sort(key=lambda k: (k != 'selected_tags.csv',
                                'tag' not in k.lower(), k))

        # a folder named like a built-in model replaces its download
        local = interrogators.get(path.name)
        if not isinstance(local, WaifuDiffusionInterrogator):
            local = WaifuDiffusionInterrogator(path.name)
            interrogators[path.name] = local

        local.is_hf = False
        local.local_model = str(Path(path, onnx_files[0].name))
        local.local_tags = str(Path(path, csv[0]))

    return list(interrogators.keys())


def split_str(string: str, separator=',') -> List[str]:
    return [x.strip() for x in string.split(separator) if x]
