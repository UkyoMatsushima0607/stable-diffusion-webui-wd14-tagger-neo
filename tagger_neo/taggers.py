""" Taggers that are not in the format of the WD taggers.

Each has its own way to prepare an image and its own file with the tags. What
is here was taken from the code their authors published with them:

- JoyTag: app.py of the space fancyfeast/joytag
- CL Tagger: app.py of the space DraconicDragon/cl_tagger
- Camie Tagger: app/utils/onnx_processing.py in Camais03/camie-tagger-v2
- PixAI Tagger: preprocess.json in deepghs/pixai-tagger-v0.9-onnx
"""
import csv
import json
import os
from typing import Dict, List, NamedTuple, Optional, Set, Tuple

import numpy as np
from PIL import Image
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import GatedRepoError

from modules import shared  # pylint: disable=import-error
from tagger_neo import settings  # pylint: disable=import-error
from tagger_neo.interrogator import (  # pylint: disable=import-error
    Interrogator, WaifuDiffusionInterrogator, create_session)
from tagger_neo.uiset import Confidences  # pylint: disable=import-error
from . import dbimutils  # pylint: disable=import-error # noqa

Its = settings.InterrogatorSettings

WHITE = (255, 255, 255)

# what the tagger does with a tag depends on its kind: ratings are shown apart,
# characters have a threshold of their own, all others are general tags
RATING = 'rating'
CHARACTER = 'character'
COPYRIGHT = 'copyright'
GENERAL = 'general'

# categories of the csv of PixAI, the same numbers as in that of the WD taggers
CSV_CATEGORIES = {0: GENERAL, 4: CHARACTER, 9: RATING}

# categories that some of these models have and that are left out, unless the
# setting for it says otherwise
DEFAULT_SKIP = settings.DEFAULT_SKIP_CATEGORIES

# Camie Tagger and the CL Taggers give nearly all of their tens of thousands
# of tags between 0.05 and 0.1 for any image, and under a thousand 0.2 or
# more. Their authors give thresholds of about 0.5.
NOISY_FLOOR = 0.2

# for the thresholds a model has for each of its tags
METRICS_SUFFIX = 'tag_metrics.npz'
OWN_MINIMUM = 0.3
OWN_MINIMUM_SCORE = 0.05
# a threshold no confidence reaches
NEVER = 2.0


class Spec(NamedTuple):
    """ how a model wants its images, and what it gives back """
    # the side of the square image the model takes
    size: int
    # pad: on a square of the pad color, then resized
    # contain: resized to fit, then on a square of the pad color
    # stretch: resized to the square, whatever the shape of the image
    fit: str
    resample: int
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    pad_color: Tuple[int, int, int] = WHITE
    # channels in the order blue, green, red
    bgr: bool = False
    # which of the outputs of the model has the tags
    output: int = 0
    # the output are logits, not confidences
    sigmoid: bool = True
    # lines, csv, cl, camie or vocabulary
    tags_format: str = 'lines'


def read_tags(path: str, tags_format: str) -> List[Optional[Tuple[str, str]]]:
    """ (name, category) for every output of the model, None for an output
    that has no tag. The category is in lower case. """
    if tags_format == 'lines':
        with open(path, encoding='utf-8') as file:
            return [(line.strip(), GENERAL) for line in file if line.strip()]

    if tags_format == 'csv':
        with open(path, encoding='utf-8', newline='') as file:
            return [(row['name'], CSV_CATEGORIES.get(int(row['category']),
                                                     GENERAL))
                    for row in csv.DictReader(file)]

    with open(path, encoding='utf-8') as file:
        data = json.load(file)

    if tags_format == 'cl':
        # {"0": {"tag": "general", "category": "Rating"}, ...}
        by_index = {int(index): (entry['tag'], entry['category'].lower())
                    for index, entry in data.items()}
    elif tags_format == 'camie':
        mapping = data['dataset_info']['tag_mapping']
        categories = mapping['tag_to_category']
        by_index = {int(index): (name, categories.get(name, GENERAL).lower())
                    for index, name in mapping['idx_to_tag'].items()}
    elif tags_format == 'vocabulary':
        # CL Tagger v2 writes its tags with spaces
        categories = data['tag_to_category']
        by_index = {
            int(index): (name.replace(' ', '_'),
                         categories.get(name, GENERAL).lower())
            for index, name in data['idx_to_tag'].items()}
    else:
        raise ValueError(f'unknown format of tags: {tags_format}')

    tags = []
    for index in range(max(by_index) + 1):
        tag = by_index.get(index)
        if tag is not None and tag[1] == RATING:
            # Camie Tagger has rating_general and so on; as the others
            tag = (tag[0].removeprefix('rating_'), RATING)
        tags.append(tag)
    return tags


class OnnxTagger(Interrogator):
    """ a tagger from HuggingFace that is described by a Spec """

    def __init__(self, name: str, repo_id: str, model_path: str,
                 tags_path: str, spec: Spec,
                 thresholds: Optional[Tuple[float, Optional[float]]] = None,
                 more_files: Tuple[str, ...] = (),
                 floor: Optional[float] = None, exact=False,
                 metrics_path: Optional[str] = None) -> None:
        super().__init__(name)
        self.thresholds = thresholds
        if floor is not None:
            self.floor = floor
        self.exact = exact
        # a file with a threshold for each tag, see own_thresholds()
        self.metrics_path = metrics_path
        self.own: Optional[Dict[str, float]] = None
        # files the model file needs next to it
        self.more_files = more_files
        self.repo_id = repo_id
        self.model_path = model_path
        self.tags_path = tags_path
        self.spec = spec
        self.characters: Set[str] = set()
        # per kind of tag, the outputs of the model that are of that kind
        self.ratings: List[Tuple[int, str]] = []
        self.by_category: Dict[str, List[Tuple[int, str]]] = {}
        # the outputs that are tags, for the categories that are left out
        self.selected: Dict[frozenset, Tuple[np.ndarray, np.ndarray]] = {}
        # the model file and the tags file of a model in a folder of the
        # user, which is then not downloaded
        self.local: Optional[Tuple[str, str]] = None

    def use_local(self, model_file: str, tags_file: str) -> None:
        if self.local != (model_file, tags_file):
            self.unload()
            self.tags = None
            self.own = None
            self.local = (model_file, tags_file)

    def download(self, filename: str) -> str:
        cache = getattr(shared.opts, 'tagger_hf_cache_dir', Its.hf_cache)
        try:
            return hf_hub_download(
                repo_id=self.repo_id,
                filename=filename,
                cache_dir=cache
            )
        except GatedRepoError as err:
            raise RuntimeError(
                f'{self.name} is only given to those who agree to its '
                f'license. Log in to HuggingFace, ask for access at '
                f'https://huggingface.co/{self.repo_id} and give this '
                f'computer a token of your account: run "hf auth login", or '
                f'set the HF_TOKEN environment variable.') from err

    def load_tags(self) -> None:
        tags_file = self.local[1] if self.local else \
            self.download(self.tags_path)
        self.tags = read_tags(tags_file, self.spec.tags_format)
        self.ratings = []
        self.by_category = {}
        for index, tag in enumerate(self.tags):
            if tag is None:
                continue
            name, category = tag
            if category == RATING:
                self.ratings.append((index, name))
            else:
                self.by_category.setdefault(category, []).append(
                    (index, name))
        self.characters = {
            name for _, name in self.by_category.get(CHARACTER, [])}
        self.series = {
            name for _, name in self.by_category.get(COPYRIGHT, [])}
        self.selected = {}

    @staticmethod
    def arrays(outputs: List[Tuple[int, str]]
               ) -> Tuple[np.ndarray, np.ndarray]:
        """ the numbers and the names of these outputs of the model """
        outputs = sorted(outputs)
        # an object array, so that the names stay python strings
        return (np.array([index for index, _ in outputs], dtype=np.int64),
                np.array([name for _, name in outputs], dtype=object))

    def tag_outputs(self) -> Tuple[np.ndarray, np.ndarray]:
        """ the outputs that are tags, without the categories that the
        setting leaves out """
        skip = frozenset(self.skipped_categories())
        if skip not in self.selected:
            self.selected = {skip: self.arrays([
                output for category, outputs in self.by_category.items()
                if category not in skip for output in outputs])}
        return self.selected[skip]

    def character_tags(self) -> Set[str]:
        return self.characters

    def strict_tags(self) -> Set[str]:
        # The name of a series is as much one thing or another as the name
        # of a character is; the author of the CL Taggers has one threshold
        # for the two.
        return self.characters | self.series

    def own_thresholds_file(self) -> bool:
        return self.metrics_path is not None

    def metrics_file(self) -> Optional[str]:
        if self.metrics_path is None:
            return None
        if not self.local:
            return self.download(self.metrics_path)
        # of a model in a folder of the user: next to its tags, if at all
        folder = os.path.dirname(self.local[1])
        for name in sorted(os.listdir(folder)):
            if name.endswith(METRICS_SUFFIX):
                return os.path.join(folder, name)
        return None

    def own_thresholds(self) -> Optional[Dict[str, float]]:
        """ CL Tagger v2 comes with the threshold that was best for each
        tag when it was tested, and how good the tag was with it. As its
        author does: no threshold below 0.3, and no tags that were right
        too seldom to mean anything. """
        if self.own is None:
            path = self.metrics_file()
            if path is None:
                return None
            if self.tags is None:
                self.load_tags()
            # only these two: other parts of the file are not plain numbers
            with np.load(path, allow_pickle=False) as metrics:
                best = metrics['best_thr'].astype(np.float64)
                score = metrics['best_f1'].astype(np.float64)
            if len(best) != len(self.tags) or len(score) != len(self.tags):
                print(f'{path} is not for the tags of {self.name}')
                return None
            best = np.maximum(best, OWN_MINIMUM)
            # NaN compares as False: such a tag is kept, as its author does
            best[score < OWN_MINIMUM_SCORE] = NEVER
            self.own = {tag[0]: threshold for tag, threshold
                        in zip(self.tags, best.tolist()) if tag is not None}
        return self.own

    def load(self) -> None:
        if self.tags is None:
            self.load_tags()

        if self.local:
            # what else the model file needs has to be next to it
            source = model_file = self.local[0]
        else:
            source = self.repo_id
            print(f'Loading {self.name} model file from {self.repo_id}, '
                  f'{self.model_path}')
            for filename in self.more_files:
                self.download(filename)
            model_file = self.download(self.model_path)
        self.model, device = create_session(model_file, self.exact)
        print(f'Loaded {self.name} model from {source} ({device})')

    def batch_size(self) -> int:
        if self.single_only:
            return 1
        if self.model is not None and \
                isinstance(self.model.get_inputs()[0].shape[0], int):
            return 1
        return max(1, int(getattr(shared.opts, 'tagger_batch_size', 1)))

    def preprocess(self, image: Image.Image) -> np.ndarray:
        spec = self.spec
        size = (spec.size, spec.size)
        # transparent parts become white
        image = dbimutils.fill_transparent(image)

        if spec.fit == 'pad':
            side = max(image.size)
            square = Image.new('RGB', (side, side), spec.pad_color)
            square.paste(image, ((side - image.width) // 2,
                                 (side - image.height) // 2))
            image = square.resize(size, spec.resample)
        elif spec.fit == 'contain':
            scale = spec.size / max(image.size)
            width = max(1, int(image.width * scale))
            height = max(1, int(image.height * scale))
            image = image.resize((width, height), spec.resample)
            square = Image.new('RGB', size, spec.pad_color)
            square.paste(image, ((spec.size - width) // 2,
                                 (spec.size - height) // 2))
            image = square
        else:
            image = image.resize(size, spec.resample)

        pixels = np.asarray(image, dtype=np.float32) / 255
        pixels = (pixels - np.float32(spec.mean)) / np.float32(spec.std)
        if spec.bgr:
            pixels = pixels[:, :, ::-1]
        # height, width, channel -> channel, height, width
        return np.ascontiguousarray(pixels.transpose((2, 0, 1)),
                                    dtype=np.float32)

    def skipped_categories(self) -> Set[str]:
        skip = getattr(shared.opts, 'tagger_skip_categories', DEFAULT_SKIP)
        return {x.strip().lower() for x in str(skip).split(',')}

    def predict(self, batch: np.ndarray, floor=0.0) -> List[Confidences]:
        input_name = self.model.get_inputs()[0].name
        output_name = self.model.get_outputs()[self.spec.output].name
        output = self.model.run([output_name], {input_name: batch})[0]
        output = output.astype(np.float64)
        if self.spec.sigmoid:
            output = 1 / (1 + np.exp(-np.clip(output, -30, 30)))

        rating_rows, rating_names = self.arrays(self.ratings)
        tag_rows, tag_names = self.tag_outputs()
        return [(self.pick(row, rating_rows, rating_names, 0.0),
                 self.pick(row, tag_rows, tag_names, floor))
                for row in output]


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HALF = (0.5, 0.5, 0.5)


def taggers() -> Dict[str, OnnxTagger]:
    """ the taggers of this module, by their name in the api """
    resampling = Image.Resampling
    return {
        'pixai-tagger-v0.9': OnnxTagger(
            'PixAI Tagger v0.9',
            repo_id='deepghs/pixai-tagger-v0.9-onnx',
            model_path='model.onnx',
            tags_path='selected_tags.csv',
            # the outputs are the embedding, the logits and the predictions
            spec=Spec(448, 'stretch', resampling.BILINEAR, HALF, HALF,
                      output=2, sigmoid=False, tags_format='csv'),
            thresholds=(0.3, 0.85),
        ),
        'camie-tagger-v2': OnnxTagger(
            'Camie Tagger v2',
            repo_id='Camais03/camie-tagger-v2',
            model_path='camie-tagger-v2.onnx',
            tags_path='camie-tagger-v2-metadata.json',
            # the second output are the predictions after its refinement
            spec=Spec(512, 'contain', resampling.LANCZOS, IMAGENET_MEAN,
                      IMAGENET_STD, pad_color=(124, 116, 104), output=1,
                      tags_format='camie'),
            # the "macro optimized" one, which its author recommends
            thresholds=(0.49, 0.49),
            floor=NOISY_FLOOR,
        ),
        'cl-tagger-1.02': OnnxTagger(
            'CL Tagger 1.02',
            repo_id='cella110n/cl_tagger',
            model_path='cl_tagger_1_02/model.onnx',
            tags_path='cl_tagger_1_02/tag_mapping.json',
            spec=Spec(448, 'pad', resampling.BICUBIC, HALF, HALF, bgr=True,
                      tags_format='cl'),
            thresholds=(0.55, 0.6),
            floor=NOISY_FLOOR,
        ),
        'cl-tagger-v2': OnnxTagger(
            'CL Tagger v2.01a',
            repo_id='cella110n/cl_tagger_v2',
            model_path='v2_01a/model.onnx',
            tags_path='v2_01a/model_vocabulary.json',
            # as google/siglip2-so400m-patch14-384, which it is made of
            spec=Spec(384, 'stretch', resampling.BILINEAR, HALF, HALF,
                      tags_format='vocabulary'),
            thresholds=(0.5, 0.5),
            floor=NOISY_FLOOR,
            more_files=('v2_01a/model.onnx.data',),
            metrics_path='v2_01a/model_tag_metrics.npz',
        ),
        'joytag': OnnxTagger(
            'JoyTag',
            repo_id='fancyfeast/joytag',
            model_path='model.onnx',
            tags_path='top_tags.txt',
            spec=Spec(448, 'pad', resampling.BICUBIC, CLIP_MEAN, CLIP_STD),
            # it has no category for the characters
            thresholds=(0.4, None),
            # on a video card that calculates with fewer digits its
            # confidences are up to 0.04 off, 0.0002 with this
            exact=True,
        ),
    }


# Which of the taggers a folder of the user holds, by the file with its tags.
# The first that fits: CL Tagger v2 also has a file that ends in
# metadata.json, as the one with the tags of Camie Tagger does.
LOCAL_KINDS = (
    ('cl-tagger-v2', lambda name: name.endswith('vocabulary.json')),
    ('cl-tagger-1.02', lambda name: name == 'tag_mapping.json'),
    ('camie-tagger-v2', lambda name: name.endswith('metadata.json')),
    ('joytag', lambda name: name == 'top_tags.txt'),
)


def is_pixai_csv(path: str) -> bool:
    """ the csv of PixAI Tagger has a column that those of the WD taggers
    do not have """
    try:
        with open(path, encoding='utf-8', newline='') as file:
            return 'ips' in next(csv.reader(file), [])
    except (OSError, UnicodeDecodeError):
        return False


def find_local(folder: str, names: List[str], key: Optional[str] = None
               ) -> Optional[Tuple[str, str]]:
    """ (key of the tagger it is, path of the file with its tags) for the
    files of a folder, None if it is none of the taggers of this module.
    With a key only that tagger is looked for. """
    names = sorted(names)
    tables = [name for name in names if name.endswith('.csv')]
    if key in (None, 'pixai-tagger-v0.9'):
        for name in tables:
            path = os.path.join(folder, name)
            if is_pixai_csv(path):
                return 'pixai-tagger-v0.9', path
    if key is None and tables:
        # a WD tagger, whatever else is in the folder
        return None
    for kind, fits in LOCAL_KINDS:
        if key in (None, kind):
            for name in names:
                if fits(name):
                    return kind, os.path.join(folder, name)
    return None


def local_tagger(name: str, kind: str) -> OnnxTagger:
    """ a tagger for a folder of the user, that works as this kind does """
    family = taggers()[kind]
    return OnnxTagger(name, repo_id='', model_path='', tags_path='',
                      spec=family.spec, thresholds=family.thresholds,
                      floor=family.floor, exact=family.exact,
                      metrics_path=family.metrics_path)


def scan_local(onnx_path, interrogators: Dict[str, Interrogator]) -> None:
    """ Adds the models in the folders of onnx_path to the interrogators: a
    folder with one .onnx file and the file with its tags is a model. """
    for path in sorted(os.scandir(onnx_path), key=lambda x: x.name):
        if not path.is_dir():
            print(f"Warning: {path.path} is not a directory, skipped")
            continue

        names = [x.name for x in os.scandir(path) if x.is_file()]
        onnx_files = [name for name in names if name.endswith('.onnx')]
        if len(onnx_files) != 1:
            print(f"Warning: {path.path} requires exactly one .onnx model, "
                  "skipped")
            continue

        model_file = os.path.join(path.path, onnx_files[0])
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
            if not isinstance(local, OnnxTagger) or                     local.spec != interrogators[kind].spec:
                local = local_tagger(path.name, kind)
                interrogators[path.name] = local
            local.use_local(model_file, tags_file)
            continue

        tables = [name for name in names if name.endswith('.csv')]
        if len(tables) == 0:
            print(f"Warning: {path.path} has no file with the tags of the "
                  "model, skipped")
            continue

        # selected_tags.csv first, then anything that looks like it
        tables.sort(key=lambda k: (k != 'selected_tags.csv',
                                   'tag' not in k.lower(), k))

        if not isinstance(local, WaifuDiffusionInterrogator):
            local = WaifuDiffusionInterrogator(path.name)
            interrogators[path.name] = local

        local.is_hf = False
        local.local_model = model_file
        local.local_tags = os.path.join(path.path, tables[0])
