""" Interrogator class and subclasses for tagger """
import os
import sys
import json
from re import match as re_match
from typing import Tuple, List, Dict, Set, Optional
from pandas import read_csv
from PIL import Image, UnidentifiedImageError
from numpy import asarray, float32, expand_dims, exp
from tqdm import tqdm
from huggingface_hub import hf_hub_download

from modules import shared
from tagger_neo import settings  # pylint: disable=import-error
from tagger_neo.uiset import QData, IOData  # pylint: disable=import-error
from . import dbimutils  # pylint: disable=import-error # noqa

Its = settings.InterrogatorSettings

# categories in the selected_tags.csv of the WD taggers
CATEGORY_CHARACTER = 4
CATEGORY_RATING = 9

# select a device to process
# Forge Neo has no --use-cpu option, so it may be absent
_use_cpu_opt = getattr(shared.cmd_opts, 'use_cpu', None) or []
use_cpu = ('all' in _use_cpu_opt) or ('interrogate' in _use_cpu_opt)
gpu_id = 0

_device_ids = getattr(shared.cmd_opts, 'additional_device_ids', None)
if _device_ids is not None:
    m = re_match(r'([cg])pu:(\d+)$', _device_ids)
    if m is None:
        raise ValueError('--additional-device-ids is not cpu:<nr> or gpu:<nr>')
    if m.group(1) == 'c':
        use_cpu = True
    else:
        gpu_id = int(m.group(2))


def get_onnxrt_providers(ort) -> List:
    """ https://onnxruntime.ai/docs/execution-providers/
    only request providers this onnxruntime build actually has, the plain
    (cpu) onnxruntime package would otherwise warn about CUDA on every load """
    providers = []
    if not use_cpu and 'CUDAExecutionProvider' in \
            ort.get_available_providers():
        if gpu_id == 0:
            # the default; with options onnxruntime logs a warning about
            # plugin devices on every load
            providers.append('CUDAExecutionProvider')
        else:
            providers.append(('CUDAExecutionProvider', {'device_id': gpu_id}))
    providers.append('CPUExecutionProvider')
    return providers


def create_session(model_path: str):
    """ load an onnx model, returns the session and the device it runs on """
    import onnxruntime as ort
    providers = get_onnxrt_providers(ort)

    if providers[0] != 'CPUExecutionProvider' and \
            hasattr(ort, 'preload_dlls') and 'torch' not in sys.modules:
        # onnxruntime-gpu does not ship CUDA and cuDNN: this finds the ones
        # of the nvidia wheels. In the webui torch is imported and has
        # loaded its own already, which onnxruntime then uses.
        try:
            ort.preload_dlls()
        except Exception as err:  # pylint: disable=broad-except
            print(f'WD14 tagger: could not preload the CUDA dlls: {err}')

    session = ort.InferenceSession(model_path, providers=providers)
    device = session.get_providers()[0].replace('ExecutionProvider', '')

    if providers[0] != 'CPUExecutionProvider' and device == 'CPU':
        # onnxruntime falls back by itself, with the reason in the log above
        print('WD14 tagger: the CUDA provider of onnxruntime could not be '
              'used, running on the CPU instead. onnxruntime-gpu needs the '
              'CUDA and cuDNN versions it was built for.')

    return session, device


class Interrogator:
    """ Interrogator class for tagger """
    # the raw input and output.
    # set by the ui right before each interrogation
    input = {
        "cumulative": False,
        "unload_after": False,
    }
    # the last result, for the search field to filter
    output = None

    @staticmethod
    def load_image(path: str) -> Image:
        try:
            return Image.open(path)
        except FileNotFoundError:
            print(f'${path} not found')
        except UnidentifiedImageError:
            # just in case, user has mysterious file...
            print(f'${path} is not a  supported image type')
        except ValueError:
            print(f'${path} is not readable or StringIO')
        return None

    def __init__(self, name: str) -> None:
        self.name = name
        self.model = None
        self.tags = None

    def load_tags(self) -> None:
        """ load the tag names; cheap, and enough to filter cached results """
        raise NotImplementedError()

    def load(self) -> None:
        raise NotImplementedError()

    def character_tags(self) -> Set[str]:
        """ the tags that name a character, if the model knows """
        return set()

    def unload(self) -> bool:
        unloaded = False

        if self.model is not None:
            del self.model
            self.model = None
            unloaded = True
            print(f'Unloaded {self.name}')

        self.tags = None

        return unloaded

    def prepare_filters(self) -> None:
        """ character tags have their own threshold, also for results that
        come from db.json without the model being loaded """
        if self.tags is None:
            self.load_tags()
        QData.character_tags.update(self.character_tags())

    def interrogate_image(self, image: Image) -> None:
        sha = IOData.get_bytes_hash(image.tobytes())
        QData.clear(1 - Interrogator.input["cumulative"])
        self.prepare_filters()

        fi_key = sha + self.name
        count = 0

        if fi_key in QData.query:
            # this file was already queried for this interrogator.
            QData.single_data(fi_key)
        else:
            # single process
            count += 1
            data = ('', '', fi_key) + self.interrogate(image)
            # When drag-dropping an image, the path [0] is not known
            if Interrogator.input["unload_after"]:
                self.unload()

            QData.apply_filters(data)

        for got in QData.in_db.values():
            QData.apply_filters(got)

        Interrogator.output = QData.finalize(count)

    def batch_interrogate_image(self, index: int) -> None:
        # if outputpath is '', no tags file will be written
        if len(IOData.paths[index]) == 5:
            path, out_path, output_dir, image_hash, image = IOData.paths[index]
        elif len(IOData.paths[index]) == 4:
            path, out_path, output_dir, image_hash = IOData.paths[index]
            image = Interrogator.load_image(path)
            # should work, we queried before to get the image_hash
        else:
            path, out_path, output_dir = IOData.paths[index]
            image = Interrogator.load_image(path)
            if image is None:
                return

            image_hash = IOData.get_bytes_hash(image.tobytes())
            IOData.paths[index].append(image_hash)
            if getattr(shared.opts, 'tagger_store_images', False):
                IOData.paths[index].append(image)

            if output_dir:
                output_dir.mkdir(0o755, True, True)
                # next iteration we don't need to create the directory
                IOData.paths[index][2] = ''
        QData.image_dups[image_hash].add(path)

        abspath = str(path.absolute())
        fi_key = image_hash + self.name

        if fi_key in QData.query:
            # this file was already queried for this interrogator.
            i = QData.get_index(fi_key, abspath)
            # this file was already queried and stored
            QData.in_db[i] = (abspath, out_path, '', {}, {})
        else:
            data = (abspath, out_path, fi_key) + self.interrogate(image)
            # also the tags can indicate that the image is a duplicate
            no_floats = sorted(filter(lambda x: not isinstance(x[0], float),
                                      data[3].items()), key=lambda x: x[0])
            sorted_tags = ','.join(f'({k},{v:.1f})' for (k, v) in no_floats)
            QData.image_dups[sorted_tags].add(abspath)
            QData.apply_filters(data)
            QData.had_new = True

    def batch_interrogate(self) -> None:
        """ Interrogate all images in the input list """
        QData.clear(1 - Interrogator.input["cumulative"])
        self.prepare_filters()

        verb = getattr(shared.opts, 'tagger_verbose', True)
        count = len(QData.query)

        for i in tqdm(range(len(IOData.paths)), disable=verb, desc='Tags'):
            self.batch_interrogate_image(i)

        if Interrogator.input["unload_after"]:
            self.unload()

        count = len(QData.query) - count
        Interrogator.output = QData.finalize_batch(count)

    def interrogate(
        self,
        image: Image
    ) -> Tuple[
        Dict[str, float],  # rating confidences
        Dict[str, float]  # tag confidences
    ]:
        raise NotImplementedError()


class WaifuDiffusionInterrogator(Interrogator):
    """ Interrogator for Waifu Diffusion models """
    def __init__(
        self,
        name: str,
        model_path='model.onnx',
        tags_path='selected_tags.csv',
        repo_id=None,
        is_hf=True,
    ) -> None:
        super().__init__(name)
        self.repo_id = repo_id
        self.model_path = model_path
        self.tags_path = tags_path
        self.local_model = None
        self.local_tags = None
        self.is_hf = is_hf
        # row numbers in self.tags of the ratings, and names of characters
        self.rating_rows: Optional[Set[int]] = None
        self.characters: Set[str] = set()

    def download(self, filename: str) -> str:
        """ path of a file of the model, fetched from huggingface if needed """
        cache = getattr(shared.opts, 'tagger_hf_cache_dir', Its.hf_cache)
        return hf_hub_download(
            repo_id=self.repo_id,
            filename=filename,
            cache_dir=cache)

    def load_tags(self) -> None:
        if self.is_hf:
            tags_path = self.download(self.tags_path)
        else:
            tags_path = self.local_tags

        self.tags = read_csv(tags_path)
        if 'category' in self.tags:
            category = self.tags['category'].tolist()
            self.rating_rows = {i for i, c in enumerate(category)
                                if c == CATEGORY_RATING}
            self.characters = {
                str(n) for n, c in zip(self.tags['name'].tolist(), category)
                if c == CATEGORY_CHARACTER}
        else:
            # first 4 items are for rating (general, sensitive, questionable,
            # explicit)
            self.rating_rows = set(range(4))
            self.characters = set()

    def character_tags(self) -> Set[str]:
        return self.characters

    def load(self) -> None:
        if self.tags is None:
            self.load_tags()

        if self.is_hf:
            print(f"Loading {self.name} model file from {self.repo_id}, "
                  f"{self.model_path}")
            model_path = self.download(self.model_path)
        else:
            model_path = self.local_model

        self.model, device = create_session(model_path)
        print(f'Loaded {self.name} model from '
              f'{self.repo_id or model_path} ({device})')

    def interrogate(
        self,
        image: Image
    ) -> Tuple[
        Dict[str, float],  # rating confidences
        Dict[str, float]  # tag confidences
    ]:
        # init model
        if self.model is None:
            self.load()

        # code for converting the image and running the model is taken from the
        # link below. thanks, SmilingWolf!
        # https://huggingface.co/spaces/SmilingWolf/wd-v1-4-tags/blob/main/app.py

        # convert an image to fit the model
        _, height, _, _ = self.model.get_inputs()[0].shape

        # alpha to white
        image = dbimutils.fill_transparent(image)

        image = asarray(image)
        # PIL RGB to OpenCV BGR
        image = image[:, :, ::-1]

        image = dbimutils.make_square(image, height)
        image = dbimutils.smart_resize(image, height)
        image = image.astype(float32)
        image = expand_dims(image, 0)

        # evaluate model
        input_name = self.model.get_inputs()[0].name
        label_name = self.model.get_outputs()[0].name
        confidences = self.model.run([label_name], {input_name: image})[0]

        ratings = {}
        tags = {}
        # plain python floats: numpy scalars can not be written to db.json
        for i, (name, conf) in enumerate(zip(self.tags['name'].tolist(),
                                             confidences[0])):
            if i in self.rating_rows:
                ratings[name] = float(conf)
            else:
                tags[name] = float(conf)

        return ratings, tags


class MLDanbooruInterrogator(Interrogator):
    """ Interrogator for the MLDanbooru model. """
    def __init__(
        self,
        name: str,
        repo_id: str,
        model_path: str,
        tags_path='classes.json',
    ) -> None:
        super().__init__(name)
        self.model_path = model_path
        self.tags_path = tags_path
        self.repo_id = repo_id

    def download(self, filename: str) -> str:
        cache = getattr(shared.opts, 'tagger_hf_cache_dir', Its.hf_cache)
        return hf_hub_download(
            repo_id=self.repo_id,
            filename=filename,
            cache_dir=cache
        )

    def load_tags(self) -> None:
        with open(self.download(self.tags_path), 'r',
                  encoding='utf-8') as filen:
            self.tags = json.load(filen)

    def load(self) -> None:
        if self.tags is None:
            self.load_tags()

        print(f"Loading {self.name} model file from {self.repo_id}")
        model_path = self.download(self.model_path)

        self.model, device = create_session(model_path)
        print(f'Loaded {self.name} model from {model_path} ({device})')

    def interrogate(
        self,
        image: Image
    ) -> Tuple[
        Dict[str, float],  # rating confidents
        Dict[str, float]  # tag confidents
    ]:
        # init model
        if self.model is None:
            self.load()

        image = dbimutils.fill_transparent(image)
        image = dbimutils.resize(image, 448)  # TODO CUSTOMIZE

        x = asarray(image, dtype=float32) / 255
        # HWC -> 1CHW
        x = x.transpose((2, 0, 1))
        x = expand_dims(x, 0)

        input_ = self.model.get_inputs()[0]
        output = self.model.get_outputs()[0]
        # evaluate model
        y, = self.model.run([output.name], {input_.name: x})

        # Softmax
        y = 1 / (1 + exp(-y))

        tags = {tag: float(conf) for tag, conf in zip(self.tags, y.flatten())}
        return {}, tags
