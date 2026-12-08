""" Interrogator class and subclasses for tagger """
import csv
import os
import sys
from collections import deque
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from re import match as re_match
from threading import Lock
from typing import Tuple, List, Dict, Set, Optional
from PIL import Image, UnidentifiedImageError
from numpy import (
    array, asarray, ascontiguousarray, float32, float64, ndarray, stack)
from tqdm import tqdm
from huggingface_hub import hf_hub_download

from modules import shared
from tagger_neo import settings  # pylint: disable=import-error
from tagger_neo.uiset import (  # pylint: disable=import-error
    CONFIDENCE_FLOOR, BatchItem, Confidences, Entry, IOData, Session)
from . import dbimutils  # pylint: disable=import-error # noqa

Its = settings.InterrogatorSettings

# categories in the selected_tags.csv of the WD taggers
CATEGORY_CHARACTER = 4
CATEGORY_RATING = 9

# threads that read and resize the images of a batch, next to the model
PREPARE_THREADS = min(8, os.cpu_count() or 1)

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


def get_onnxrt_providers(ort, exact=False) -> List:
    """ https://onnxruntime.ai/docs/execution-providers/
    only request providers this onnxruntime build actually has, the plain
    (cpu) onnxruntime package would otherwise warn about CUDA on every load """
    providers = []
    if not use_cpu and 'CUDAExecutionProvider' in \
            ort.get_available_providers():
        # By default onnxruntime doubles what it takes from the video memory
        # each time it runs short, and never gives it back: with batches
        # that went up to all of the memory of the card, for a model that
        # needs a few GB.
        options = {'arena_extend_strategy': 'kSameAsRequested'}
        if gpu_id != 0:
            options['device_id'] = gpu_id
        if exact:
            # Newer video cards calculate with fewer digits (TF32) unless
            # told not to. That is a quarter faster or more, and changes the
            # confidences of most models by 0.002 at most.
            options['use_tf32'] = 0
        providers.append(('CUDAExecutionProvider', options))
    providers.append('CPUExecutionProvider')
    return providers


def uses_gpu(providers: List) -> bool:
    return providers[0] != 'CPUExecutionProvider'


GPU_HINT = (
    'Tagger: this onnxruntime has no CUDA, so the models run on the CPU, '
    'which is many times slower. To use the video card, with the WebUI '
    'closed:\n'
    '  "{python}" -m pip uninstall -y onnxruntime\n'
    '  "{python}" -m pip install onnxruntime-gpu\n'
    'More in the README of the tagger.')
gpu_hint_given = False


def has_idle_gpu(ort) -> bool:
    """ there is a video card with CUDA that this onnxruntime cannot use,
    and the user did not ask for the CPU """
    if use_cpu or 'CUDAExecutionProvider' in ort.get_available_providers():
        return False
    # the WebUI has imported torch: no import here, the tests have none
    torch = sys.modules.get('torch')
    try:
        return torch is not None and bool(torch.cuda.is_available())
    except Exception:  # pylint: disable=broad-except
        return False


def hint_at_gpu(ort) -> None:
    """ once in a run of the WebUI """
    global gpu_hint_given  # pylint: disable=global-statement
    if not gpu_hint_given and has_idle_gpu(ort):
        gpu_hint_given = True
        print(GPU_HINT.format(python=sys.executable))


def create_session(model_path: str, exact=False):
    """ load an onnx model, returns the session and the device it runs on.
    Exact: the video card calculates as the processor does. """
    import onnxruntime as ort
    providers = get_onnxrt_providers(ort, exact)
    hint_at_gpu(ort)

    if uses_gpu(providers) and \
            hasattr(ort, 'preload_dlls') and 'torch' not in sys.modules:
        # onnxruntime-gpu does not ship CUDA and cuDNN: this finds the ones
        # of the nvidia wheels. In the webui torch is imported and has
        # loaded its own already, which onnxruntime then uses.
        try:
            ort.preload_dlls()
        except Exception as err:  # pylint: disable=broad-except
            print(f'Tagger: could not preload the CUDA dlls: {err}')

    # Errors only. The warnings are about how the graph of a model was
    # divided between the video card and the processor, which a user can
    # do nothing about; a CUDA that does not load is an error.
    options = ort.SessionOptions()
    options.log_severity_level = 3
    try:
        session = ort.InferenceSession(model_path, sess_options=options,
                                       providers=providers)
    except Exception:  # pylint: disable=broad-except
        if not exact:
            raise
        # an onnxruntime from before it knew of TF32, which did not use it
        session = ort.InferenceSession(
            model_path, sess_options=options,
            providers=get_onnxrt_providers(ort))
    device = session.get_providers()[0].replace('ExecutionProvider', '')

    if uses_gpu(providers) and device == 'CPU':
        # onnxruntime falls back by itself, with the reason in the log above
        print('Tagger: the CUDA provider of onnxruntime could not be '
              'used, running on the CPU instead. onnxruntime-gpu needs the '
              'CUDA and cuDNN versions it was built for.')

    return session, device


class Interrogator:
    """ Interrogator class for tagger. It holds the model, which is shared;
    what is asked and the results are in the Session of the caller. """

    # The thresholds the author of the model gives, for general and for
    # character tags. None where there is none, or nothing is known.
    thresholds: Optional[Tuple[float, Optional[float]]] = None

    # Tags with less confidence than this are not kept: not in the result
    # and not in db.json. Some models give every tag they know 0.05 or
    # more, and have a higher one.
    floor = CONFIDENCE_FLOOR

    # The video card calculates as the processor does, for a model that
    # gives other confidences if it does not.
    exact = False

    def __init__(self, name: str) -> None:
        self.name = name
        self.model = None
        self.tags = None
        self.load_lock = Lock()
        # set when the model turned out not to take several images at once
        self.single_only = False

    def ensure_loaded(self) -> None:
        """ load the model if needed; the threads that prepare the images of
        a batch all ask for it """
        with self.load_lock:
            if self.model is None:
                self.load()

    def batch_size(self) -> int:
        """ the number of images the model is given at once """
        return 1

    def preprocess(self, image: Image) -> ndarray:
        """ an image as the model wants it, without the batch dimension """
        raise NotImplementedError()

    def predict(self, batch: ndarray, floor=0.0) -> List[Confidences]:
        """ run the model on preprocessed images; tags with a confidence
        below the floor are left out """
        raise NotImplementedError()

    @staticmethod
    def pick(row: ndarray, rows: ndarray, names: ndarray,
             floor: float) -> Dict[str, float]:
        """ {name: confidence} of these rows of the output for one image.
        Some models have a hundred thousand tags, of which a few dozen say
        something about an image: they are left out here, before there is
        a name and a python float for each. """
        values = row[rows]
        if floor > 0:
            keep = values >= floor
            values = values[keep]
            names = names[keep]
        # plain python floats: numpy scalars can not be written to db.json
        return dict(zip(names.tolist(), values.tolist()))

    def predict_all(self, arrays: List[ndarray], floor=0.0
                    ) -> List[Confidences]:
        """ predict(), that falls back to one image at a time """
        if len(arrays) > 1 and not self.single_only:
            # the last images of a directory, filled up to a whole batch: a
            # model that gets the same number each time needs less memory
            fill = [arrays[-1]] * (self.batch_size() - len(arrays))
            try:
                return self.predict(
                    stack(arrays + fill), floor)[:len(arrays)]
            except Exception as err:  # pylint: disable=broad-except
                print(f'Tagger: {self.name} failed on {len(arrays)} '
                      f'images at once, continuing one by one: {err}')
                self.single_only = True
        return [self.predict(stack([x]), floor)[0] for x in arrays]

    def interrogate(self, image: Image, floor=0.0) -> Confidences:
        """ the confidences of the ratings and tags for one image """
        self.ensure_loaded()
        return self.predict(stack([self.preprocess(image)]), floor)[0]

    def load_tags(self) -> None:
        """ load the tag names; cheap, and enough to filter cached results """
        raise NotImplementedError()

    def load(self) -> None:
        raise NotImplementedError()

    def character_tags(self) -> Set[str]:
        """ the tags that name a character, if the model knows """
        return set()

    def strict_tags(self) -> Set[str]:
        """ the tags that the threshold for character tags is for """
        return self.character_tags()

    def own_thresholds(self) -> Optional[Dict[str, float]]:
        """ a threshold for each tag, if the model comes with them """
        return None

    def own_thresholds_file(self) -> bool:
        """ whether it could have them, without looking for the file """
        return False

    def unload(self) -> bool:
        unloaded = False

        if self.model is not None:
            del self.model
            self.model = None
            unloaded = True
            print(f'Unloaded {self.name}')

        self.tags = None

        return unloaded

    @staticmethod
    def open_image(data: bytes, path) -> Optional[Image.Image]:
        """ an image from the contents of its file, None if it is not one """
        try:
            return Image.open(BytesIO(data))
        except UnidentifiedImageError:
            # just in case, user has mysterious file...
            print(f'{path} is not a supported image type')
        except (ValueError, OSError) as err:
            print(f'{path} is not readable: {err}')
        return None

    def prepare_filters(self, session: Session) -> None:
        """ character tags have their own threshold, also for results that
        come from db.json without the model being loaded """
        if self.tags is None:
            self.load_tags()
        query = session.query
        query.character_tags.update(self.character_tags())
        query.strict_tags.update(self.strict_tags())
        own = None
        if getattr(shared.opts, 'tagger_own_thresholds', True):
            own = self.own_thresholds()
        if own is None:
            query.own_thresholds.pop(self.name, None)
        else:
            query.own_thresholds[self.name] = own

    def interrogate_image(self, image: Image, session: Session) -> None:
        """ a single image from the ui """
        query = session.query
        query.start(session.cumulative)
        self.prepare_filters(session)

        # When drag-dropping an image there is no path, so it is known by
        # its pixels
        key = (IOData.get_bytes_hash(image.tobytes()), self.name)
        result = query.cached_single(key)
        if result is None:
            result = self.interrogate(image, self.floor)
            query.store_single(key, result)
            if session.unload_after:
                self.unload()

        query.entries[key + ('',)] = Entry('', None, *result)
        session.output = query.finalize()

    def prepare_image(self, item: BatchItem, session: Session):
        """ Everything for an image of a batch that does not need the model.
        Runs in a worker thread. Returns None if the image can not be read,
        else what identifies the file, and the preprocessed image if it has
        to go to the model.

        A file with the size and time it had before is not read at all, and
        only an image that was not interrogated before is decoded. """
        query = session.query
        try:
            stat = item.path.stat()
            known = query.images.get(item.rel)
            data = None
            if known is not None and known[:2] == (stat.st_size,
                                                   stat.st_mtime_ns):
                digest = known[2]
            else:
                data = item.path.read_bytes()
                digest = IOData.get_bytes_hash(data)
            identity = (stat.st_size, stat.st_mtime_ns, digest)

            if query.cached(digest, self.name) is not None:
                return identity, None

            if data is None:
                data = item.path.read_bytes()
            image = self.open_image(data, item.path)
            if image is None:
                return None
            self.ensure_loaded()
            return identity, self.preprocess(image)
        except OSError as err:
            # also truncated or otherwise broken image files
            print(f'{item.path} could not be read: {err}')
            return None

    def batch_interrogate(self, session: Session, progress=None) -> None:
        """ Interrogate all images in the input list. Worker threads read and
        resize the images, this thread hands them to the model and stores
        the results in the order of the list.

        progress(done, total) is called along the way; setting
        session.interrupted ends it with the images done so far. """
        query = session.query
        paths = session.io.paths
        query.start(session.cumulative)
        self.prepare_filters(session)
        session.interrupted = False

        verb = getattr(shared.opts, 'tagger_verbose', True)
        total = len(paths)
        done = 0

        # images waiting for the model: (item, sha256, array)
        waiting = []

        def add(item: BatchItem, digest: str, result: Confidences) -> None:
            path = str(item.path.absolute())
            query.entries[(digest, self.name, path)] = Entry(
                path, item.tags_file, *result)

        with ThreadPoolExecutor(PREPARE_THREADS) as pool, \
                tqdm(total=total, disable=verb, desc='Tags') as bar:

            def advance(count: int) -> None:
                nonlocal done
                done += count
                bar.update(count)
                if progress is not None:
                    progress(done, total)

            def flush() -> None:
                if not waiting:
                    return
                results = self.predict_all([x[2] for x in waiting],
                                           self.floor)
                for (item, digest, _), result in zip(waiting, results):
                    query.store(digest, self.name, result)
                    add(item, digest, result)
                advance(len(waiting))
                waiting.clear()

            prepared = deque()
            submitted = 0
            while not session.interrupted:
                # stay ahead of the model, without holding all images of a
                # large directory in memory
                ahead = PREPARE_THREADS + 2 * self.batch_size()
                while submitted < total and len(prepared) < ahead:
                    prepared.append((paths[submitted], pool.submit(
                        self.prepare_image, paths[submitted], session)))
                    submitted += 1
                if not prepared:
                    break

                item, future = prepared.popleft()
                got = future.result()
                if got is None:
                    advance(1)
                    continue

                identity, array = got
                digest = identity[2]
                if query.images.get(item.rel) != identity:
                    query.images[item.rel] = identity
                    query.had_new = True

                result = query.cached(digest, self.name)
                if result is not None:
                    # interrogated before, or the same file as another one
                    add(item, digest, result)
                    advance(1)
                else:
                    waiting.append((item, digest, array))
                    if len(waiting) >= self.batch_size():
                        flush()
            flush()
            for _, future in prepared:
                future.cancel()

        if session.unload_after:
            self.unload()

        query.write_json()
        session.output = query.finalize()
        if session.interrupted:
            ratings, tags, lost, info = session.output
            session.output = (ratings, tags, lost, (
                f'Interrupted after {done} of {total} images. ') + info)


class WaifuDiffusionInterrogator(Interrogator):
    """ Interrogator for Waifu Diffusion models """
    # those of the demo of SmilingWolf
    thresholds = (0.35, 0.85)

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
        # the outputs of the model that are ratings and those that are tags,
        # with their names
        self.rating_rows: Optional[ndarray] = None
        self.tag_rows: Optional[ndarray] = None
        self.rating_names: Optional[ndarray] = None
        self.tag_names: Optional[ndarray] = None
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

        with open(tags_path, encoding='utf-8', newline='') as file:
            self.tags = list(csv.DictReader(file))
        names = [row['name'] for row in self.tags]
        if self.tags and 'category' in self.tags[0]:
            category = [int(row['category']) for row in self.tags]
        else:
            # first 4 items are for rating (general, sensitive, questionable,
            # explicit)
            category = [CATEGORY_RATING] * 4 + [0] * (len(names) - 4)
        is_rating = array(category) == CATEGORY_RATING
        self.rating_rows = is_rating.nonzero()[0]
        self.tag_rows = (~is_rating).nonzero()[0]
        # object arrays, so that the names stay python strings
        self.rating_names = array(names, dtype=object)[self.rating_rows]
        self.tag_names = array(names, dtype=object)[self.tag_rows]
        self.characters = {n for n, c in zip(names, category)
                           if c == CATEGORY_CHARACTER}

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

    def batch_size(self) -> int:
        if self.single_only:
            return 1
        if self.model is not None and \
                isinstance(self.model.get_inputs()[0].shape[0], int):
            # the v2 models take one image, the v3 models any number
            return 1
        return max(1, int(getattr(shared.opts, 'tagger_batch_size', 1)))

    def preprocess(self, image: Image) -> ndarray:
        # As the demo of the models does. Thanks, SmilingWolf!
        # https://huggingface.co/spaces/SmilingWolf/wd-tagger/blob/main/app.py
        _, height, _, _ = self.model.get_inputs()[0].shape

        # alpha to white
        image = dbimutils.fill_transparent(image)
        image = dbimutils.pad_to_square(image)
        if image.size != (height, height):
            image = image.resize((height, height), Image.Resampling.BICUBIC)

        # the models want blue, green, red and values from 0 to 255
        return ascontiguousarray(asarray(image, dtype=float32)[:, :, ::-1])

    def predict(self, batch: ndarray, floor=0.0) -> List[Confidences]:
        input_name = self.model.get_inputs()[0].name
        label_name = self.model.get_outputs()[0].name
        confidences = self.model.run([label_name], {input_name: batch})[0]
        return [(self.pick(row, self.rating_rows, self.rating_names, 0.0),
                 self.pick(row, self.tag_rows, self.tag_names, floor))
                for row in confidences.astype(float64)]
