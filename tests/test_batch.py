""" A directory of images through a small stand-in for a WD tagger model. """
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from modules import shared  # pylint: disable=import-error

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import onnxruntime  # noqa: F401 pylint: disable=unused-import
except ImportError:
    onnx = None

from tagger_neo import interrogator as it_module
from tagger_neo.interrogator import WaifuDiffusionInterrogator
from tagger_neo import dbimutils
from tagger_neo.uiset import CONFIDENCE_FLOOR, EXISTING, IOData, Session

NAMES = ['general', 'sensitive', 'questionable', 'explicit', '1girl',
         'long_hair', 'solo', '^_^', 'jeanne_d\'arc_(fate)', 'hatsune_miku']
CATEGORIES = [9, 9, 9, 9, 0, 0, 0, 0, 4, 4]


def make_model(folder: Path, batch) -> None:
    """ a model in the format of the WD taggers: the confidences depend on
    the color in the middle of the image. (Not on the mean of the whole
    image: a float32 sum of that many values differs with the number of
    images and the machine.) batch is 1 as for the v2 models, or a name as
    for the v3 models, that take any number of images. """
    rng = np.random.default_rng(1)
    weights = (rng.standard_normal((3, len(NAMES))) * 0.02).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node('Slice', ['input', 'starts', 'ends', 'axes'],
                             ['middle']),
            helper.make_node('ReduceMean', ['middle'], ['mean'], axes=[1, 2],
                             keepdims=0),
            helper.make_node('MatMul', ['mean', 'weights'], ['logits']),
            helper.make_node('Sigmoid', ['logits'], ['output']),
        ],
        'stand-in',
        [helper.make_tensor_value_info(
            'input', TensorProto.FLOAT, [batch, 448, 448, 3])],
        [helper.make_tensor_value_info(
            'output', TensorProto.FLOAT, [batch, len(NAMES)])],
        [numpy_helper.from_array(weights, 'weights'),
         numpy_helper.from_array(np.array([223, 223], np.int64), 'starts'),
         numpy_helper.from_array(np.array([225, 225], np.int64), 'ends'),
         numpy_helper.from_array(np.array([1, 2], np.int64), 'axes')],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    folder.mkdir(parents=True)
    onnx.save(model, str(folder / 'model.onnx'))
    rows = ''.join(f'{i},"{name}",{category},1\n' for i, (name, category)
                   in enumerate(zip(NAMES, CATEGORIES)))
    (folder / 'selected_tags.csv').write_text(
        'tag_id,name,category,count\n' + rows, encoding='utf-8')


def local_interrogator(folder: Path) -> WaifuDiffusionInterrogator:
    model = WaifuDiffusionInterrogator(folder.name, is_hf=False)
    model.local_model = str(folder / 'model.onnx')
    model.local_tags = str(folder / 'selected_tags.csv')
    return model


@unittest.skipIf(onnx is None, 'needs the onnx and onnxruntime packages')
class BatchTest(unittest.TestCase):
    COUNT = 11

    @classmethod
    def setUpClass(cls):
        # the same on every machine
        it_module.use_cpu = True
        cls.tmp = tempfile.TemporaryDirectory()  # pylint: disable=R1732
        root = Path(cls.tmp.name)
        make_model(root / 'any-batch', 'batch')
        make_model(root / 'one-image', 1)
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        shared.opts.reset()
        shared.opts.tagger_weighted_tags_files = True
        self.images = self.root / self.id().rsplit('.', 1)[-1]
        self.images.mkdir()
        rng = np.random.default_rng(2)
        for i in range(self.COUNT):
            color = (rng.random(3) * 255).astype('uint8')
            pixels = np.zeros((90 + 10 * i, 120, 3), 'uint8') + color
            Image.fromarray(pixels).save(self.images / f'{i:02}.png')
        self.model = local_interrogator(self.root / 'any-batch')

    def tearDown(self):
        self.model.unload()

    def interrogate(self, session=None, model=None, existing=EXISTING[0],
                    keep_files=False, progress=None, **settings):
        """ the directory as the Interrogate button does it; returns the
        session and the contents of the tags files """
        session = session or Session()
        if not keep_files:
            for file in self.images.glob('*.txt'):
                file.unlink()
        session.query.update_settings(
            0.0, 0.0, 0.0, settings.pop('char_first', False),
            settings.pop('add_rating', False), settings)
        session.io.update(str(self.images), '', True, existing)
        self.assertEqual(session.io.err, set())
        (model or self.model).batch_interrogate(session, progress)
        files = {file.stem: file.read_text(encoding='utf-8')
                 for file in sorted(self.images.glob('*.txt'))}
        return session, files

    @staticmethod
    def weights(text: str) -> dict:
        pairs = (tag[1:-1].rsplit(':', 1) for tag in text.split(', '))
        return {name: float(weight) for name, weight in pairs}

    def one_by_one(self, stem: str) -> dict:
        image = Image.open(self.images / f'{stem}.png')
        tags = self.model.interrogate(image)[1]
        return {name.replace('_', ' ') if name != '^_^' else name: conf
                for name, conf in tags.items() if conf >= CONFIDENCE_FLOOR}

    def test_batches_give_the_result_of_single_images(self):
        shared.opts.tagger_batch_size = 4
        calls = []
        predict = self.model.predict
        self.model.predict = lambda batch, floor=0: (calls.append(len(batch)),
                                            predict(batch, floor))[1]
        session, files = self.interrogate()
        # 11 images; the last three are filled up to a batch
        self.assertEqual(calls, [4, 4, 4])
        self.assertEqual(len(files), self.COUNT)

        for stem, text in files.items():
            expected = self.one_by_one(stem)
            got = self.weights(text)
            self.assertEqual(set(got), set(expected))
            for name, conf in expected.items():
                self.assertAlmostEqual(got[name], conf, places=5)

        # what is shown is the average over the images
        tags = session.output[1]
        mean = sum(self.weights(text)['hatsune miku']
                   for text in files.values()) / self.COUNT
        self.assertAlmostEqual(tags['hatsune miku'], mean, places=5)

    def test_model_that_takes_one_image(self):
        shared.opts.tagger_batch_size = 4
        model = local_interrogator(self.root / 'one-image')
        calls = []
        predict = model.predict
        model.predict = lambda batch, floor=0: (calls.append(len(batch)),
                                       predict(batch, floor))[1]
        _, files = self.interrogate(model=model)
        model.unload()
        self.assertEqual(calls, [1] * self.COUNT)
        # known from the model, not from a failed attempt
        self.assertFalse(model.single_only)
        self.assertEqual(len(files), self.COUNT)

    def test_falls_back_to_single_images(self):
        shared.opts.tagger_batch_size = 4
        predict = self.model.predict

        def fails_on_batches(batch, floor=0):
            if len(batch) > 1:
                raise RuntimeError('out of memory')
            return predict(batch, floor)
        self.model.predict = fails_on_batches
        _, files = self.interrogate()
        self.assertTrue(self.model.single_only)
        self.assertEqual(len(files), self.COUNT)
        self.assertEqual(self.model.batch_size(), 1)

    def test_identical_and_unreadable_images(self):
        Image.open(self.images / '03.png').save(self.images / '03_copy.png')
        (self.images / 'broken.png').write_bytes(b'not an image')
        session, files = self.interrogate()
        self.assertEqual(len(files), self.COUNT + 1)
        self.assertNotIn('broken', files)
        self.assertIn('03_copy', files)
        self.assertIn(str(self.images / '03_copy.png'),
                      session.query.get_image_dups())

        # again, now everything is known from the first run
        self.model.predict = None
        _, again = self.interrogate(session=session)
        self.assertEqual(again, files)

    def test_characters_first_and_rating(self):
        _, files = self.interrogate(char_first=True, add_rating=True)
        for text in files.values():
            names = list(self.weights(text))
            self.assertEqual(set(names[:2]),
                             {'hatsune miku', "jeanne d'arc (fate)"})
            self.assertIn(names[-1], NAMES[:4])

    def test_database_spares_the_model(self):
        shared.opts.tagger_auto_serde_json = True
        _, files = self.interrogate()
        self.assertTrue((self.images / 'db.json').is_file())
        self.model.unload()

        # another session, as after a restart: no model, no file is read
        self.model.load = None
        read = []
        get_bytes_hash = IOData.get_bytes_hash
        IOData.get_bytes_hash = staticmethod(
            lambda data: (read.append(1), get_bytes_hash(data))[1])
        try:
            _, again = self.interrogate()
            self.assertEqual(again, files)
            self.assertEqual(read, [])

            # a changed file is read again, and found by its contents
            os.utime(self.images / '02.png', (1, 1))
            _, again = self.interrogate()
            self.assertEqual(again, files)
            self.assertEqual(read, [1])
        finally:
            IOData.get_bytes_hash = get_bytes_hash

    def test_database_of_the_original_is_replaced(self):
        shared.opts.tagger_auto_serde_json = True
        db = self.images / 'db.json'
        db.write_text('{"query": {}, "tag": [], "rating": []}',
                      encoding='utf-8')
        session, files = self.interrogate()
        self.assertEqual(len(files), self.COUNT)
        self.assertEqual(session.query.err, set())
        self.assertIn('"version": 2', db.read_text(encoding='utf-8'))

    def test_skip_images_that_have_a_tags_file(self):
        (self.images / '00.txt').write_text('my own tags', encoding='utf-8')
        session, files = self.interrogate(existing=EXISTING[1],
                                          keep_files=True)
        self.assertEqual(files['00'], 'my own tags')
        self.assertEqual(len(files), self.COUNT)
        self.assertEqual(session.io.skipped, 1)
        self.assertEqual(len(session.query.entries), self.COUNT - 1)

        session, _ = self.interrogate(existing=EXISTING[1], keep_files=True)
        self.assertEqual(session.io.skipped, self.COUNT)
        self.assertEqual(session.io.paths, [])

    def test_append_to_a_tags_file(self):
        (self.images / '00.txt').write_text('my own tags', encoding='utf-8')
        _, files = self.interrogate(existing=EXISTING[2], keep_files=True)
        self.assertRegex(files['00'], r'^my own tags, \(.+:0\.\d+\), ')

    def test_progress_and_interrupt(self):
        seen = []
        session = Session()

        def progress(done, total):
            seen.append((done, total))
            if done == 4:
                session.interrupted = True
        _, files = self.interrogate(session=session, progress=progress)
        self.assertEqual(seen, [(i, self.COUNT) for i in range(1, 5)])
        # what was done is kept and written
        self.assertEqual(len(files), 4)
        self.assertIn('Interrupted after 4 of 11 images', session.output[3])

        # the next one is not interrupted, and has four of them already
        calls = []
        predict = self.model.predict
        self.model.predict = lambda batch, floor=0: (calls.append(len(batch)),
                                            predict(batch, floor))[1]
        _, files = self.interrogate(session=session)
        self.assertEqual(len(files), self.COUNT)
        self.assertEqual(len(calls), self.COUNT - 4)

    def test_combine_interrogations(self):
        session, _ = self.interrogate()
        first = session.output[1]['hatsune miku']
        other = local_interrogator(self.root / 'one-image')
        session.cumulative = True
        self.interrogate(session=session, model=other)
        other.unload()
        self.assertEqual(len(session.query.entries), 2 * self.COUNT)
        # the same weights in both models: the average stays what it was
        self.assertAlmostEqual(session.output[1]['hatsune miku'], first,
                               places=5)
        session.cumulative = False
        self.interrogate(session=session)
        self.assertEqual(len(session.query.entries), self.COUNT)

    def test_single_image(self):
        image = Image.open(self.images / '03.png')
        session = Session()
        session.query.update_settings(0.0, 0.0, 0.0, False, False, {})
        self.model.interrogate_image(image, session)
        tags = session.output[1]
        self.assertEqual(set(tags), set(self.one_by_one('03')))

        # the same image again does not need the model
        self.model.predict = None
        self.model.interrogate_image(image, session)
        self.assertEqual(session.output[1], tags)
        self.assertEqual(list(self.images.glob('*.txt')), [])


class ImageTest(unittest.TestCase):
    def test_transparency_becomes_white(self):
        pixels = np.zeros((4, 4, 4), 'uint8')
        pixels[:2] = (255, 0, 0, 255)
        image = dbimutils.fill_transparent(Image.fromarray(pixels, 'RGBA'))
        self.assertEqual(image.mode, 'RGB')
        self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(image.getpixel((0, 3)), (255, 255, 255))

        palette = Image.fromarray(pixels, 'RGBA').convert(
            'P', palette=Image.Palette.ADAPTIVE)
        palette.info['transparency'] = palette.getpixel((0, 3))
        image = dbimutils.fill_transparent(palette)
        self.assertEqual(image.getpixel((0, 3)), (255, 255, 255))

    def test_opaque_images_stay_as_they_are(self):
        pixels = np.arange(48, dtype='uint8').reshape((4, 4, 3))
        image = dbimutils.fill_transparent(Image.fromarray(pixels))
        self.assertTrue((np.asarray(image) == pixels).all())
        gray = dbimutils.fill_transparent(Image.fromarray(pixels[:, :, 0]))
        self.assertEqual(gray.mode, 'RGB')


if __name__ == '__main__':
    unittest.main()
