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
from tagger_neo.uiset import Session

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

    def interrogate(self, session=None, model=None, **settings):
        """ the directory as the Interrogate button does it; returns the
        session and the contents of the tags files """
        session = session or Session()
        for file in self.images.glob('*.txt'):
            file.unlink()
        session.query.update_settings(
            0.0, 0.0, 0.0, settings.pop('char_first', False),
            settings.pop('add_rating', False), settings)
        session.io.update(str(self.images), '', True)
        self.assertEqual(session.io.err, set())
        (model or self.model).batch_interrogate(session)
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
                for name, conf in tags.items()}

    def test_batches_give_the_result_of_single_images(self):
        shared.opts.tagger_batch_size = 4
        calls = []
        predict = self.model.predict
        self.model.predict = lambda batch: (calls.append(len(batch)),
                                            predict(batch))[1]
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
        model.predict = lambda batch: (calls.append(len(batch)),
                                       predict(batch))[1]
        _, files = self.interrogate(model=model)
        model.unload()
        self.assertEqual(calls, [1] * self.COUNT)
        # known from the model, not from a failed attempt
        self.assertFalse(model.single_only)
        self.assertEqual(len(files), self.COUNT)

    def test_falls_back_to_single_images(self):
        shared.opts.tagger_batch_size = 4
        predict = self.model.predict

        def fails_on_batches(batch):
            if len(batch) > 1:
                raise RuntimeError('out of memory')
            return predict(batch)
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
        self.assertEqual(set(again), set(files))
        # confidences below 0.005 are not kept
        kept = {name: conf for name, conf in
                self.weights(files['05']).items() if conf >= 0.005}
        self.assertEqual(self.weights(again['05']), kept)

    def test_characters_first_and_rating(self):
        _, files = self.interrogate(char_first=True, add_rating=True)
        for text in files.values():
            names = list(self.weights(text))
            self.assertEqual(set(names[:2]),
                             {'hatsune miku', "jeanne d'arc (fate)"})
            self.assertIn(names[-1], NAMES[:4])
            self.assertEqual(len(names), 7)

    def test_database_spares_the_model(self):
        shared.opts.tagger_auto_serde_json = True
        _, files = self.interrogate()
        self.assertTrue((self.images / 'db.json').is_file())
        self.model.unload()

        # another session, as after a restart
        self.model.load = None
        _, again = self.interrogate()
        self.assertEqual(set(again), set(files))
        for stem, text in files.items():
            expected = self.weights(text)
            got = self.weights(again[stem])
            for name, conf in got.items():
                self.assertAlmostEqual(conf, expected[name], places=5)


if __name__ == '__main__':
    unittest.main()
