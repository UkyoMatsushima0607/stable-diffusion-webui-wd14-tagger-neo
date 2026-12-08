""" The taggers that are not in the format of the WD taggers. """
import json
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
from tagger_neo.taggers import OnnxTagger, Spec, read_tags, taggers

HALF = (0.5, 0.5, 0.5)
BICUBIC = Image.Resampling.BICUBIC


class TagsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()  # pylint: disable=R1732
        self.file = Path(self.tmp.name) / 'tags'

    def tearDown(self):
        self.tmp.cleanup()

    def read(self, text: str, tags_format: str):
        self.file.write_text(text, encoding='utf-8')
        return read_tags(str(self.file), tags_format)

    def test_lines(self):
        self.assertEqual(self.read('1girl\nsolo\n\n', 'lines'),
                         [('1girl', 'general'), ('solo', 'general')])

    def test_csv(self):
        text = 'id,tag_id,name,category,count,ips\n' \
               '0,470575,1girl,0,6893309,[]\n' \
               '1,12106,kousaka_tamaki,4,2178,"[""to_heart_2""]"\n'
        self.assertEqual(self.read(text, 'csv'), [
            ('1girl', 'general'), ('kousaka_tamaki', 'character')])

    def test_cl(self):
        data = {'0': {'tag': 'general', 'category': 'Rating'},
                '3': {'tag': 'hatsune_miku', 'category': 'Character'},
                '1': {'tag': '1girl', 'category': 'General'}}
        # an output without a tag stays in its place
        self.assertEqual(self.read(json.dumps(data), 'cl'), [
            ('general', 'rating'), ('1girl', 'general'), None,
            ('hatsune_miku', 'character')])

    def test_camie(self):
        data = {'dataset_info': {'tag_mapping': {
            'idx_to_tag': {'0': 'year_2005', '1': 'rating_general',
                           '2': '1girl'},
            'tag_to_category': {'year_2005': 'year', '1girl': 'general',
                                'rating_general': 'rating'}}}}
        self.assertEqual(self.read(json.dumps(data), 'camie'), [
            ('year_2005', 'year'), ('general', 'rating'),
            ('1girl', 'general')])

    def test_vocabulary(self):
        data = {'idx_to_tag': {'0': 'long hair', '1': 'general',
                               '2': 'hatsune miku', '3': '0 0'},
                'tag_to_category': {'long hair': 'General',
                                    'general': 'Rating',
                                    'hatsune miku': 'Character'}}
        # with underscores, as the tags of the other taggers
        self.assertEqual(self.read(json.dumps(data), 'vocabulary'), [
            ('long_hair', 'general'), ('general', 'rating'),
            ('hatsune_miku', 'character'), ('0_0', 'general')])

    def test_the_taggers(self):
        for key, tagger in taggers().items():
            self.assertIn(tagger.spec.fit, ('pad', 'contain', 'stretch'), key)
            self.assertIn(tagger.spec.tags_format,
                          ('lines', 'csv', 'cl', 'camie', 'vocabulary'), key)
            general, character = tagger.thresholds
            self.assertTrue(0 < general < 1, key)
            self.assertTrue(character is None or 0 < character < 1, key)


class PreprocessTest(unittest.TestCase):
    @staticmethod
    def tagger(spec: Spec) -> OnnxTagger:
        return OnnxTagger('test', 'nobody/nothing', 'model.onnx', 'tags',
                          spec)

    def setUp(self):
        # red, twice as wide as high
        self.image = Image.new('RGB', (40, 20), (255, 0, 0))

    def test_pad(self):
        pixels = self.tagger(Spec(8, 'pad', BICUBIC, HALF, HALF)).preprocess(
            self.image)
        self.assertEqual(pixels.shape, (3, 8, 8))
        self.assertEqual(pixels.dtype, np.float32)
        # white above and below, the image in the middle
        self.assertEqual(pixels[:, 0, 0].tolist(), [1, 1, 1])
        self.assertEqual(pixels[:, 4, 4].tolist(), [1, -1, -1])

    def test_blue_green_red(self):
        spec = Spec(8, 'pad', BICUBIC, (0.5, 0, 0), (0.5, 1, 1), bgr=True)
        pixels = self.tagger(spec).preprocess(self.image)
        # the mean and std are those of red, green and blue
        self.assertEqual(pixels[:, 4, 4].tolist(), [0, 0, 1])

    def test_contain(self):
        spec = Spec(8, 'contain', BICUBIC, (0, 0, 0), (1, 1, 1),
                    pad_color=(0, 0, 255))
        pixels = self.tagger(spec).preprocess(self.image)
        self.assertEqual(pixels[:, 0, 0].tolist(), [0, 0, 1])
        self.assertEqual(pixels[:, 4, 0].tolist(), [1, 0, 0])
        self.assertEqual(pixels[:, 7, 7].tolist(), [0, 0, 1])

    def test_stretch(self):
        spec = Spec(8, 'stretch', BICUBIC, HALF, HALF)
        pixels = self.tagger(spec).preprocess(self.image)
        self.assertTrue((pixels[0] == 1).all())
        self.assertTrue((pixels[1:] == -1).all())

    def test_transparent_is_white(self):
        image = Image.new('RGBA', (20, 20), (255, 0, 0, 0))
        spec = Spec(8, 'stretch', BICUBIC, HALF, HALF)
        self.assertTrue((self.tagger(spec).preprocess(image) == 1).all())


@unittest.skipIf(onnx is None, 'needs the onnx and onnxruntime packages')
class PredictTest(unittest.TestCase):
    NAMES = [('general', 'Rating'), ('explicit', 'Rating'),
             ('1girl', 'General'), ('hatsune_miku', 'Character'),
             ('some_artist', 'Artist'), ('vocaloid', 'Copyright'),
             ('best_quality', 'Quality')]

    @classmethod
    def setUpClass(cls):
        it_module.use_cpu = True
        cls.tmp = tempfile.TemporaryDirectory()  # pylint: disable=R1732
        folder = Path(cls.tmp.name)
        count = len(cls.NAMES)
        # two outputs as Camie Tagger has: the second one is to be used.
        # Each tag gets the red in the middle of the image, plus its number.
        graph = helper.make_graph(
            [
                helper.make_node('Slice', ['input', 'starts', 'ends', 'axes'],
                                 ['middle']),
                helper.make_node('Reshape', ['middle', 'flat'], ['red']),
                helper.make_node('Add', ['red', 'numbers'], ['second']),
                helper.make_node('Neg', ['second'], ['first']),
            ],
            'stand-in',
            [helper.make_tensor_value_info(
                'input', TensorProto.FLOAT, ['batch', 3, 8, 8])],
            [helper.make_tensor_value_info(
                'first', TensorProto.FLOAT, ['batch', count]),
             helper.make_tensor_value_info(
                 'second', TensorProto.FLOAT, ['batch', count])],
            [numpy_helper.from_array(
                np.array([0, 4, 4], np.int64), 'starts'),
             numpy_helper.from_array(np.array([1, 5, 5], np.int64), 'ends'),
             numpy_helper.from_array(np.array([1, 2, 3], np.int64), 'axes'),
             numpy_helper.from_array(np.array([-1, 1], np.int64), 'flat'),
             numpy_helper.from_array(
                 np.arange(count, dtype=np.float32)[None], 'numbers')],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid('', 13)])
        model.ir_version = 8
        onnx.save(model, str(folder / 'model.onnx'))
        tags = {str(i): {'tag': name, 'category': category}
                for i, (name, category) in enumerate(cls.NAMES)}
        (folder / 'tags.json').write_text(json.dumps(tags), encoding='utf-8')
        cls.folder = folder

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        shared.opts.reset()
        spec = Spec(8, 'pad', BICUBIC, (0, 0, 0), (1, 1, 1), output=1,
                    tags_format='cl')
        self.tagger = OnnxTagger('test', 'nobody/nothing', 'model.onnx',
                                 'tags.json', spec)
        # the files are here, not on HuggingFace
        self.tagger.download = lambda name: str(self.folder / name)

    def tearDown(self):
        self.tagger.unload()

    def test_categories(self):
        ratings, tags = self.tagger.interrogate(
            Image.new('RGB', (8, 8), (0, 0, 0)))
        sigmoid = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
        self.assertEqual(list(ratings), ['general', 'explicit'])
        self.assertAlmostEqual(ratings['explicit'], sigmoid(1), places=5)
        # artist and quality are left out, the series is a tag
        self.assertEqual(list(tags), ['1girl', 'hatsune_miku', 'vocaloid'])
        self.assertAlmostEqual(tags['vocaloid'], sigmoid(5), places=5)
        self.assertEqual(self.tagger.character_tags(), {'hatsune_miku'})

    def test_setting_for_the_categories(self):
        shared.opts.tagger_skip_categories = 'Copyright, character'
        tags = self.tagger.interrogate(Image.new('RGB', (8, 8)))[1]
        self.assertEqual(list(tags),
                         ['1girl', 'some_artist', 'best_quality'])

    def test_several_images(self):
        shared.opts.tagger_batch_size = 2
        self.tagger.ensure_loaded()
        self.assertEqual(self.tagger.batch_size(), 2)
        images = [Image.new('RGB', (8, 8), (red, 0, 0)) for red in (0, 255)]
        results = self.tagger.predict_all(
            [self.tagger.preprocess(image) for image in images])
        self.assertLess(results[0][1]['1girl'], results[1][1]['1girl'])
        self.assertEqual(results[0], self.tagger.interrogate(images[0]))


if __name__ == '__main__':
    unittest.main()
