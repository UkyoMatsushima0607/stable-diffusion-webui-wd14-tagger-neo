""" What becomes of the confidences of a model: thresholds, keep, exclude,
replace and the order of the tags. No model is needed for these. """
import copy
import tempfile
import unittest
from pathlib import Path

from modules import shared  # pylint: disable=import-error
from tagger_neo.uiset import EXISTING, Entry, QData, Session

RATINGS = {'general': 0.1, 'sensitive': 0.7, 'questionable': 0.15,
           'explicit': 0.05}
TAGS = {
    '1girl': 0.99,
    'long_hair': 0.8,
    'hatsune_miku': 0.9,
    'smile_(test)': 0.6,
    '^_^': 0.5,
    'outdoors': 0.4,
    'jeanne_d\'arc_(fate)': 0.5,
    'hat': 0.2,
}
CHARACTERS = {'hatsune_miku', 'jeanne_d\'arc_(fate)'}


def run(tags=None, threshold=0.35, char_threshold=0.85, frac=0.05,
        char_first=False, add_rating=False, query=None, strict=None,
        own=None, **tag_inputs):
    """ one image through the filters; returns (query, ratings, tags,
    excluded tags, info) """
    query = query or QData()
    query.character_tags.update(CHARACTERS)
    query.strict_tags.update(strict or CHARACTERS)
    if own is not None:
        query.own_thresholds['model'] = own
    query.update_settings(threshold, char_threshold, frac, char_first,
                          add_rating, tag_inputs)
    query.entries = {
        ('image', 'model', ''): Entry('', None, dict(RATINGS),
                                      dict(tags or TAGS))}
    return (query,) + query.finalize()


class FilterTest(unittest.TestCase):
    def setUp(self):
        shared.opts.reset()

    def test_thresholds(self):
        _, ratings, tags, lost, info = run()
        self.assertEqual(list(tags), ['1girl', 'hatsune miku', 'long hair',
                                      'smile (test)', '^_^', 'outdoors'])
        self.assertAlmostEqual(tags['long hair'], 0.8)
        # a character below its own threshold, a general tag below the other
        self.assertEqual(set(lost), {"jeanne d'arc (fate)", 'hat'})
        self.assertEqual(ratings, RATINGS)
        self.assertEqual(info, '')

    def test_threshold_of_one_means_none(self):
        sure = dict(TAGS, hatsune_miku=1.0, solo=1.0)
        tags = run(sure, char_threshold=1)[2]
        self.assertNotIn('hatsune miku', tags)
        self.assertIn('solo', tags)

        tags = run(sure, threshold=1, char_threshold=0.4)[2]
        self.assertEqual(set(tags), {'hatsune miku', "jeanne d'arc (fate)"})

    def test_underscores_and_escape(self):
        shared.opts.tagger_repl_us = False
        self.assertIn('long_hair', run()[2])

        shared.opts.reset()
        shared.opts.tagger_escape = True
        tags = run()[2]
        self.assertIn('smile \\(test\\)', tags)
        # kaomoji keep their underscore
        self.assertIn('^_^', tags)

    def test_keep_and_exclude(self):
        _, _, tags, lost, _ = run(keep='hat', exclude='LONG.*, out')
        self.assertIn('hat', tags)
        # a regular expression for the whole tag, ignoring case
        self.assertIn('long hair', lost)
        self.assertIn('outdoors', tags)

    def test_additional_tags(self):
        tags = run(add='masterpiece, 1girl')[2]
        self.assertEqual(list(tags)[:2], ['masterpiece', '1girl'])
        self.assertEqual(tags['masterpiece'], 1.0)
        self.assertEqual(list(tags).count('1girl'), 1)

    def test_search_and_replace(self):
        tags = run(search='long hair, (.*)doors', replace='hair, in\\1')[2]
        self.assertIn('hair', tags)
        self.assertIn('inout', tags)
        self.assertNotIn('long hair', tags)

    def test_warnings(self):
        info = run(keep='hat', exclude='hat')[4]
        self.assertIn('"hat" is both in exclude and keep tags', info)

        info = run(search='a, b', replace='c')[4]
        self.assertIn('Unequal number of search and replace tags', info)

        # nothing is left of the settings of an earlier interrogation
        query = run(keep='hat', exclude='hat')[0]
        self.assertEqual(run(query=query)[4], '')
        self.assertNotIn('hat', run(query=query)[2])

    def test_series_have_the_threshold_of_characters(self):
        strict = CHARACTERS | {'outdoors'}
        tags = run(strict=strict, char_threshold=0.45)[2]
        self.assertNotIn('outdoors', tags)
        self.assertIn("jeanne d'arc (fate)", tags)
        # but they are not put first with the characters
        tags = run(strict=strict, char_threshold=0.4, char_first=True)[2]
        self.assertEqual(list(tags)[:3],
                         ['hatsune miku', "jeanne d'arc (fate)", '1girl'])

    def test_thresholds_of_the_model(self):
        # for each tag its own, where the model has one; the names are those
        # of the model, with underscores
        own = {'long_hair': 0.9, 'hat': 0.3, 'hatsune_miku': 2.0}
        tags = run(own=own, threshold=0.45)[2]
        self.assertNotIn('long hair', tags)
        self.assertNotIn('hatsune miku', tags)
        self.assertIn('smile (test)', tags)
        self.assertNotIn('outdoors', tags)
        # a slider at 1 still means none of them
        _, _, tags, lost, _ = run(own=own, threshold=1)
        self.assertEqual(list(tags), [])
        self.assertIn('1girl', lost)
        # the thresholds of another model are not used
        tags = run(query=QData(), threshold=0.45)[2]
        self.assertIn('long hair', tags)

    def test_maximum_number_of_tags(self):
        shared.opts.tagger_count_threshold = 3
        _, _, tags, lost, _ = run(threshold=0)
        self.assertEqual(list(tags), ['1girl', 'hatsune miku', 'long hair'])
        self.assertEqual(lost, {"jeanne d'arc (fate)": 0.5})

    def test_characters_first(self):
        tags = run(char_first=True, char_threshold=0.4, add='best')[2]
        self.assertEqual(list(tags)[:4], [
            'best', 'hatsune miku', "jeanne d'arc (fate)", '1girl'])
        # the others keep their order
        self.assertEqual(list(tags)[4:], [
            'long hair', 'smile (test)', '^_^', 'outdoors'])

    def test_rating_tag(self):
        self.assertEqual(run()[0].rating_tag, '')
        query, _, tags, _, _ = run(add_rating=True)
        self.assertEqual(query.rating_tag, 'sensitive')
        # not one of the tags: it can not be kept or excluded
        self.assertNotIn('sensitive', tags)

    def test_fraction_of_images(self):
        query = QData()
        query.update_settings(0.35, 0.85, 0.6, False, False, {})
        query.entries = {
            ('a', 'model', ''): Entry('', None, {}, {'1girl': 0.9, 'hat': 0.9}),
            ('b', 'model', ''): Entry('', None, {}, {'1girl': 0.7, 'hat': 0.1}),
        }
        _, tags, lost, _ = query.finalize()
        self.assertEqual(list(tags), ['1girl'])
        self.assertAlmostEqual(tags['1girl'], 0.8)
        # in half of the images, which is less than the 0.6 asked for
        self.assertIn('hat', lost)


    def test_tags_the_model_rules_out(self):
        _, _, tags, lost, _ = run(dict(TAGS, tail=0.004), threshold=0,
                                  keep='tail')
        self.assertNotIn('tail', tags)
        self.assertNotIn('tail', lost)


class TagsFileTest(unittest.TestCase):
    def setUp(self):
        shared.opts.reset()
        self.tmp = tempfile.TemporaryDirectory()  # pylint: disable=R1732
        self.file = Path(self.tmp.name) / 'sub' / 'image.txt'

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, existing, **settings):
        query = QData()
        query.existing = existing
        query.update_settings(0.35, 0.85, 0.05, False, False, settings)
        tags = {name: conf for name, conf in TAGS.items()
                if name not in CHARACTERS}
        query.entries = {('image', 'model', 'image.png'): Entry(
            'image.png', self.file, dict(RATINGS), tags)}
        query.finalize()
        return self.file.read_text(encoding='utf-8')

    def test_overwrite(self):
        self.assertEqual(self.write(EXISTING[0]),
                         '1girl, long hair, smile (test), ^_^, outdoors')
        self.file.write_text('my own, tags', encoding='utf-8')
        self.assertEqual(self.write(EXISTING[0], exclude='outdoors'),
                         '1girl, long hair, smile (test), ^_^')

    def test_the_maximum_is_for_the_screen(self):
        shared.opts.tagger_count_threshold = 2
        self.assertEqual(self.write(EXISTING[0]),
                         '1girl, long hair, smile (test), ^_^, outdoors')

    def test_append(self):
        # the folder and the file are made if they are not there
        self.assertEqual(self.write(EXISTING[2], exclude='.*hair'),
                         '1girl, smile (test), ^_^, outdoors')
        self.file.write_text('my own, 1girl , ^_^,', encoding='utf-8')
        self.assertEqual(
            self.write(EXISTING[2]),
            'my own, 1girl , ^_^, long hair, smile (test), outdoors')
        # nothing new: the file is left as it is
        self.assertEqual(
            self.write(EXISTING[2]),
            'my own, 1girl , ^_^, long hair, smile (test), outdoors')

    def test_append_with_weights(self):
        shared.opts.tagger_weighted_tags_files = True
        self.file.parent.mkdir()
        self.file.write_text('(1girl:0.5), hat', encoding='utf-8')
        text = self.write(EXISTING[2])
        self.assertTrue(text.startswith('(1girl:0.5), hat, (long hair:0.8)'))
        self.assertEqual(text.count('1girl'), 1)


class SessionTest(unittest.TestCase):
    def test_sessions_are_separate(self):
        # gradio makes a copy like this for every browser session
        first = Session()
        second = copy.deepcopy(first)
        run(query=first.query, keep='hat')
        self.assertEqual(second.query.keep_tags, set())
        self.assertEqual(len(second.query.tags), 0)
        self.assertIs(second.io.query, second.query)


if __name__ == '__main__':
    unittest.main()
