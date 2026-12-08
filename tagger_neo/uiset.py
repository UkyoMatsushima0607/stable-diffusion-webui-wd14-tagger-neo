""" The state of a tagger session: paths of a batch, settings, results """

from typing import List, Dict, Tuple, Set, Optional, NamedTuple
import os
from pathlib import Path
from glob import glob
from hashlib import sha256
from re import compile as re_comp, sub as re_sub, match as re_match, IGNORECASE
from json import dumps, loads
from functools import partial
from collections import defaultdict
from PIL import Image

from modules import shared  # pylint: disable=import-error
from tagger_neo import format as tags_format  # pylint: disable=import-error
from tagger_neo import settings  # pylint: disable=import-error

Its = settings.InterrogatorSettings

# modules.deepbooru was removed in Forge Neo; this is the same pattern it had
re_special = re_comp(r'([\\()])')

# a tag with its weight, as written to a tags file
re_weighted = re_comp(r'^\((.*):[-+.\de]+\)$')

# PIL.Image.registered_extensions() returns only PNG if you call early
supported_extensions = {
    e
    for e, f in Image.registered_extensions().items()
    if f in Image.OPEN
}

# A model has some ten thousand tags and is nearly sure that most of them do
# not apply. Those are dropped right away: they are never shown, and are not
# worth their place in memory and in db.json.
CONFIDENCE_FLOOR = 0.005
# no threshold that a model has for one of its tags is below this
OWN_LOWEST = 0.3

DB_VERSION = 2

# what to do when the tags file of an image is there already
EXISTING = ['Overwrite', 'Skip the image', 'Append new tags']

# single images that are remembered, not to run the model twice
SINGLE_CACHE = 32

# interrogator return type
ItRetTP = Tuple[
    Dict[str, float],  # rating confidences
    Dict[str, float],  # tag confidences
    Dict[str, float],  # excluded tag confidences
    str,               # error message
]

Confidences = Tuple[
    Dict[str, float],  # rating confidences
    Dict[str, float],  # tag confidences
]


class BatchItem(NamedTuple):
    """ an image of a batch """
    path: Path
    # where its tags go, if they are saved
    tags_file: Optional[Path]
    # the name it has in db.json: relative to the input directory
    rel: str


class Entry(NamedTuple):
    """ one interrogation that is part of the result """
    path: str
    tags_file: Optional[Path]
    ratings: Dict[str, float]
    tags: Dict[str, float]


def new_tags_file() -> Dict[str, float]:
    """ the tags of one tags file; not a lambda, the state of a session is
    copied for each new session """
    return defaultdict(float)


class IOData:
    """ the input and output paths of a batch, for one session """

    def __init__(self, query: 'QData') -> None:
        # the cached interrogations that go with these paths
        self.query = query
        self.base_dir = None
        self.output_root = None
        self.paths: List[BatchItem] = []
        # images that were left out because their tags file exists
        self.skipped = 0
        self.err: Set[str] = set()

    def error_msg(self) -> str:
        return "Errors:<ul>" + ''.join(f'<li>{x}</li>' for x in self.err) + \
               "</ul>"

    @staticmethod
    def get_bytes_hash(data) -> str:
        """ get sha256 checksum of data """
        return sha256(data).hexdigest()

    def update(self, input_glob: str, output_dir: str, save_tags: bool,
               existing: str = EXISTING[0]) -> None:
        """ set the input and output paths for batch mode, from what is in
        the ui at the moment of the interrogation """
        input_glob = input_glob.strip()
        output_dir = output_dir.strip()
        self.err = set()
        self.paths = []
        self.skipped = 0

        # if there is no glob pattern, insert it automatically
        if not input_glob.endswith('*'):
            if not input_glob.endswith(os.sep):
                input_glob += os.sep
            input_glob += '*'

        # get root directory of input glob pattern
        base_dir = input_glob.replace('?', '*')
        base_dir = base_dir.split(os.sep + '*').pop(0)
        if not os.path.isdir(base_dir):
            self.err.add('Invalid input directory')
            return

        recursive = getattr(shared.opts, 'tagger_batch_recursive', True)
        paths = []
        for filename in glob(input_glob, recursive=recursive):
            if not os.path.isdir(filename):
                ext = os.path.splitext(filename)[1].lower()
                if ext in supported_extensions:
                    paths.append(filename)
                elif ext != '.txt' and 'db.json' not in filename:
                    print(f'{filename}: not an image extension: "{ext}"')

        # without an output directory the tags go next to the images
        output_root = Path(output_dir) if output_dir else Path(base_dir)
        if output_root.exists() and not output_root.is_dir():
            self.err.add('The output directory is not a directory')
            return

        # what is known of the images belongs to these directories
        self.query.open_db(Path(base_dir), output_root)
        self.query.existing = existing if existing in EXISTING \
            else EXISTING[0]

        self.output_root = output_root
        self.base_dir = Path(base_dir)

        self.set_batch_io(paths, save_tags)
        print(f'found {len(self.paths)} image(s)' + (
            f', skipped {self.skipped} that have a tags file'
            if self.skipped else ''))

    def set_batch_io(self, paths: List[str], save_tags: bool) -> None:
        """ set input and output paths for batch mode """
        skip = self.query.existing == EXISTING[1]
        for path in paths:
            path = Path(path)
            try:
                rel_path = path.relative_to(self.base_dir)
            except ValueError:
                rel_path = Path(path.name)
            rel = rel_path.as_posix()

            if not save_tags:
                self.paths.append(BatchItem(path, None, rel))
                continue

            # format output filename
            info = tags_format.Info(path, 'txt')
            fmt = partial(lambda info, m: tags_format.parse(m, info), info)

            try:
                formatted_output_filename = tags_format.pattern.sub(
                    fmt,
                    Its.output_filename_format
                )
            except (TypeError, ValueError):
                self.err.add('Invalid output format')
                return

            tags_file = self.output_root.joinpath(
                rel_path.parent, formatted_output_filename)

            if skip and tags_file.exists():
                self.skipped += 1
                continue
            self.paths.append(BatchItem(path, tags_file, rel))


class QData:
    """ Query data: the parameters of a query and its results, for one
    session """
    # the defaults, also of the sliders on the tab
    threshold = 0.35
    # tags that name a character need more confidence than general tags
    char_threshold = 0.85
    tag_frac_threshold = 0.05
    count_threshold = 100

    def __init__(self) -> None:
        self.add_tags = []
        self.keep_tags = set()
        self.exclude_tags = []
        self.search_tags = {}
        self.replace_tags = []
        self.character_tags: Set[str] = set()
        # the tags that the threshold for character tags is for: these, and
        # the names of series of the models that know them
        self.strict_tags: Set[str] = set()
        # name of a model -> a threshold for each of its tags, for the
        # models that come with them. Used instead of the two thresholds.
        self.own_thresholds: Dict[str, Dict[str, float]] = {}
        # the character tags as they are shown, after correct_tag()
        self.character_shown: Set[str] = set()
        # character tags before the other tags, in the tags box and files
        self.char_first = False
        # the most likely rating as the last tag
        self.add_rating = False
        self.rating_tag = ''
        self.file_ratings: Dict[Path, Tuple[str, float]] = {}
        self.existing = EXISTING[0]

        # What is known of the images of a directory, also kept in db.json
        # if that is switched on.
        # name of an image -> (size, time of modification, sha256): while
        # the first two are the same the file is not read again
        self.images: Dict[str, Tuple[int, int, str]] = {}
        # sha256 of an image file -> name of a model -> its confidences
        self.results: Dict[str, Dict[str, Confidences]] = {}
        self.db_dirs = None
        self.json_db: Optional[Path] = None
        self.had_new = False

        # the same for single images, by the sha256 of their pixels
        self.single_results: Dict[Tuple[str, str], Confidences] = {}

        # the interrogations that make up the current result: one, those of
        # a directory, or several of these with "Combine interrogations"
        self.entries: Dict[Tuple[str, str, str], Entry] = {}

        # the result, rebuilt from the entries by finalize()
        self.ratings = defaultdict(float)
        self.tags = defaultdict(list)
        self.discarded_tags = defaultdict(list)
        self.for_tags_file = defaultdict(new_tags_file)

        self.err = set()
        self.image_dups = defaultdict(set)

    def update_settings(
        self, threshold: float, char_threshold: float,
        tag_frac_threshold: float, char_first: bool, add_rating: bool,
        tag_inputs: Dict[str, str]
    ) -> None:
        """ take over the settings of the ui for the next interrogation.
        Everything is rebuilt, nothing is left from an earlier one. """
        self.threshold = float(threshold)
        self.char_threshold = float(char_threshold)
        self.tag_frac_threshold = float(tag_frac_threshold)
        self.char_first = bool(char_first)
        self.add_rating = bool(add_rating)
        # read here so that a change in the settings tab applies right away
        self.count_threshold = int(
            getattr(shared.opts, 'tagger_count_threshold', 100))

        self.err = set()
        self.add_tags = []
        self.keep_tags = set()
        self.exclude_tags = []
        self.search_tags = {}
        self.replace_tags = []
        # in this order every pair of lists is checked for conflicts once,
        # when the second one of the pair is filled
        for key in ('add', 'keep', 'exclude', 'search', 'replace'):
            getattr(self, 'update_' + key)(tag_inputs.get(key, '').strip())

    def start(self, cumulative: bool) -> None:
        """ before an interrogation: forget the last one, unless they are
        combined """
        if not cumulative:
            self.entries.clear()

    def test_add(self, tag: str, current: str, incompatible: list) -> None:
        """ check if there are incompatible collections """
        if tag == '':
            self.err.add(f'Empty tag in {current} tags')
            return
        for bad in incompatible:
            msg = f'"{tag}" is both in {current} and {bad} tags'
            attr = getattr(self, bad + '_tags')
            if bad == 'search':
                for rex in attr.values():
                    if rex.match(tag):
                        self.err.add(msg)
                        return
            elif bad == 'exclude':
                if any(rex.match(tag) for rex in attr):
                    self.err.add(msg)
                    return
            else:
                if tag in attr:
                    self.err.add(msg)
                    return

        attr = getattr(self, current + '_tags')
        if current in ['add', 'replace']:
            attr.append(tag)
        elif current == 'keep':
            attr.add(tag)
        else:
            rex = self.compile_rex(tag)
            if rex:
                if current == 'exclude':
                    attr.append(rex)
                elif current == 'search':
                    attr[len(attr)] = rex
            else:
                self.err.add(f'empty regex in {current} tags')

    def update_keep(self, keep: str) -> None:
        self.keep_tags = set()
        if keep == '':
            return
        for tag in map(str.strip, keep.split(',')):
            self.test_add(tag, 'keep', ['exclude', 'search'])

    def update_add(self, add: str) -> None:
        self.add_tags = []
        if add == '':
            return
        for tag in map(str.strip, add.split(',')):
            self.test_add(tag, 'add', ['exclude', 'search'])

        # silently raise count threshold to avoid issue in apply_filters
        if len(self.add_tags) > self.count_threshold:
            self.count_threshold = len(self.add_tags)

    @staticmethod
    def compile_rex(rex: str) -> Optional:
        if rex in {'', '^', '$', '^$'}:
            return None
        if rex[0] == '^':
            rex = rex[1:]
        if rex[-1] == '$':
            rex = rex[:-1]
        return re_comp('^'+rex+'$', flags=IGNORECASE)

    def update_exclude(self, exclude: str) -> None:
        self.exclude_tags = []
        if exclude == '':
            return
        for excl in map(str.strip, exclude.split(',')):
            incompatible = ['add', 'keep', 'search', 'replace']
            self.test_add(excl, 'exclude', incompatible)

    def update_search(self, search_str: str) -> None:
        self.search_tags = {}
        if search_str == '':
            return
        for rex in map(str.strip, search_str.split(',')):
            incompatible = ['add', 'keep', 'exclude', 'replace']
            self.test_add(rex, 'search', incompatible)

    def update_replace(self, replace: str) -> None:
        self.replace_tags = []
        if replace != '':
            for repl in map(str.strip, replace.split(',')):
                self.test_add(repl, 'replace', ['exclude', 'search'])
        # replace is the last one to be filled
        if len(self.search_tags) != len(self.replace_tags):
            self.err.add('Unequal number of search and replace tags')

    # what is known of the images of a directory

    def open_db(self, base_dir: Path, output_root: Path) -> None:
        """ another directory: forget what was known. With the option for
        it, what is known is read from the db.json in the output directory
        and written there again. """
        use_json = getattr(shared.opts, 'tagger_auto_serde_json', False)
        dirs = (base_dir, output_root, use_json)
        if dirs == self.db_dirs:
            return
        self.db_dirs = dirs
        self.images = {}
        self.results = {}
        self.had_new = False
        self.json_db = None
        if use_json:
            self.json_db = output_root.joinpath('db.json')
            self.read_json()

    def read_json(self) -> None:
        """ read db.json if it exists """
        if not self.json_db.is_file():
            return
        try:
            data = loads(self.json_db.read_text(encoding='utf-8'))
            if not isinstance(data, dict) or \
                    data.get('version') != DB_VERSION:
                print(f'{self.json_db} is in the format of an older version '
                      'of the tagger. It is not used, and is replaced when '
                      'there are new results.')
                return
            images = {str(name): (int(size), int(mtime), str(digest))
                      for name, (size, mtime, digest)
                      in data['images'].items()}
            results = {
                str(digest): {
                    str(model): (dict(result['rating']), dict(result['tag']))
                    for model, result in models.items()}
                for digest, models in data['results'].items()}
        except (OSError, ValueError, TypeError, KeyError, AttributeError) \
                as err:
            msg = f'Error reading {self.json_db}'
            print(f'{msg}: {repr(err)}')
            self.err.add(msg)
            return

        self.images = images
        self.results = results
        print(f'Read {self.json_db}: {len(self.images)} images, '
              f'{sum(len(x) for x in self.results.values())} interrogations')

    def write_json(self) -> None:
        """ write db.json, if there is anything new """
        if self.json_db is None or not self.had_new:
            return
        data = {
            'version': DB_VERSION,
            'images': self.images,
            'results': {
                digest: {model: {'rating': ratings, 'tag': tags}
                         for model, (ratings, tags) in models.items()}
                for digest, models in self.results.items()},
        }
        try:
            self.json_db.parent.mkdir(parents=True, exist_ok=True)
            # written next to it first: an interrupted write leaves the old
            temp = self.json_db.with_name(self.json_db.name + '.tmp')
            temp.write_text(dumps(data, indent=1), encoding='utf-8')
            temp.replace(self.json_db)
        except OSError as err:
            msg = f'Error writing {self.json_db}'
            print(f'{msg}: {repr(err)}')
            self.err.add(msg)
            return
        self.had_new = False
        print(f'Wrote {self.json_db}: {len(self.images)} images')

    def cached(self, digest: str, model: str) -> Optional[Confidences]:
        """ the result of an earlier interrogation of an image file """
        return self.results.get(digest, {}).get(model)

    def store(self, digest: str, model: str, result: Confidences) -> None:
        self.results.setdefault(digest, {})[model] = result
        self.had_new = True

    def cached_single(self, key: Tuple[str, str]) -> Optional[Confidences]:
        return self.single_results.get(key)

    def store_single(self, key: Tuple[str, str], result: Confidences) -> None:
        while len(self.single_results) >= SINGLE_CACHE:
            # the oldest one
            del self.single_results[next(iter(self.single_results))]
        self.single_results[key] = result

    # from the confidences to the tags that are shown and written

    def is_excluded(self, ent: str) -> bool:
        """ check if tag is excluded """
        return any(re_match(x, ent) for x in self.exclude_tags)

    def correct_tag(self, tag: str) -> str:
        """ correct tag for display """
        replace_underscore = getattr(shared.opts, 'tagger_repl_us', True)
        if replace_underscore and tag not in Its.kamojis:
            tag = tag.replace('_', ' ')

        if getattr(shared.opts, 'tagger_escape', False):
            tag = re_special.sub(r'\\\1', tag)  # tag_escape_pattern

        if len(self.search_tags) == len(self.replace_tags):
            for i, regex in self.search_tags.items():
                if re_match(regex, tag):
                    tag = re_sub(regex, self.replace_tags[i], tag)
                    break

        return tag

    def apply_filters(self, entry: Entry, model: str = '') -> None:
        """ add the tags of one interrogation, by this model, that pass the
        filters to the result """
        tags = sorted(entry.tags.items(), key=lambda x: x[1], reverse=True)
        ratings = sorted(entry.ratings.items(), key=lambda x: x[1],
                         reverse=True)
        for rating, val in ratings:
            self.ratings[rating] += val
        if ratings and entry.tags_file is not None:
            self.file_ratings[entry.tags_file] = ratings[0]

        # below this a tag only counts if it is to be kept anyway, or to
        # show some of the tags that did not make it
        lowest = min(self.threshold, self.char_threshold)
        own = self.own_thresholds.get(model)
        if own:
            lowest = OWN_LOWEST
        count = 0
        for tag, val in tags:
            if val < CONFIDENCE_FLOOR:
                break
            if val < lowest and not self.keep_tags and                     len(self.discarded_tags) >= self.count_threshold:
                break

            is_character = tag in self.character_tags
            threshold = self.char_threshold if tag in self.strict_tags \
                else self.threshold
            # at 1 none pass, not even a tag the model is sure of
            if threshold >= 1.0:
                threshold = 2.0
            elif own:
                threshold = own.get(tag, threshold)
            tag = self.correct_tag(tag)
            if is_character:
                self.character_shown.add(tag)
            if tag not in self.keep_tags:
                if self.is_excluded(tag) or val < threshold:
                    if tag not in self.add_tags and \
                       len(self.discarded_tags) < self.count_threshold:
                        self.discarded_tags[tag].append(val)
                    continue
            if entry.tags_file is not None:
                current = self.for_tags_file[entry.tags_file].get(tag, 0.0)
                self.for_tags_file[entry.tags_file][tag] = \
                    min(val + current, 1.0)
            count += 1
            if tag not in self.add_tags:
                # those are already added
                self.tags[tag].append(val)

        if getattr(shared.opts, 'tagger_verbose', True):
            print(f'{entry.path}: {count}/{len(tags)} tags kept')

    @staticmethod
    def sort_tags(tags: Dict[str, float]) -> List[Tuple[str, float]]:
        """ sort tags by value, return list of tuples """
        return sorted(tags.items(), key=lambda x: x[1], reverse=True)

    def order_tags(self, tags: List[Tuple[str, float]]
                   ) -> List[Tuple[str, float]]:
        """ the order for the tags box and the tags files: additional tags,
        then character tags if those go first; the rest stays as it was """
        if not self.char_first:
            return tags

        def rank(item) -> int:
            if item[0] in self.add_tags:
                return 0
            return 1 if item[0] in self.character_shown else 2
        return sorted(tags, key=rank)

    def get_image_dups(self) -> List[str]:
        # first sort values so that those without a comma come first
        ordered = sorted(self.image_dups.items(), key=lambda x: ',' in x[0])
        return [str(x) for s in ordered if len(s[1]) > 1 for x in s[1]]

    def find_dups(self) -> None:
        """ images of the result that are the same file, or that have the
        same tags with about the same confidences """
        self.image_dups.clear()
        for (digest, _, path), entry in self.entries.items():
            if not path:
                continue
            self.image_dups[digest].add(path)
            # without the tags that are 0.0 at this precision
            signature = ','.join(
                f'({k},{v:.1f})' for k, v in sorted(entry.tags.items())
                if v >= 0.05)
            self.image_dups[signature].add(path)

    def write_tags_file(self, file: Path, tags: List[str]) -> None:
        if self.existing == EXISTING[2] and file.is_file():
            # keep what is there, in its order, and add what is new
            old = file.read_text(encoding='utf-8').strip()
            names = set()
            for item in old.split(','):
                item = item.strip()
                weighted = re_weighted.match(item)
                names.add(weighted.group(1) if weighted else item)
            new = []
            for tag in tags:
                weighted = re_weighted.match(tag)
                if (weighted.group(1) if weighted else tag) not in names:
                    new.append(tag)
            if not new:
                return
            tags = ([old.rstrip(',').rstrip()] if old else []) + new
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(', '.join(tags), encoding='utf-8')

    def finalize(self) -> ItRetTP:
        """ build the result from the interrogations it is made of, write
        the tags files, return what is shown """
        self.tags.clear()
        self.discarded_tags.clear()
        self.ratings.clear()
        self.for_tags_file.clear()
        self.file_ratings.clear()
        self.character_shown.clear()
        self.rating_tag = ''

        count = len(self.entries)
        if count == 0:
            return None, None, None, 'no results for query'

        for (_, model, _), entry in self.entries.items():
            self.apply_filters(entry, model)
        self.find_dups()

        ratings, tags, discarded_tags = {}, {}, {}

        for n in self.for_tags_file.keys():
            for k in self.add_tags:
                self.for_tags_file[n][k] = 1.0 * count

        for k in self.add_tags:
            tags[k] = 1.0

        for k, lst in self.tags.items():
            # len(!) fraction of the all interrogations was above the threshold
            fraction_of_queries = len(lst) / count

            if fraction_of_queries >= self.tag_frac_threshold:
                # store the average of those interrogations sum(!) / count
                tags[k] = sum(lst) / count
            else:
                discarded_tags[k] = sum(lst) / count
                for n in self.for_tags_file.keys():
                    if k in self.for_tags_file[n]:
                        if k not in self.add_tags and k not in self.keep_tags:
                            del self.for_tags_file[n][k]

        for k, lst in self.discarded_tags.items():
            discarded_tags[k] = sum(lst) / count

        for ent, val in self.ratings.items():
            ratings[ent] = val / count

        # The tags files have all of them, the screen has the most
        # confident ones: many more make the browser slow.
        shown = self.sort_tags(tags)[:self.count_threshold]
        tags = dict(self.order_tags(shown))
        if self.add_rating and ratings:
            self.rating_tag = max(ratings.items(), key=lambda x: x[1])[0]

        weighted_tags_files = getattr(shared.opts,
                                      'tagger_weighted_tags_files', False)
        for file, remaining_tags in self.for_tags_file.items():
            sorted_tags = self.order_tags(self.sort_tags(remaining_tags))
            if self.add_rating and file in self.file_ratings:
                sorted_tags.append(self.file_ratings[file])
            if weighted_tags_files:
                sorted_tags = [f'({k}:{v})' for k, v in sorted_tags]
            else:
                sorted_tags = [k for k, v in sorted_tags]
            try:
                self.write_tags_file(file, sorted_tags)
            except OSError as err:
                print(f'{file} could not be written: {err}')
                self.err.add('Not all tags files could be written, see '
                             'the console')

        warn = ""
        if len(self.err) > 0:
            warn = "Warnings (fix and try again - it should be cheap):<ul>" + \
                   ''.join([f'<li>{x}</li>' for x in self.err]) + "</ul>"

        if count > 1 and len(self.get_image_dups()) > 0:
            warn += "There were duplicates, see gallery tab"
        return ratings, tags, discarded_tags, warn


class Session:
    """ Everything the tagger keeps between two clicks: the last result and
    what is cached of a directory. Every browser session has its own (in a
    gr.State), so two tabs or users do not see or change each other's. """

    def __init__(self) -> None:
        self.query = QData()
        self.io = IOData(self.query)
        self.cumulative = False
        self.unload_after = False
        # set by the Interrupt button, while a directory is interrogated
        self.interrupted = False
        # the last result, for the search field to filter
        self.output: Optional[ItRetTP] = None
