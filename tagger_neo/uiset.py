""" for handling ui settings """

from typing import List, Dict, Tuple, Callable, Set, Optional
import os
from pathlib import Path
from glob import glob
from math import ceil
from hashlib import sha256
from re import compile as re_comp, sub as re_sub, match as re_match, IGNORECASE
from json import dumps, loads
from jsonschema import validate, ValidationError
from functools import partial
from collections import defaultdict
from PIL import Image

from modules import shared  # pylint: disable=import-error
from tagger_neo import format as tags_format  # pylint: disable=import-error
from tagger_neo import settings  # pylint: disable=import-error

Its = settings.InterrogatorSettings

# modules.deepbooru was removed in Forge Neo; this is the same pattern it had
re_special = re_comp(r'([\\()])')

# PIL.Image.registered_extensions() returns only PNG if you call early
supported_extensions = {
    e
    for e, f in Image.registered_extensions().items()
    if f in Image.OPEN
}

# interrogator return type
ItRetTP = Tuple[
    Dict[str, float],  # rating confidences
    Dict[str, float],  # tag confidences
    Dict[str, float],  # excluded tag confidences
    str,               # error message
]


def new_tags_file() -> Dict[str, float]:
    """ the tags of one tags file; not a lambda, the state of a session is
    copied for each new session """
    return defaultdict(float)


class IOData:
    """ the input and output paths of a batch, for one session """

    def __init__(self, query: 'QData') -> None:
        # the cached interrogations that go with these paths
        self.query = query
        self.last_state = None
        self.base_dir = None
        self.base_dir_last = None
        self.output_root = None
        self.paths: List[List[str]] = []
        self.save_tags = True
        self.err: Set[str] = set()

    def error_msg(self) -> str:
        return "Errors:<ul>" + ''.join(f'<li>{x}</li>' for x in self.err) + \
               "</ul>"

    @staticmethod
    def get_bytes_hash(data) -> str:
        """ get sha256 checksum of file """
        # Note: the checksum from an image is not the same as from file
        return sha256(data).hexdigest()

    def get_hashes(self) -> Set[str]:
        """ get hashes of all files """
        ret = set()
        for entries in self.paths:
            if len(entries) == 4:
                ret.add(entries[3])
            else:
                # if there is no checksum, calculate it
                image = Image.open(entries[0])
                checksum = self.get_bytes_hash(image.tobytes())
                entries.append(checksum)
                ret.add(checksum)
        return ret

    def update(self, input_glob: str, output_dir: str, save_tags: bool) -> None:
        """ set the input and output paths for batch mode, from what is in
        the ui at the moment of the interrogation """
        input_glob = input_glob.strip()
        output_dir = output_dir.strip()

        paths = []

        # if there is no glob pattern, insert it automatically
        if not input_glob.endswith('*'):
            if not input_glob.endswith(os.sep):
                input_glob += os.sep
            input_glob += '*'

        # get root directory of input glob pattern
        base_dir = input_glob.replace('?', '*')
        base_dir = base_dir.split(os.sep + '*').pop(0)
        msg = 'Invalid input directory'
        if not os.path.isdir(base_dir):
            self.err.add(msg)
            return
        self.err.discard(msg)

        recursive = getattr(shared.opts, 'tagger_batch_recursive', True)
        path_mtimes = []
        for filename in glob(input_glob, recursive=recursive):
            if not os.path.isdir(filename):
                ext = os.path.splitext(filename)[1].lower()
                if ext in supported_extensions:
                    path_mtimes.append(os.path.getmtime(filename))
                    paths.append(filename)
                elif ext != '.txt' and 'db.json' not in filename:
                    print(f'{filename}: not an image extension: "{ext}"')

        # without an output directory the tags go next to the images
        output_root = Path(output_dir) if output_dir else Path(base_dir)

        files = (base_dir, paths, path_mtimes)
        state = files + (output_root, save_tags)

        # interrogating in a directory with no pics, still flush the cache
        if len(paths) > 0 and self.last_state == state:
            print('No changed images')
            return

        if self.last_state is None or self.last_state[:3] != files:
            # the cached interrogations were of other files
            self.query.clear(2)
            self.query.read_json(output_root)
        elif self.output_root != output_root:
            # same images, but db.json is kept in the output directory
            self.query.read_json(output_root)

        self.last_state = state
        self.output_root = output_root
        self.base_dir_last = Path(base_dir).parts[-1]
        self.base_dir = base_dir
        self.save_tags = save_tags

        print(f'found {len(paths)} image(s)')
        self.set_batch_io(paths)

    def set_batch_io(self, paths: List[str]) -> None:
        """ set input and output paths for batch mode """
        checked_dirs = set()
        self.paths = []
        for path in paths:
            path = Path(path)
            if not self.save_tags:
                self.paths.append([path, '', ''])
                continue

            # guess the output path
            base_dir_last_idx = path.parts.index(self.base_dir_last)
            # format output filename

            info = tags_format.Info(path, 'txt')
            fmt = partial(lambda info, m: tags_format.parse(m, info), info)

            msg = 'Invalid output format'
            self.err.discard(msg)
            try:
                formatted_output_filename = tags_format.pattern.sub(
                    fmt,
                    Its.output_filename_format
                )
            except (TypeError, ValueError):
                self.err.add(msg)

            output_dir = self.output_root.joinpath(
                *path.parts[base_dir_last_idx + 1:]).parent

            tags_out = output_dir.joinpath(formatted_output_filename)

            if output_dir in checked_dirs:
                self.paths.append([path, tags_out, ''])
            else:
                checked_dirs.add(output_dir)
                if os.path.exists(output_dir):
                    msg = 'output_dir: not a directory.'
                    if os.path.isdir(output_dir):
                        self.paths.append([path, tags_out, ''])
                        self.err.discard(msg)
                    else:
                        self.err.add(msg)
                else:
                    self.paths.append([path, tags_out, output_dir])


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
        # the character tags as they are shown, after correct_tag()
        self.character_shown: Set[str] = set()
        # character tags before the other tags, in the tags box and files
        self.char_first = False
        # the most likely rating as the last tag
        self.add_rating = False
        self.rating_tag = ''
        self.file_ratings: Dict[Path, Tuple[str, float]] = {}

        # read from db.json, update with what should be written to db.json:
        self.json_db = None
        self.weighed = (defaultdict(list), defaultdict(list))
        self.query = {}

        # representing the (cumulative) current interrogations
        self.ratings = defaultdict(float)
        self.tags = defaultdict(list)
        self.discarded_tags = defaultdict(list)
        # results that were stored before, by (index in the db, path):
        # identical images share an index, and each still gets its tags file
        self.in_db = {}
        self.for_tags_file = defaultdict(new_tags_file)

        self.had_new = False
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

    def clear(self, mode: int) -> None:
        """ clear tags and ratings """
        self.tags.clear()
        self.discarded_tags.clear()
        self.ratings.clear()
        self.for_tags_file.clear()
        self.file_ratings.clear()
        self.character_shown.clear()
        self.rating_tag = ''
        if mode > 0:
            self.in_db.clear()
            self.image_dups.clear()
        if mode > 1:
            self.json_db = None
            self.weighed = (defaultdict(list), defaultdict(list))
            self.query = {}
        if mode > 2:
            self.add_tags = []
            self.keep_tags = set()
            self.exclude_tags = []
            self.search_tags = {}
            self.replace_tags = []

    def test_add(self, tag: str, current: str, incompatible: list) -> None:
        """ check if there are incompatible collections """
        msg = f'Empty tag in {current} tags'
        if tag == '':
            self.err.add(msg)
            return
        self.err.discard(msg)
        for bad in incompatible:
            if current < bad:
                msg = f'"{tag}" is both in {bad} and {current} tags'
            else:
                msg = f'"{tag}" is both in {current} and {bad} tags'
            attr = getattr(self, bad + '_tags')
            if bad == 'search':
                for rex in attr.values():
                    if rex.match(tag):
                        self.err.add(msg)
                        return
            elif bad in 'exclude':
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
        un_re = re_comp(r' keep(?: and \w+)? tags')
        self.err = {err for err in self.err if not un_re.search(err)}
        for tag in map(str.strip, keep.split(',')):
            self.test_add(tag, 'keep', ['exclude', 'search'])

    def update_add(self, add: str) -> None:
        self.add_tags = []
        if add == '':
            return
        un_re = re_comp(r' add(?: and \w+)? tags')
        self.err = {err for err in self.err if not un_re.search(err)}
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
        un_re = re_comp(r' exclude(?: and \w+)? tags')
        self.err = {err for err in self.err if not un_re.search(err)}
        for excl in map(str.strip, exclude.split(',')):
            incompatible = ['add', 'keep', 'search', 'replace']
            self.test_add(excl, 'exclude', incompatible)

    def update_search(self, search_str: str) -> None:
        self.search_tags = {}
        if search_str == '':
            return
        un_re = re_comp(r' search(?: and \w+)? tags')
        self.err = {err for err in self.err if not un_re.search(err)}
        for rex in map(str.strip, search_str.split(',')):
            incompatible = ['add', 'keep', 'exclude', 'replace']
            self.test_add(rex, 'search', incompatible)

        msg = 'Unequal number of search and replace tags'
        if len(self.search_tags) != len(self.replace_tags):
            self.err.add(msg)
        else:
            self.err.discard(msg)

    def update_replace(self, replace: str) -> None:
        self.replace_tags = []
        if replace == '':
            return
        un_re = re_comp(r' replace(?: and \w+)? tags')
        self.err = {err for err in self.err if not un_re.search(err)}
        for repl in map(str.strip, replace.split(',')):
            self.test_add(repl, 'replace', ['exclude', 'search'])
        msg = 'Unequal number of search and replace tags'
        if len(self.search_tags) != len(self.replace_tags):
            self.err.add(msg)
        else:
            self.err.discard(msg)

    def get_i_wt(self, stored: int) -> Tuple[int, float]:
        """
        in db.json or self.weighed, the weights & increment in the list are
        encoded. Each filestamp-interrogation corresponds to an incrementing
        index. The index is above the floating point, the weight is below.
        """
        i = ceil(stored) - 1
        return i, stored - i

    def read_json(self, outdir) -> None:
        """ read db.json if it exists, validate it, and update self """
        self.json_db = None
        if getattr(shared.opts, 'tagger_auto_serde_json', False):
            self.json_db = outdir.joinpath('db.json')
            if self.json_db.is_file():
                print(f'Reading {self.json_db}')
                self.had_new = False
                msg = f'Error reading {self.json_db}'
                self.err.discard(msg)
                # validate json using either json_schema/db_jon_v1_schema.json
                # or json_schema/db_jon_v2_schema.json

                schema = Path(__file__).parent.parent.joinpath(
                    'json_schema', 'db_json_v1_schema.json'
                )
                try:
                    data = loads(self.json_db.read_text())
                    validate(data, loads(schema.read_text()))

                    # convert v2 back to v1
                    if "meta" in data:
                        self.had_new = True  # <- force write for v2 -> v1
                except (ValidationError, IndexError) as err:
                    print(f'{msg}: {repr(err)}')
                    self.err.add(msg)
                    data = {"query": {}, "tag": [], "rating": []}

                self.query = data["query"]
                self.weighed = (
                    defaultdict(list, data["rating"]),
                    defaultdict(list, data["tag"])
                )
                print(f'Read {self.json_db}: {len(self.query)} interrogations, '
                      f'{len(self.tags)} tags.')

    def write_json(self) -> None:
        """ write db.json """
        if self.json_db is not None:
            data = {
                "rating": self.weighed[0],
                "tag": self.weighed[1],
                "query": self.query,
            }
            self.json_db.write_text(dumps(data, indent=2))
            print(f'Wrote {self.json_db}: {len(self.query)} interrogations, '
                  f'{len(self.tags)} tags.')

    def get_index(self, fi_key: str, path='') -> int:
        """ get index for filestamp-interrogator """
        if path and path != self.query[fi_key][0]:
            if self.query[fi_key][0] != '':
                print(f'Dup or rename: Identical checksums for {path}\n'
                      f'and: {self.query[fi_key][0]} (path updated)')
                self.had_new = True
            self.query[fi_key] = (path, self.query[fi_key][1])

        return self.query[fi_key][1]

    def single_data(self, fi_key: str) -> None:
        """ get tags and ratings for filestamp-interrogator """
        index = self.query.get(fi_key)[1]
        data = ({}, {})
        for j in range(2):
            for ent, lst in self.weighed[j].items():
                for i, val in map(self.get_i_wt, lst):
                    if i == index:
                        data[j][ent] = val

        self.in_db[(index, '')] = ('', '', '') + data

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

    def apply_filters(self, data) -> None:
        """ apply filters to query data, store in db.json if required """
        # data = (path, fi_key, tags, ratings, new)
        # fi_key == '' means this is a new file or interrogation for that file

        tags = sorted(data[4].items(), key=lambda x: x[1], reverse=True)

        fi_key = data[2]
        index = len(self.query)

        ratings = sorted(data[3].items(), key=lambda x: x[1], reverse=True)
        # loop over ratings
        for rating, val in ratings:
            if fi_key != '':
                self.weighed[0][rating].append(val + index)
            self.ratings[rating] += val
        if ratings and data[1] != '':
            self.file_ratings[data[1]] = ratings[0]

        max_ct = self.count_threshold - len(self.add_tags)
        count = 0
        # loop over tags with db update
        for tag, val in tags:
            if isinstance(tag, float):
                print(f'bad return from interrogator, float: {tag} {val}')
                # FIXME: why does this happen? what does it mean?
                continue

            if fi_key != '' and val >= 0.005:
                self.weighed[1][tag].append(val + index)

            if count < max_ct:
                is_character = tag in self.character_tags
                threshold = self.char_threshold if is_character \
                    else self.threshold
                # at 1 none pass, not even a tag the model is sure of
                if threshold >= 1.0:
                    threshold = 2.0
                if val < threshold and not self.keep_tags and \
                   len(self.discarded_tags) >= max_ct:
                    # Nothing below can happen to this tag. A model has
                    # some ten thousand tags, nearly all of them end here.
                    continue
                tag = self.correct_tag(tag)
                if is_character:
                    self.character_shown.add(tag)
                if tag not in self.keep_tags:
                    if self.is_excluded(tag) or val < threshold:
                        if tag not in self.add_tags and \
                           len(self.discarded_tags) < max_ct:
                            self.discarded_tags[tag].append(val)
                        continue
                if data[1] != '':
                    current = self.for_tags_file[data[1]].get(tag, 0.0)
                    self.for_tags_file[data[1]][tag] = min(val + current, 1.0)
                count += 1
                if tag not in self.add_tags:
                    # those are already added
                    self.tags[tag].append(val)
            elif fi_key == '':
                break

        if getattr(shared.opts, 'tagger_verbose', True):
            print(f'{data[0]}: {count}/{len(tags)} tags kept')

        if fi_key != '':
            self.query[fi_key] = (data[0], index)

    def finalize_batch(self, count: int) -> ItRetTP:
        """ finalize the batch query """
        if self.json_db and self.had_new:
            self.write_json()
            self.had_new = False

        # collect the weights per file/interrogation of the prior in db stored.
        by_index = defaultdict(list)
        for (i, _), got in self.in_db.items():
            by_index[i].append(got)
        for index in range(2):
            for ent, lst in self.weighed[index].items():
                for i, val in map(self.get_i_wt, lst):
                    for got in by_index.get(i, ()):
                        got[3+index][ent] = val

        # process the retrieved from db and add them to the stats
        for got in self.in_db.values():
            no_floats = sorted(filter(lambda x: not isinstance(x[0], float),
                               got[3].items()), key=lambda x: x[0])
            sorted_tags = ','.join(f'({k},{v:.1f})' for (k, v) in no_floats)
            self.image_dups[sorted_tags].add(got[0])
            self.apply_filters(got)

        # average
        return self.finalize(count)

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

    def finalize(self, count: int) -> ItRetTP:
        """ finalize the query, return the results """

        count += len(self.in_db)
        if count == 0:
            return None, None, None, 'no results for query'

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
                # trigger an event to place the tag in the active tags list
                # replace if k interferes with html code
            else:
                discarded_tags[k] = sum(lst) / count
                for n in self.for_tags_file.keys():
                    if k in self.for_tags_file[n]:
                        if k not in self.add_tags and k not in self.keep_tags:
                            del self.for_tags_file[n][k]

        for k, lst in self.discarded_tags.items():
            fraction_of_queries = len(lst) / count
            discarded_tags[k] = sum(lst) / count

        for ent, val in self.ratings.items():
            ratings[ent] = val / count

        tags = dict(self.order_tags(list(tags.items())))
        self.rating_tag = ''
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
            file.write_text(', '.join(sorted_tags), encoding='utf-8')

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
        # the last result, for the search field to filter
        self.output: Optional[ItRetTP] = None
