""" Preload module for the tagger. """
from argparse import ArgumentError, ArgumentParser


def add_argument(parser: ArgumentParser, name: str, **kwargs):
    """ Add an option, unless another extension registered it already.

    The original wd14-tagger registers the same options with the same
    meaning, when both are installed the one that is there is used. """
    try:
        parser.add_argument(name, **kwargs)
    except ArgumentError:
        pass


def preload(parser: ArgumentParser):
    """ Command line options of the tagger. """
    add_argument(
        parser,
        '--onnxtagger-path',
        type=str,
        help='Path to directory with local onnx tagger model folders.'
    )
    add_argument(
        parser,
        '--additional-device-ids',
        type=str,
        help='Device to run the tagger on: cpu:0, gpu:0 or gpu:1, etc.',
    )
