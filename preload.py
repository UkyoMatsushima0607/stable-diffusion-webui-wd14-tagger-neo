""" Preload module for the tagger. """
from argparse import ArgumentParser


def preload(parser: ArgumentParser):
    """ Command line options of the tagger. """
    parser.add_argument(
        '--onnxtagger-path',
        type=str,
        help='Path to directory with local onnx tagger model folders.'
    )
    parser.add_argument(
        '--additional-device-ids',
        type=str,
        help='Device to run the tagger on: cpu:0, gpu:0 or gpu:1, etc.',
    )
