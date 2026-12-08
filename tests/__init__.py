""" Tests of the tagger that run without the WebUI.

    python -m unittest discover -s tests -t .

The modules of the WebUI that the tagger imports are replaced by the stand-ins
below, before any test imports tagger_neo. """
import sys
import tempfile
import types


class Options:
    """ stands in for shared.opts: the tagger reads every option with
    getattr(shared.opts, name, default), so an empty one gives the defaults """

    def reset(self) -> None:
        self.__dict__.clear()
        # the tagger assumes this one is on when the option is missing
        self.tagger_verbose = False


def install_stubs() -> None:
    if 'modules.shared' in sys.modules:
        return

    shared = types.ModuleType('modules.shared')
    shared.opts = Options()
    shared.opts.reset()
    shared.cmd_opts = types.SimpleNamespace()
    shared.models_path = tempfile.gettempdir()

    modules = types.ModuleType('modules')
    modules.shared = shared
    sys.modules['modules'] = modules
    sys.modules['modules.shared'] = shared

    try:
        import gradio  # noqa: F401 pylint: disable=unused-import,import-outside-toplevel
    except ImportError:
        # only needed for the settings tab, which the tests do not build
        gradio = types.ModuleType('gradio')
        gradio.Slider = object
        sys.modules['gradio'] = gradio


install_stubs()
