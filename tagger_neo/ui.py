""" This module contains the ui for the tagger tab. """
from typing import Dict, Tuple, List, Optional
import json
import re
from html import escape as html_esc

import gradio as gr
from PIL import Image

from modules import shared, ui  # pylint: disable=import-error
from modules.ui_components import ToolButton  # pylint: disable=import-error
from modules import infotext_utils as parameters_copypaste  # pylint: disable=import-error # noqa
from modules.call_queue import wrap_gradio_gpu_call  # pylint: disable=import-error # noqa

from tagger_neo import utils  # pylint: disable=import-error
from tagger_neo.interrogator import Interrogator as It  # pylint: disable=E0401
from tagger_neo.uiset import (  # pylint: disable=import-error
    CONFIDENCE_FLOOR, EXISTING, QData, Session)

TAG_INPUTS = ["add", "keep", "exclude", "search", "replace"]
COMMON_OUTPUT = Tuple[
    Optional[str],               # tags as string
    Optional[str],               # html tags as string
    Optional[str],               # discarded tags as string
    Optional[Dict[str, float]],  # rating confidences
    Optional[Dict[str, float]],  # tag confidences
    Optional[Dict[str, float]],  # excluded tag confidences
    str,               # error message
]
N_OUTPUTS = 7

# characters that have a meaning in the regular expressions of the exclude
# and search tags (the same set as in javascript/tagger.js)
re_rex_special = re.compile(r'([.*+?^${}()|\[\]\\])')


def gpu_call(func):
    """ wrap_gradio_gpu_call, with on error as many outputs as the event has:
    everything is left as it was and the message goes to the last (info) """
    return wrap_gradio_gpu_call(
        func, extra_outputs=[gr.update()] * (N_OUTPUTS - 1))


def unload_interrogators() -> Tuple[str]:
    unloaded_models = 0

    for i in utils.interrogators.values():
        if i.unload():
            unloaded_models = unloaded_models + 1

    return (f'{unloaded_models} model(s) unloaded',)


def on_interrogator_picked(name: str) -> Tuple:
    """ the thresholds a model was made for differ a lot between models """
    unchanged = (gr.update(), gr.update(), gr.update())
    if not getattr(shared.opts, 'tagger_set_thresholds', True):
        return unchanged
    picked = next((i for i in utils.interrogators.values()
                   if i.name == name), None)
    if picked is None or picked.thresholds is None:
        return unchanged
    general, character = picked.thresholds
    text = f'Thresholds for {html_esc(name)}: weight {general}'
    if character is not None:
        text += f', character tags {character}'
    text += '.'
    if picked.own_thresholds_file() and             getattr(shared.opts, 'tagger_own_thresholds', True):
        text = (f'{html_esc(name)} has a threshold of its own for each '
                'tag, which is used instead of the two thresholds. That '
                'can be turned off in the settings.')
    if picked.floor > CONFIDENCE_FLOOR:
        # the sliders go lower than what this model is kept of
        text += f' Tags below {picked.floor} are not kept for this model.'
    return (general, gr.update() if character is None else character, text)


def apply_settings(
    session: Session, threshold: float, char_threshold: float, tag_frac_threshold: float,
    cumulative: bool, unload_after: bool, char_first: bool, add_rating: bool,
    *tag_inputs
) -> None:
    """ Everything that determines the result is handed over with each
    interrogation, the server keeps no copy that could differ from what is
    on screen (after a page reload or loading a preset, for example). """
    session.cumulative = bool(cumulative)
    session.unload_after = bool(unload_after)
    session.query.update_settings(
        threshold, char_threshold, tag_frac_threshold,
        char_first, add_rating,
        dict(zip(TAG_INPUTS, (x or '' for x in tag_inputs)))
    )


def find_interrogator(name: str) -> Optional[It]:
    return next((i for i in utils.interrogators.values() if i.name == name),
                None)


def unload_others(interrogator: It) -> None:
    """ A loaded model keeps its video memory, some of them 3 GB: after a
    look at what each of the models makes of an image, that is half of the
    memory of a large video card. """
    if getattr(shared.opts, 'tagger_unload_others', True):
        for other in utils.interrogators.values():
            if other is not interrogator:
                other.unload()


def on_interrogate(progress=gr.Progress(), *args) -> COMMON_OUTPUT:
    """ a directory of images. gradio puts the progress in front of the
    inputs of the event, which are: session, input_glob, output_dir,
    save_tags, existing, name, filt and the settings. """
    (session, input_glob, output_dir, save_tags, existing, name,
     filt) = args[:7]
    apply_settings(session, *args[7:])

    # input glob should always be rechecked for new files
    session.io.update(input_glob or '', output_dir or '', bool(save_tags),
                      existing)
    if len(session.io.err) > 0:
        return (None,) * 6 + (session.io.error_msg(),)

    interrogator = find_interrogator(name)
    if interrogator is None:
        return (None,) * 6 + (f"'{html_esc(str(name))}': invalid interrogator",)

    skipped = ''
    if session.io.skipped:
        skipped = (f'{session.io.skipped} image(s) that have a tags file '
                   'were skipped. ')
        if len(session.io.paths) == 0 and not session.cumulative:
            return (None,) * 6 + (skipped,)

    def report(done: int, total: int) -> None:
        progress((done, total), desc='Interrogating', unit='images')

    unload_others(interrogator)
    interrogator.batch_interrogate(session, report)
    result = search_filter(filt, session)
    return result[:6] + (skipped + (result[6] or ''),)


def on_interrupt(session: Session) -> None:
    """ ends the interrogation of a directory after the current images """
    session.interrupted = True


def on_gallery(session: Session) -> List:
    return session.query.get_image_dups()


def on_interrogate_image(
    session: Session, image: Image, name: str, filt: str, *settings
) -> COMMON_OUTPUT:
    apply_settings(session, *settings)

    if image is None:
        return (None,) * 6 + ('No image selected',)

    interrogator = find_interrogator(name)
    if interrogator is None:
        return (None,) * 6 + (f"'{html_esc(str(name))}': invalid interrogator",)

    unload_others(interrogator)
    interrogator.interrogate_image(image, session)
    return search_filter(filt, session)


def filter_parts(filt: str) -> List[str]:
    """ the search field holds plain strings, not regular expressions """
    return [x.strip().lower() for x in (filt or '').split(',') if x.strip()]


def visible(tags: Dict[str, float], parts: List[str]) -> Dict[str, float]:
    if not parts:
        return tags
    return {k: v for k, v in tags.items()
            if any(part in k.lower() for part in parts)}


def tag_link(tag: str, is_included: bool) -> str:
    # json for a valid javascript string, whatever is in the tag (quotes in
    # character names), then escaped to sit in the html attribute
    arg = html_esc(json.dumps(tag))
    included = 'true' if is_included else 'false'
    return f'<a href="javascript:tagger_neo_tag_clicked({arg},{included})">' \
           f'{html_esc(tag)}</a>'


def search_filter(filt: str, session: Session) -> COMMON_OUTPUT:
    """ filters the tags and lost tags for the search field """
    if session.output is None:
        # nothing was interrogated yet
        return (gr.update(),) * N_OUTPUTS

    ratings, tags, lost, info = session.output
    if ratings is None:
        return (None,) * 6 + (info,)

    parts = filter_parts(filt)
    tags = visible(tags, parts)
    lost = visible(lost, parts)

    h_tags = ', '.join(tag_link(k, True) for k in tags.keys())
    h_lost = ', '.join(tag_link(k, False) for k in lost.keys())

    text = list(tags.keys())
    if session.query.rating_tag:
        text.append(session.query.rating_tag)

    return (', '.join(text), h_tags, h_lost, ratings, tags, lost, info)


def move_selection(
    filt: str, current: str, session: Session, is_rex: bool
) -> Tuple[str, str]:
    """ adds the visible tags to an input field, and clears the search """
    current = current or ''
    if session.output is None or session.output[1] is None:
        return (gr.update(), gr.update())

    existing = {x.strip() for x in current.split(',')}
    new = []
    for tag in visible(session.output[1], filter_parts(filt)).keys():
        if is_rex:
            # exclude tags are regular expressions
            tag = re_rex_special.sub(r'\\\1', tag)
        if tag not in existing:
            new.append(tag)

    if len(new) == 0:
        return ('', gr.update())

    if current.strip() != '':
        new.insert(0, current.strip().rstrip(',').rstrip())

    return ('', ', '.join(new))


def move_selection_to_keep(
    filt: str, current: str, session: Session
) -> Tuple[str, str]:
    return move_selection(filt, current, session, False)


def move_selection_to_exclude(
    filt: str, current: str, session: Session
) -> Tuple[str, str]:
    return move_selection(filt, current, session, True)


def on_ui_tabs():
    """ configures the ui on the tagger tab """
    # If checkboxes misbehave you have to adapt the default.json preset
    # The elem_id's start with tagger-neo-, so that they can not clash with
    # those of the original extension (whose javascript loads even when its
    # python fails).
    tag_input = {}

    with gr.Blocks(analytics_enabled=False) as tagger_interface:
        # gradio keeps a copy of this for every browser session
        session = gr.State(Session())
        with gr.Row():
            with gr.Column(variant='panel'):

                # input components
                with gr.Tabs():
                    with gr.TabItem(label='Single process'):
                        image = gr.Image(
                            label='Source',
                            sources=['upload', 'clipboard'],
                            interactive=True,
                            type="pil"
                        )
                        image_submit = gr.Button(
                            value='Interrogate image',
                            variant='primary'
                        )

                    with gr.TabItem(label='Batch from directory'):
                        input_glob = utils.preset.component(
                            gr.Textbox,
                            value='',
                            label='Input directory - To recurse use ** or */* '
                                  'in your glob; also check the settings tab.',
                            placeholder='/path/to/images or to/images/**/*'
                        )
                        output_dir = utils.preset.component(
                            gr.Textbox,
                            value='',
                            label='Output directory',
                            placeholder='Leave blank to save images '
                                        'to the same path.'
                        )

                        with gr.Row():
                            batch_submit = gr.Button(
                                value='Interrogate',
                                variant='primary'
                            )
                            batch_interrupt = gr.Button(
                                value='Interrupt',
                                elem_id='tagger-neo-interrupt',
                                scale=0
                            )
                        with gr.Row(variant='compact'):
                            save_tags = utils.preset.component(
                                gr.Checkbox,
                                label='Save to tags files',
                                value=True
                            )
                            existing = utils.preset.component(
                                gr.Dropdown,
                                label='When the tags file exists',
                                choices=EXISTING,
                                value=EXISTING[0]
                            )

                info = gr.HTML(
                    label='Info',
                    elem_id='tagger-neo-info',
                    elem_classes=['info']
                )

                # interrogator selector
                with gr.Column():
                    # preset selector
                    with gr.Row(variant='compact'):
                        available_presets = utils.preset.list()
                        selected_preset = gr.Dropdown(
                            label='Preset',
                            choices=available_presets,
                            value=available_presets[0]
                        )

                        save_preset_button = ToolButton(
                            value=ui.save_style_symbol,
                            tooltip='Save preset'
                        )

                        ui.create_refresh_button(
                            selected_preset,
                            lambda: None,
                            lambda: {'choices': utils.preset.list()},
                            'tagger_neo_refresh_preset'
                        )

                    with gr.Row(variant='compact'):
                        def refresh():
                            # in the order of the list: best models first,
                            # local models last
                            return [utils.interrogators[k].name
                                    for k in utils.refresh_interrogators()]
                        interrogator_names = refresh()
                        interrogator = utils.preset.component(
                            gr.Dropdown,
                            label='Interrogator',
                            choices=interrogator_names,
                            value=(
                                None
                                if len(interrogator_names) < 1 else
                                interrogator_names[0]
                            )
                        )

                        ui.create_refresh_button(
                            interrogator,
                            lambda: None,
                            lambda: {'choices': refresh()},
                            'tagger_neo_refresh_interrogator'
                        )

                    unload_all_models = gr.Button(
                        value='Unload all interrogate models'
                    )
                    with gr.Row(variant='compact'):
                        tag_input["add"] = utils.preset.component(
                            gr.Textbox,
                            label='Additional tags (comma split)',
                            elem_id='tagger-neo-additional-tags'
                        )
                    with gr.Row(variant='compact'):
                        threshold = utils.preset.component(
                            gr.Slider,
                            label='Weight threshold',
                            info='1 = no general tags',
                            minimum=0,
                            maximum=1,
                            value=QData.threshold
                        )
                        char_threshold = utils.preset.component(
                            gr.Slider,
                            label='Character tag threshold (1 = no '
                                  'character tags)',
                            info='not all models know which these are',
                            minimum=0,
                            maximum=1,
                            value=QData.char_threshold
                        )
                    with gr.Row(variant='compact'):
                        tag_frac_threshold = utils.preset.component(
                            gr.Slider,
                            label='Min tag fraction in batch and '
                                  'interrogations',
                            minimum=0,
                            maximum=1,
                            value=QData.tag_frac_threshold,
                        )
                    with gr.Row(variant='compact'):
                        cumulative = utils.preset.component(
                            gr.Checkbox,
                            label='Combine interrogations',
                            value=False
                        )
                        unload_after = utils.preset.component(
                            gr.Checkbox,
                            label='Unload model after running',
                            value=False
                        )
                    with gr.Row(variant='compact'):
                        char_first = utils.preset.component(
                            gr.Checkbox,
                            label='Character tags first',
                            value=False
                        )
                        add_rating = utils.preset.component(
                            gr.Checkbox,
                            label='Add the rating as a tag',
                            value=False
                        )
                    with gr.Row(variant='compact'):
                        tag_input["search"] = utils.preset.component(
                            gr.Textbox,
                            label='Search tag, .. ->',
                            elem_id='tagger-neo-search-tags'
                        )
                        tag_input["replace"] = utils.preset.component(
                            gr.Textbox,
                            label='-> Replace tag, ..',
                            elem_id='tagger-neo-replace-tags'
                        )
                    with gr.Row(variant='compact'):
                        tag_input["keep"] = utils.preset.component(
                            gr.Textbox,
                            label='Keep tag, ..',
                            elem_id='tagger-neo-keep-tags'
                        )
                        tag_input["exclude"] = utils.preset.component(
                            gr.Textbox,
                            label='Exclude tag, ..',
                            elem_id='tagger-neo-exclude-tags'
                        )

            # output components
            with gr.Column(variant='panel'):
                with gr.Row(variant='compact'):
                    with gr.Column(variant='compact'):
                        mv_selection_to_keep = gr.Button(
                            value='Move visible tags to keep tags',
                            variant='secondary'
                        )
                        mv_selection_to_exclude = gr.Button(
                            value='Move visible tags to exclude tags',
                            variant='secondary'
                        )
                    with gr.Column(variant='compact'):
                        tag_search_selection = utils.preset.component(
                            gr.Textbox,
                            label='Multi string search: part1, part2.. '
                                  '(Enter key to update)',
                        )
                with gr.Tabs():
                    with gr.TabItem(label='Ratings and included tags'):
                        # the result as text, to copy or to edit before
                        # sending it to txt2img or img2img
                        tags = gr.Textbox(
                            label='Tags',
                            elem_id='tagger-neo-tags-text',
                            lines=3,
                            show_copy_button=True,
                            interactive=True,
                        )

                        with gr.Row():
                            # bind_buttons() was removed in Forge Neo
                            buttons = parameters_copypaste.create_buttons(
                                ["txt2img", "img2img"])
                            for tab, button in buttons.items():
                                parameters_copypaste.register_paste_params_button(  # noqa: E501
                                    parameters_copypaste.ParamBinding(
                                        paste_button=button,
                                        tabname=tab,
                                        source_text_component=tags,
                                        source_image_component=None,
                                    )
                                )
                        # clickable tags to populate excluded tags
                        html_tags = gr.HTML(
                            label='Tags',
                            elem_id='tagger-neo-tags',
                        )
                        rating_confidences = gr.Label(
                            label='Rating confidences',
                            elem_id='tagger-neo-rating-confidences',
                        )
                        tag_confidences = gr.Label(
                            label='Tag confidences',
                            elem_id='tagger-neo-tag-confidences',
                        )
                    with gr.TabItem(label='Excluded tags'):
                        # clickable tags to populate keep tags
                        discarded_tags = gr.HTML(
                            label='Tags',
                            elem_id='tagger-neo-discarded-tags',
                        )
                        excluded_tag_confidences = gr.Label(
                            label='Excluded Tag confidences',
                            elem_id='tagger-neo-discard-tag-confidences',
                        )
                    tab_gallery = gr.TabItem(label='Gallery')
                    with tab_gallery:
                        gallery = gr.Gallery(
                            label='Gallery',
                            elem_id='tagger-neo-gallery',
                            columns=[2],
                            rows=[8],
                            object_fit="contain",
                            height="auto"
                        )

        # register events
        # Preset and unload buttons
        selected_preset.change(fn=utils.preset.apply, inputs=[selected_preset],
                               outputs=[*utils.preset.components, info])

        save_preset_button.click(fn=utils.preset.save, inputs=[selected_preset,
                                 *utils.preset.components], outputs=[info])

        unload_all_models.click(fn=unload_interrogators, outputs=[info])

        # input, not change: a preset brings its own thresholds
        interrogator.input(fn=on_interrogator_picked, inputs=[interrogator],
                           outputs=[threshold, char_threshold, info],
                           show_progress='hidden')

        tab_gallery.select(fn=on_gallery, inputs=[session], outputs=[gallery])

        common_output = [tags, html_tags, discarded_tags, rating_confidences,
                         tag_confidences, excluded_tag_confidences, info]

        # The next three only rearrange the last result, so they do not wait
        # in the queue behind an image that is being generated.

        # search input textbox
        for fun in [tag_search_selection.change, tag_search_selection.submit]:
            fun(fn=search_filter, inputs=[tag_search_selection, session],
                outputs=common_output, show_progress='hidden')

        # buttons to move tags (right)
        mv_selection_to_keep.click(
            fn=move_selection_to_keep,
            inputs=[tag_search_selection, tag_input["keep"], session],
            outputs=[tag_search_selection, tag_input["keep"]],
            show_progress='hidden')

        mv_selection_to_exclude.click(
            fn=move_selection_to_exclude,
            inputs=[tag_search_selection, tag_input["exclude"], session],
            outputs=[tag_search_selection, tag_input["exclude"]],
            show_progress='hidden')

        # interrogation events; the order of settings is that of the
        # arguments of apply_settings()
        settings = [threshold, char_threshold, tag_frac_threshold,
                    cumulative, unload_after, char_first, add_rating] + \
                   [tag_input[tag] for tag in TAG_INPUTS]
        common_input = [interrogator, tag_search_selection] + settings

        # gradio 4 fires upload once for a new image, so the old "change
        # fires twice" workaround is not needed anymore
        for fun in [image_submit.click, image.upload]:
            fun(fn=gpu_call(on_interrogate_image),
                inputs=[session, image] + common_input,
                outputs=common_output)

        batch_submit.click(fn=gpu_call(on_interrogate),
                           inputs=[session, input_glob, output_dir,
                                   save_tags, existing] + common_input,
                           outputs=common_output)

        # not queued: it has to get through while the directory is busy
        batch_interrupt.click(fn=on_interrupt, inputs=[session], outputs=[],
                              queue=False, show_progress='hidden')

    # the id (and with it the keys in ui-config.json) differs from that of
    # the original extension, the title on the tab does not
    return [(tagger_interface, "Tagger", "tagger_neo")]
