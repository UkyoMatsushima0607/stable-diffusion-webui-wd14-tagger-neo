# Tagger for Stable Diffusion WebUI Forge Neo

Interrogate booru style tags from a single image or a whole directory of images, inside [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo).

[日本語版 README はこちら](README_ja.md) | [README of the original extension](https://github.com/picobyte/stable-diffusion-webui-wd14-tagger)

This is a fork of the WD14 Tagger extension, [picobyte/stable-diffusion-webui-wd14-tagger](https://github.com/picobyte/stable-diffusion-webui-wd14-tagger), which no longer loads on Forge Neo. Most of its models are not WD14 models any more, so it is called Tagger here; the repository kept its name. It was made to work there and then cleaned up; see [Differences from the original](#differences-from-the-original) for what changed. It is developed and tested on Forge Neo only (neo 2.33.1, Python 3.13). It is not meant for Automatic1111's WebUI or the original Forge: use the original extension there.

## Installation

1. In the WebUI open *Extensions* -> *Install from URL*, enter the URL of this repository and press *Install*.
   ```
   https://github.com/UkyoMatsushima0607/stable-diffusion-webui-wd14-tagger-neo
   ```
   Or clone it into the `extensions` folder yourself:
   ```sh
   git clone https://github.com/UkyoMatsushima0607/stable-diffusion-webui-wd14-tagger-neo.git extensions/stable-diffusion-webui-wd14-tagger-neo
   ```
2. Restart the WebUI completely. A *Tagger* tab appears.

If the original extension is installed, you can remove it: it does not load on Forge Neo. Leaving it does no harm, this fork uses names of its own for its folder, Python package, tab and javascript.

The models are not included. A model is downloaded from HuggingFace the first time you interrogate with it; the large ones are over 1 GB.

## Usage

### Single image

Drop an image on *Source* in the *Single process* tab. It is interrogated right away, and again when you press *Interrogate image* after changing a setting. A repeated interrogation of the same image does not run the model again.

The result is shown on the right:

- **Tags**: the tags as text, with a copy button. You can edit the text; *Send to txt2img* and *Send to img2img* send what is in this box.
- Below it, the same tags as links, and the rating and tag confidences.
- **Excluded tags**: the tags that were left out, with their confidences.

Click a tag link to add it to *Keep tag* (from the included tags) or to *Exclude tag* (from the excluded tags). In the confidence lists, click a name to add it to *Keep tag* and its percentage to add it to *Exclude tag*.

### A directory of images

In the *Batch from directory* tab, enter the directory and press *Interrogate*. To recurse into subdirectories use a glob pattern such as `D:\images\**\*`.

With *Save to tags files* ticked, a `.txt` file with the tags is written for every image, next to the image or under *Output directory* if you fill that in. The shown result is the average over all images. Images that look like duplicates are listed in the *Gallery* tab.

*When the tags file exists* says what happens to an image that has a tags file already:

- **Overwrite**: the file is written again.
- **Skip the image**: the image is left out, it is not interrogated and not part of the shown result. Use this to continue where you stopped, or to keep files you corrected by hand.
- **Append new tags**: what is in the file stays as it is, and the tags that are not in it yet are added at the end.

The progress is shown above the info text. *Interrupt* stops after the images that are being processed; the tags files of the images that were done are written.

While the tab stays open, an image that was interrogated with a model is not interrogated with it again; only the settings are applied anew, which is quick. A file is recognized by its contents, so renaming or copying it does not matter. With *Auto load and save JSON database* in the *Settings* tab this is also kept in a `db.json` in the output directory, for the next time.

The images are read and resized in several threads while the model works. On an RTX 4090 that took 200 images of about a megapixel from 14 to 34 images per second with WD EVA02 Large v3. For 200 PNG images of about a megapixel, one at a time and without `db.json`:

| Model | Images per second |
| --- | --- |
| WD EVA02 Large v3 | 34 |
| PixAI Tagger v0.9 | 33 |
| Camie Tagger v2 | 80 |
| CL Tagger 1.02 | 33 |
| CL Tagger v2.01a | 42 |
| JoyTag | 92 |

The WD v3 models and the taggers that are not WD taggers can also be given several images at once, see *Images the model is given at once* in the *Settings* tab. That gains little and costs video memory: with WD EVA02 Large v3, 4 images at once were 10% faster than 1 and took 3 GB instead of 2 GB; 8 at once were no faster than 4 and took 4.8 GB.

### Settings on the tab

Every setting is read when you press an *Interrogate* button, so what you see on screen is what is used.

| Setting | What it does |
| --- | --- |
| Interrogator | The model. The list is ordered best first; local models come last. |
| Weight threshold | A tag needs at least this confidence. At `1` no general tags are returned, which leaves the character tags. |
| Character tag threshold | The same for tags that name a character, which need more confidence to be right, and for the tags that name a series (copyright), of the models that tell which those are. At `1` none of them are returned. JoyTag does not tell which tags are characters or series. |
| Min tag fraction in batch and interrogations | With several images or combined interrogations: the part of them in which a tag must pass the threshold. |
| Combine interrogations | Add the next interrogation to the result instead of replacing it, to combine models or images. |
| Unload model after running | Free the memory of the model after each interrogation. |
| Character tags first | Put the character tags in front of the other tags, in the *Tags* box and in the tags files. |
| Add the rating as a tag | Add the most likely rating (`general`, `sensitive`, `questionable` or `explicit`) as the last tag, in the *Tags* box and in the tags files. |
| Additional tags | Always added, in front. |
| Keep tag | Tags that are included whatever their confidence, as long as the model does not rule them out (a confidence below 0.005, or below 0.2 for Camie Tagger and the CL Taggers). Plain text. |
| Exclude tag | Tags that are never included. Regular expressions, matched against the whole tag, ignoring case. |
| Search tag / Replace tag | Rename tags: the n-th search expression is replaced by the n-th replace tag. The search tags are regular expressions like the exclude tags. |
| Multi string search | Only show the tags that contain one of these strings. *Move visible tags to ...* adds the shown tags to the keep or exclude tags. |
| Preset | Save all of the above under a name, and load it again. |

### Settings in the *Settings* tab

Under *Settings* -> *Tagger*:

| Setting | Default |
| --- | --- |
| Tag file output format. `[name]`, `[extension]`, `[hash:<algorithm>]` and `[output_extension]` are replaced. | `[name].[output_extension]` |
| Maximum number of tags to be shown in the UI. The tags files have all tags above the thresholds. | 100 |
| Set the thresholds to those of its author when an interrogator is picked | on |
| Use the threshold a model has for each of its tags, instead of the two thresholds (CL Tagger v2) | on |
| Unload the other models when one is used | on |
| Images the model is given at once, for a directory of images. Some local models only take one. More is a little faster and takes more video memory. | 1 |
| Categories of tags that are left out (split by comma), for the taggers that have more categories than the WD taggers | `artist, meta, year, quality, model` |
| Glob recursively with input directory pattern | on |
| Auto load and save JSON database: keeps the confidences of a batch in a `db.json` in its output directory, so that a later run does not need the model again, and does not even read the images that did not change | off |
| Write weights to tags files | off |
| Console log tag counts per file, no progress bar | off |
| Use spaces instead of underscore | on |
| Underscore replacement excludes (the kaomoji such as `^_^`) | |
| Escape brackets | off |
| HuggingFace cache directory | see below |

## Models

| Name in the UI | Name in the API | Source |
| --- | --- | --- |
| WD EVA02 Large v3 (default) | `wd-eva02-large-tagger-v3` | [SmilingWolf](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3) |
| WD ViT Large v3 | `wd-vit-large-tagger-v3` | [SmilingWolf](https://huggingface.co/SmilingWolf/wd-vit-large-tagger-v3) |
| WD SwinV2 v3 | `wd-swinv2-tagger-v3` | [SmilingWolf](https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3) |
| PixAI Tagger v0.9 | `pixai-tagger-v0.9` | [PixAI](https://huggingface.co/pixai-labs/pixai-tagger-v0.9), as ONNX by [deepghs](https://huggingface.co/deepghs/pixai-tagger-v0.9-onnx) |
| Camie Tagger v2 | `camie-tagger-v2` | [Camais03](https://huggingface.co/Camais03/camie-tagger-v2) |
| CL Tagger 1.02 | `cl-tagger-1.02` | [cella110n](https://huggingface.co/cella110n/cl_tagger) |
| CL Tagger v2.01a | `cl-tagger-v2` | [cella110n](https://huggingface.co/cella110n/cl_tagger_v2), after you agreed to its license there |
| JoyTag | `joytag` | [fancyfeast](https://huggingface.co/fancyfeast/joytag) |

Downloaded models are kept in the HuggingFace cache directory. Forge Neo sets that to `models/diffusers` of the WebUI, unless you set the `HF_HOME` environment variable yourself. You can change it in the settings.

### The other taggers

The last five are not WD taggers, and differ in what they know and in the thresholds they were made for. When you pick a model, the thresholds of the tab are set to those its author gives (for the WD taggers 0.35 and 0.85). *Set the thresholds to those of its author when an interrogator is picked* in the *Settings* tab turns that off. A preset keeps the thresholds it was saved with.

| Model | Tags | Thresholds its author gives | Download | License |
| --- | --- | --- | --- | --- |
| PixAI Tagger v0.9 | 13461: general and 3720 characters. No rating. | 0.3, characters 0.85 | 1.3 GB | Apache 2.0 |
| Camie Tagger v2 | 70527: general, 26968 characters, series, artists, meta, year and rating | 0.49 for more tags, 0.61 for fewer mistakes | 0.8 GB | GPL 3.0 |
| CL Tagger 1.02 | 51213: general, 20588 characters, series, artists, meta, quality, model and rating | 0.55, characters 0.6 | 1.4 GB | Apache 2.0 |
| CL Tagger v2.01a | 108139: general, 49652 characters, series, meta, quality and rating | 0.5 | 2.2 GB | its own, see below |
| JoyTag | 5813, in one category: the few characters and series among them are ordinary tags. No rating. | 0.4 | 0.4 GB | Apache 2.0 |

- Of the categories that the WD taggers do not have, the series (copyright) are given with the other tags, but have to pass the character threshold: a series is a name, as a character is, and a wrong one does as much harm. Artist, meta, year, quality and model are left out, because they are seldom what you want in a caption; *Categories of tags that are left out* in the *Settings* tab changes that.
- Without a rating, *Add the rating as a tag* adds nothing. Without characters, the character threshold and *Character tags first* do nothing.
- Camie Tagger and the CL Taggers give nearly every tag they know a confidence of 0.05 to 0.1, whatever the image. Of these models only the tags of 0.2 and more are kept, so a threshold below 0.2 gives no more tags than 0.2 does. The API still returns all of them.
- **CL Tagger v2 has a threshold for each of its tags**, the one that gave the best results when the model was trained (0.53 for most tags, 0.12 to 0.72). Its author uses them by default, and so does the tagger: a tag has to pass its own threshold, and never less than 0.3; the 118 tags that the model is hardly ever right about are not given. The two thresholds of the tab then do nothing, except that `1` still turns the general or the character tags off. On a test image this gave 42 tags where 0.5 gave 47: without `solo` (0.57, which needs 0.63) and `twintails`, with `fingernails` (0.48). *Use the threshold a model has for each of its tags* in the *Settings* tab turns it off. For a local model the tagger looks for a `...tag_metrics.npz` next to the file with the tags. The other models do not come with such thresholds; PixAI Tagger only has the two that are set when you pick it.
- The models are downloaded when you first use them and are not part of this extension; their licenses are those of their authors.
- **CL Tagger v2** has a [license of its own](https://huggingface.co/cella110n/cl_tagger_v2/blob/main/LICENSE.md), which for one forbids passing the model on, and is only given to those who agree to it. Log in to HuggingFace, ask for access on the page of the model, and give your computer a token of your account: run `hf auth login`, or set the `HF_TOKEN` environment variable. Without that the tagger tells you so when you pick the model. Its author marks `v2_01a` as provisional: it can be replaced under the same name.

### Local models

To use a model without downloading, or one that is not in the list, make a folder for it in `models/TaggerOnnx` with exactly one `.onnx` file and the file with its tags:

```
models/
└╴TaggerOnnx/
  └╴my-tagger/
    ├╴model.onnx
    └╴selected_tags.csv
```

The folder name becomes the name of the model. Which kind of model it is, follows from the file with the tags:

| File with the tags | Taken to be |
| --- | --- |
| a `.csv`, `selected_tags.csv` if there are several | a WD tagger |
| a `.csv` with an `ips` column | PixAI Tagger |
| `...metadata.json` | Camie Tagger |
| `tag_mapping.json` | CL Tagger 1 |
| `...vocabulary.json` | CL Tagger v2 |
| `top_tags.txt` | JoyTag |

The images are prepared as for that model, so another model only works if it was made the same way. If a model has more files that belong to it, such as the `model.onnx.data` of CL Tagger v2, put them in the folder as well.

A folder named like one of the API names above, e.g. `wd-swinv2-tagger-v3`, replaces the download of that model. Use `--onnxtagger-path` to keep these folders somewhere else. Press the refresh button next to *Interrogator* after adding one.

## Running on the GPU

The tagger runs on the CPU unless a GPU build of onnxruntime is installed, and the installer only installs the CPU build: which GPU build works depends on the CUDA of your PyTorch, see below. If you have an NVIDIA card that is not used, the console says so the first time a model is loaded, with the two commands below as they are for your installation. On the CPU a single image takes a moment; for large batches the GPU is worth it.

To switch, close the WebUI and replace the package in the Python environment of the WebUI:

```sh
venv\Scripts\python.exe -m pip uninstall -y onnxruntime
venv\Scripts\python.exe -m pip install onnxruntime-gpu
```

When a model is loaded the console tells where it runs, `(CUDA)` or `(CPU)`. To go back, uninstall `onnxruntime-gpu` and install `onnxruntime`.

`onnxruntime-gpu` does not come with CUDA and cuDNN; it uses the ones of PyTorch, so its version has to be built for the same CUDA as the PyTorch of the WebUI. `onnxruntime-gpu` 1.32 is built for CUDA 13 and cuDNN 9, which is what PyTorch `cu130` has. If they do not match, the tagger says so in the console and runs on the CPU.

Measured with `onnxruntime-gpu` 1.32.0, PyTorch 2.14 `cu130` and an RTX 4090, per image and without loading the image:

| Model | CPU | GPU | Video memory while loaded |
| --- | --- | --- | --- |
| WD EVA02 Large v3 | 0.83 s | 0.026 s | about 2.1 GB |

The confidences differ slightly between CPU and GPU (less than 0.004 in this test), so a tag right at the threshold can come out differently. That is because newer NVIDIA cards calculate with fewer digits (TF32) unless told not to, which is a fifth to two thirds faster. JoyTag is the one model for which it mattered, up to 0.04, so for JoyTag it is turned off: it is a fifth slower than it could be (8.2 instead of 6.7 ms an image) and gives the same on GPU and CPU (0.0001).

Things to know:

- A loaded model keeps its video memory, 1.5 to 3.5 GB, until you press *Unload all interrogate models*, and the WebUI does not count it when it loads a checkpoint. Tick *Unload model after running* if you are short of video memory.
- When you interrogate with another model, the models that were loaded are unloaded first, so there is only one at a time. To compare models on many images without loading them again and again, turn off *Unload the other models when one is used* in the *Settings* tab: four of them took 6.4 GB in a test. The API never unloads a model by itself.
- Have only one of `onnxruntime` and `onnxruntime-gpu` installed. Other packages (insightface, for one) depend on `onnxruntime`, so `pip` may report that as missing, or install it next to `onnxruntime-gpu` when you install such a package later. In that case uninstall both and install `onnxruntime-gpu` again.

`--additional-device-ids gpu:1` selects another GPU, and `--additional-device-ids cpu:0` keeps the tagger on the CPU.

## API

Start the WebUI with `--api`. With `--api-auth` the same credentials are required here.

| Endpoint | |
| --- | --- |
| `GET /tagger/v1/interrogators` | The names of the models. |
| `POST /tagger/v1/interrogate` | Interrogate one image. |
| `POST /tagger/v1/unload-interrogators` | Free the memory of all loaded models. |

The request of `interrogate`:

```json
{
  "image": "<the image file, base64 encoded>",
  "model": "wd-vit-tagger-v3",
  "threshold": 0.35,
  "character_threshold": 0.85
}
```

`threshold` is `0` when left out, which returns every tag. `character_threshold` is the same as `threshold` when left out. The response has the confidences of the tags above the thresholds, and of all ratings:

```json
{
  "caption": {
    "tag": {"1girl": 0.99, "solo": 0.97},
    "rating": {"general": 0.92, "sensitive": 0.07, "questionable": 0.0, "explicit": 0.0}
  }
}
```

The tags of the API are as the model names them (`long_hair`): the settings of the tab, such as replacing underscores or the keep and exclude tags, are not applied.

## Differences from the original

Changed to make it work on Forge Neo:

- Everything that Forge Neo, Gradio 4 and Pydantic 2 removed or renamed.
- An uploaded image is interrogated once, not twice.
- Clicking a tag works again, also for tags with quotes or brackets in them.

Removed:

- **DeepDanbooru models** and everything that needed TensorFlow, including the *huge batch query* mode and the `--deepdanbooru-projects-path` option. The tagger only runs ONNX models now, and no longer installs TensorFlow.
- **The queue of the API** (`queue` and `name_in_queue`). An interrogation is one request with one response.
- The WD14 v1 and v2 models, the ML-Danbooru models, and the two smallest WD v3 models (ConvNeXT and ViT): the models that are left do better. A WD model can still be used as a [local model](#local-models).
- The `shell_scripts` folder and the contribution guide of the original.
- The *Store images in database* setting.

Changed in behavior:

- The names of the models in the API are the names of their HuggingFace repositories. `wd-swinv2-tagger-v3` for example.
- The default model is WD EVA02 Large v3, not the last one in the list.
- Character tags have their own threshold, which is also that of the series tags.
- The settings of the tab are read at the moment you interrogate. In the original each field was sent to the server when you left it, which could get out of step with the screen and had to wait for a running image generation.
- *Multi string search* searches for the plain strings you type, not for regular expressions.
- *Maximum number of tags to be shown in the UI* is only that. In the original a tags file had no more tags than that either, 100 by default.
- Picking a model sets the thresholds to those of its author.
- Using a model unloads the other ones.
- The name: Tagger, in the README and the console.
- The JSON database (`db.json`) is off by default, and has a format of its own: per image the size, time and checksum of the file, and per checksum the confidences of each model. A `db.json` of the original is not read, and is replaced.
- Tags with a confidence below 0.005 (0.2 for Camie Tagger and the CL Taggers) are dropped right away. They were never shown, but could be kept with *Keep tag*.
- *Combine interrogations* combines every interrogation since it was ticked. In the original only results that came from the cache were combined.
- Any folder in `models/TaggerOnnx` is accepted as a local model.

Added:

- The WD v3 models, PixAI Tagger v0.9, Camie Tagger v2, CL Tagger 1.02 and v2.01a, and JoyTag.
- The *Tags* box with a copy button.
- `character_threshold` in the API.
- The thresholds that CL Tagger v2 has for each of its tags.
- A hint in the console when there is an NVIDIA card that onnxruntime cannot use.
- A directory of images is read in several threads, which makes it two to four times as fast.
- Progress and an *Interrupt* button for a directory of images.
- *When the tags file exists*: overwrite, skip the image or append.
- Every browser session has its own results. In the original two tabs or two users shared one, and saw and changed each other's.
- Local models can be of any of the kinds in the list, not only WD taggers.
- pandas and OpenCV are no longer needed. The images for the WD taggers are resized by Pillow, as the demo of those models does, which changes the confidences a little (up to 0.04 in a test). An image smaller than the model takes is now enlarged; it used to be put in the middle of a white square, which gave worse tags.
- Tests that run without the WebUI: `python -m unittest discover -s tests -t .`
- *Character tags first* and *Add the rating as a tag*.

## Credits

- [toriato](https://github.com/toriato/stable-diffusion-webui-wd14-tagger) wrote the original extension, and [picobyte](https://github.com/picobyte/stable-diffusion-webui-wd14-tagger) maintained the fork this one is based on.
- [SmilingWolf](https://huggingface.co/SmilingWolf) made the WD tagger models, and the image preprocessing is taken from the demo of those models.
- PixAI Tagger is by [PixAI](https://huggingface.co/pixai-labs/pixai-tagger-v0.9), Camie Tagger by [Camais03](https://huggingface.co/Camais03/camie-tagger-v2), the CL Taggers by [cella110n](https://huggingface.co/cella110n) and JoyTag by [fancyfeast](https://huggingface.co/fancyfeast/joytag). How their images are prepared follows the code of their authors.

The original extension states its copyright as: public domain, except borrowed parts (e.g. `dbimutils.py`).
