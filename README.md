# WD14 Tagger for Stable Diffusion WebUI Forge Neo

Interrogate booru style tags from a single image or a whole directory of images, inside [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo).

[日本語版 README はこちら](README_ja.md) | [README of the original extension](original_readme.md)

This is a fork of [picobyte/stable-diffusion-webui-wd14-tagger](https://github.com/picobyte/stable-diffusion-webui-wd14-tagger), which no longer loads on Forge Neo. It was made to work there and then cleaned up; see [Differences from the original](#differences-from-the-original) for what changed. It is developed and tested on Forge Neo only (neo 2.33.1, Python 3.13). It is not meant for Automatic1111's WebUI or the original Forge: use the original extension there.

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

The images are read and resized in several threads while the model works. On an RTX 4090 that took 200 images of about a megapixel from 14 to 30 images per second with WD EVA02 Large v3, and from 15 to 59 with WD14 MOAT v2.

The WD v3 models can also be given several images at once, see *Images the model is given at once* in the *Settings* tab. That gains little and costs video memory: with WD EVA02 Large v3, 4 images at once were 10% faster than 1 and took 3 GB instead of 2 GB; 8 at once were no faster than 4 and took 4.8 GB.

### Settings on the tab

Every setting is read when you press an *Interrogate* button, so what you see on screen is what is used.

| Setting | What it does |
| --- | --- |
| Interrogator | The model. The list is ordered best first; local models come last. |
| Weight threshold | A tag needs at least this confidence. At `1` no general tags are returned, which leaves the character tags. |
| Character tag threshold | The same for tags that name a character, which need more confidence to be right. At `1` no character tags are returned. Only the WD models know which tags are characters. |
| Min tag fraction in batch and interrogations | With several images or combined interrogations: the part of them in which a tag must pass the threshold. |
| Combine interrogations | Add the next interrogation to the result instead of replacing it, to combine models or images. |
| Unload model after running | Free the memory of the model after each interrogation. |
| Character tags first | Put the character tags in front of the other tags, in the *Tags* box and in the tags files. |
| Add the rating as a tag | Add the most likely rating (`general`, `sensitive`, `questionable` or `explicit`) as the last tag, in the *Tags* box and in the tags files. |
| Additional tags | Always added, in front. |
| Keep tag | Tags that are included whatever their confidence. Plain text. |
| Exclude tag | Tags that are never included. Regular expressions, matched against the whole tag, ignoring case. |
| Search tag / Replace tag | Rename tags: the n-th search expression is replaced by the n-th replace tag. The search tags are regular expressions like the exclude tags. |
| Multi string search | Only show the tags that contain one of these strings. *Move visible tags to ...* adds the shown tags to the keep or exclude tags. |
| Preset | Save all of the above under a name, and load it again. |

### Settings in the *Settings* tab

Under *Settings* -> *Tagger*:

| Setting | Default |
| --- | --- |
| Tag file output format. `[name]`, `[extension]`, `[hash:<algorithm>]` and `[output_extension]` are replaced. | `[name].[output_extension]` |
| Maximum number of tags to be shown in the UI | 100 |
| Images the model is given at once, for a directory of images. Only the WD v3 models take more than one; more is a little faster and takes more video memory. | 1 |
| Glob recursively with input directory pattern | on |
| Auto load and save JSON database: keeps the confidences of a batch in a `db.json` in its output directory, so that a later run does not need the model again | off |
| Store images in database | off |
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
| WD ConvNeXT v3 | `wd-convnext-tagger-v3` | [SmilingWolf](https://huggingface.co/SmilingWolf/wd-convnext-tagger-v3) |
| WD ViT v3 | `wd-vit-tagger-v3` | [SmilingWolf](https://huggingface.co/SmilingWolf/wd-vit-tagger-v3) |
| WD14 MOAT v2 | `wd-v1-4-moat-tagger-v2` | [SmilingWolf](https://huggingface.co/SmilingWolf/wd-v1-4-moat-tagger-v2) |
| WD14 SwinV2 v2 | `wd-v1-4-swinv2-tagger-v2` | [SmilingWolf](https://huggingface.co/SmilingWolf/wd-v1-4-swinv2-tagger-v2) |
| WD14 ConvNeXTV2 v2 | `wd-v1-4-convnextv2-tagger-v2` | [SmilingWolf](https://huggingface.co/SmilingWolf/wd-v1-4-convnextv2-tagger-v2) |
| WD14 ConvNeXT v2 | `wd-v1-4-convnext-tagger-v2` | [SmilingWolf](https://huggingface.co/SmilingWolf/wd-v1-4-convnext-tagger-v2) |
| WD14 ViT v2 | `wd-v1-4-vit-tagger-v2` | [SmilingWolf](https://huggingface.co/SmilingWolf/wd-v1-4-vit-tagger-v2) |
| ML-Danbooru Caformer dec-5-97527 | `mld-caformer.dec-5-97527` | [deepghs](https://huggingface.co/deepghs/ml-danbooru-onnx) |
| ML-Danbooru TResNet-D 6-30000 | `mld-tresnetd.6-30000` | [deepghs](https://huggingface.co/deepghs/ml-danbooru-onnx) |

Downloaded models are kept in the HuggingFace cache directory. Forge Neo sets that to `models/diffusers` of the WebUI, unless you set the `HF_HOME` environment variable yourself. You can change it in the settings.

### Local models

To use a model without downloading, or one that is not in the list, make a folder for it in `models/TaggerOnnx` with exactly one `.onnx` file and its `selected_tags.csv`:

```
models/
└╴TaggerOnnx/
  └╴my-tagger/
    ├╴model.onnx
    └╴selected_tags.csv
```

The folder name becomes the name of the model. It has to be a model in the format of the WD taggers. A folder named like one of the API names above, e.g. `wd-vit-tagger-v3`, replaces the download of that model. Use `--onnxtagger-path` to keep these folders somewhere else. Press the refresh button next to *Interrogator* after adding one.

## Running on the GPU

The tagger runs on the CPU unless a GPU build of onnxruntime is installed, and the installer only installs the CPU build. On the CPU a single image takes a moment; for large batches the GPU is worth it.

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
| WD14 MOAT v2 | 0.33 s | 0.02 s | about 1 GB |

The confidences differ slightly between CPU and GPU (less than 0.004 in this test), so a tag right at the threshold can come out differently.

Things to know:

- A loaded model keeps its video memory until you press *Unload all interrogate models*, and the WebUI does not count it when it loads a checkpoint. Tick *Unload model after running* if you are short of video memory.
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
- The WD14 v1 models.
- The `shell_scripts` folder and the contribution guide of the original.

Changed in behavior:

- The names of the models in the API are the names of their HuggingFace repositories. `wd14-vit.v2` for example became `wd-v1-4-vit-tagger-v2`.
- The default model is WD EVA02 Large v3, not the last one in the list.
- Character tags have their own threshold.
- The settings of the tab are read at the moment you interrogate. In the original each field was sent to the server when you left it, which could get out of step with the screen and had to wait for a running image generation.
- *Multi string search* searches for the plain strings you type, not for regular expressions.
- The JSON database (`db.json`) is off by default.
- Any folder in `models/TaggerOnnx` is accepted as a local model.

Added:

- The WD v3 models.
- The *Tags* box with a copy button.
- `character_threshold` in the API.
- A directory of images is read in several threads, which makes it two to four times as fast.
- Every browser session has its own results. In the original two tabs or two users shared one, and saw and changed each other's.
- Tests that run without the WebUI: `python -m unittest discover -s tests -t .`
- *Character tags first* and *Add the rating as a tag*.

## Credits

- [toriato](https://github.com/toriato/stable-diffusion-webui-wd14-tagger) wrote the original extension, and [picobyte](https://github.com/picobyte/stable-diffusion-webui-wd14-tagger) maintained the fork this one is based on.
- [SmilingWolf](https://huggingface.co/SmilingWolf) made the WD tagger models, and the image preprocessing is taken from the demo of those models.
- The ML-Danbooru models are served as ONNX by [deepghs](https://huggingface.co/deepghs/ml-danbooru-onnx).

The original extension states its copyright as: public domain, except borrowed parts (e.g. `dbimutils.py`).
