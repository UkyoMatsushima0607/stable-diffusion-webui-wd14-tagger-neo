"""Install requirements for WD14-tagger (Forge Neo)."""
from launch import is_installed, run_pip  # pylint: disable=import-error

NAME = "WD14-tagger"

# import name -> pip package. Everything else the tagger needs ships with
# Forge Neo itself. tensorflow and deepdanbooru are only needed for
# DeepDanbooru projects and are installed on first use of such a model.
REQS = {
    "jsonschema": "jsonschema",
    "pandas": "pandas",
    "cv2": "opencv-python",
}

for module, package in REQS.items():
    if not is_installed(module):
        run_pip(f"install {package}", f"{NAME} requirement: {package}")

# onnxruntime-gpu provides the same module; do not install both
if not is_installed("onnxruntime"):
    run_pip("install onnxruntime", f"{NAME} requirement: onnxruntime")
