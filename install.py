"""Install requirements for the tagger (Forge Neo)."""
from launch import is_installed, run_pip  # pylint: disable=import-error

NAME = "Tagger"

# Everything else the tagger needs ships with Forge Neo itself.
# onnxruntime-gpu provides the same module; do not install both
if not is_installed("onnxruntime"):
    run_pip("install onnxruntime", f"{NAME} requirement: onnxruntime")
