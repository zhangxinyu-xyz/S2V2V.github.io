"""S2V2V: training-free video-to-video generation with sparse points and motion guidance (BMVC 2025).

Importing this package puts ``third_party/`` first on ``sys.path`` so that ``import diffusers`` resolves to the
vendored, modified diffusers (0.31.0.dev0). The modifications are required:
  * ``TransformerTemporalModel.forward`` stores its output in ``self.hidden_states`` (the temporal features F),
  * ``AttnProcessor2_0`` computes attention explicitly (softmax(QK^T)V) instead of calling SDPA,
    which changes the numerics, so results are only reproducible with this copy.
"""
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_THIRD_PARTY = os.path.join(_REPO_ROOT, "third_party")
if _THIRD_PARTY not in sys.path:
    sys.path.insert(0, _THIRD_PARTY)

if "diffusers" in sys.modules and not os.path.abspath(sys.modules["diffusers"].__file__).startswith(_THIRD_PARTY):
    raise ImportError(
        "A different `diffusers` was imported before `s2v2v`. Import `s2v2v` first so that the vendored copy in "
        f"{_THIRD_PARTY} is used."
    )

REPO_ROOT = _REPO_ROOT
