# Dependencies and attribution

## Self-Forcing

The generation and training code adapts the scheduling, rollout and distribution matching algorithms of [Self-Forcing](https://arxiv.org/abs/2506.08009). The [upstream Apache 2.0 license](licenses/Self-Forcing-LICENSE.txt) is included for these adaptations. The release does not bundle the upstream video models.

| Reference implementation | StreamRefine adaptation |
| --- | --- |
| `utils/scheduler.py` | [Increasing-time rectified flow](ar/streamrefine/generation/flow_scheduler.py) |
| `pipeline/self_forcing_training.py` | [Detached 3D history and differentiable Euler endpoints](ar/streamrefine/generation/whole_volume_self_forcing.py) |
| `model/dmd.py` | [Masked distribution matching with a source-conditioned teacher and a step-conditioned fake score model](ar/streamrefine/training/dmd.py) |

## VidTok

The frozen tokenizer is loaded from the [VidTok source tree](https://github.com/microsoft/VidTok) and a separately supplied KL-16 checkpoint. The bundled [adapter](ar/streamrefine/tokenizer/vidtok_kl_wrapper.py) uses a placeholder for the original training loss and checks the encoder and decoder weights. Refer to the upstream distribution for the tokenizer source and weight terms.

Other packages are listed in [requirements.txt](requirements.txt) and retain their own licenses.
