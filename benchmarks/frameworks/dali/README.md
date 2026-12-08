## 8b. DALI — Training-input preprocessing

Status: resize/crop/normalize in case 24 PASS in native/ubench/GIDS. Decode/MFCC PASS in native smoke only. Stages: [native](native/README.md) · [ubench](ubench/README.md) · [gids](gids/README.md)

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| Image decode | Decode encoded images (CPU or mixed) | Training inputs such as JPEG | Separate encoded-byte reads from host/GPU decoding stages |
| Resize / crop / normalize / color | Transform image size, regions, values, and colors | Vision-training inputs | Image-tensor region reads and output writes |
| Spectrogram / MFCC | Generate frequency/cepstral features from audio | Audio-input preprocessing | Windowed-signal reads and FFT; verify each operation's backend |

Isolated CUDA12 DALI 2.3.0 environment. Mixed decoding combines CPU and GPU work; do not label it as entirely GPU processing. Evaluate BaM at encoded-input staging or load boundaries in public GPU kernels.

[Official documentation](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/supported_ops.html). Pinned source: `upstream/dali/`; Source locations: `dali`, `docs/examples`. Environment profile: `dali`.

