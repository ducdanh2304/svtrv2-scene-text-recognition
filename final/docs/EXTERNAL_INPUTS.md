# External inputs / remaining requirements

The original notebook verifies these inputs. This package includes code and the R19 payload but not large model weights or dataset pixels.

| Input | Expected identifier | Availability |
|---|---|---|
| E2E_repro_v1 | `nguynthnhthy/e2e-repo` on Kaggle; SHA256 of SHA256SUMS.txt `cc2cd18aa63a8ecb492238fb7f76f013fff8437168068e6c96685b83a558782a` | External |
| R19 | `trngti/r19-payload`; original ZIP SHA256 `a97a81b180f2154bf859f677b86315e21e9c856253c0d36cb2d5537141f99136` | Included, verified |
| P2A | `CS406_STUDENT_P2A_20261205T173930Z.zip`; SHA256 `2a6f22fc765cbf686edb5dc11e1ceab9755e0b56d71ec16bafda6cd851289d93`; manifest `007f8ff1ea3c21a6f16795933287a577d0784895de68096597a993795864b69d` | External |
| HierText test, WordArt Test A | Original notebook downloads or explicit paths | External |

E2E_repro_v1 includes official checkpoints, A123 and S2_AUG motion weights, artistic CTC and WATERec weights, historical LMDB datasets, external runtime repositories and official RGB mapping. The exact model paths, sizes and SHA256 are in `runtime/E2E_final/release_manifest.json`. Reference OpenOCR archives in `third_party/` came from the original source handoff; their equivalence to the Kaggle resource archive is not independently established. Do not substitute them silently.

No new GPU run has been performed while packaging. The original tested notebook is preserved; new source-staging and verification scripts are CPU-only.
