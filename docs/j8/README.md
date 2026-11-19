# J8: training LeWM on Doom through H-JEPA's code

The files here are derived from [H-JEPA](https://github.com/kevinghst/H-JEPA) at commit `97054ec`, which is
under the MIT licence (`LICENSE-H-JEPA`, copyright Wancong Zhang, Basile Terver, Mike Rabbat, Yann LeCun and
Randall Balestriero).

| File | What it is |
|---|---|
| `hjepa_mac.diff` | the changes made to H-JEPA's code so it trains on Apple's GPU with 96 × 128 frames |
| `base_doom.yaml` | shared settings, adapted from H-JEPA's `h_jepa/config/train/base/cube.yaml` |
| `doom_lewm.yaml`, `doom_lewm_idm.yaml` | the T2 and T3 models |

To use them: clone H-JEPA at that commit, apply the diff with `git apply`, and copy `base_doom.yaml` to
`h_jepa/config/train/base/doom.yaml` and the other two to `h_jepa/config/train/`. The data files are written by
`jepa/j8_data.py`.
