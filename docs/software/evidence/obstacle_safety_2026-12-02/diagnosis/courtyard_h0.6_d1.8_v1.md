# courtyard_h0.6_d1.8_v1

Original command: FORWARD {'left_right': 0, 'forward_backward': 15, 'up_down': 0, 'yaw': 0, 'state': 'FORWARD', 'reason': 'center clear beyond hysteresis for recovery frames'}; GT controller: BRAKE.

| Sector | GT min m | GT P10 m | DA3 min m | DA3 P10 m | DA3 valid coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| left | 1.82349 | 1.85354 | 2.37958 | 2.40597 | 1.00000 |
| center | 1.76902 | 1.77668 | 2.23427 | 2.26029 | 1.00000 |
| right | 1.66675 | 1.69396 | 2.09298 | 2.12457 | 1.00000 |

Original inference: 111.256 ms. Offline replay age: 0 SIM seconds. Original acquisition-to-decision WALL age was not recorded.

ROI rectangles: {'left': [0, 72, 213, 306], 'center': [213, 72, 426, 306], 'right': [426, 72, 640, 306]}. GT near pixels: 19188; largest connected support: 19188.

Classification: primarily DA3 overestimation. No predicted <=1.8m pixel exists anywhere inside the original center ROI. Percentile/window/component methods at the original threshold cannot recover that absent signal.

Adjacent scan frames (pose/angle changes, not continuous video):

[
  {
    "id": "courtyard_h0.6_d1.8_v0",
    "height": 0.6,
    "distance": 1.8,
    "view": 0,
    "capture": 3.04,
    "confirmed_miss": false,
    "GT_min": 1.7686223983764648,
    "predicted_min": 2.224470615386963
  },
  {
    "id": "courtyard_h0.6_d1.8_v1",
    "height": 0.6,
    "distance": 1.8,
    "view": 1,
    "capture": 3.24,
    "confirmed_miss": true,
    "GT_min": 1.7690248489379883,
    "predicted_min": 2.234273672103882
  },
  {
    "id": "courtyard_h0.6_d2.5_v0",
    "height": 0.6,
    "distance": 2.5,
    "view": 0,
    "capture": 3.44,
    "confirmed_miss": false,
    "GT_min": 2.07896089553833,
    "predicted_min": 2.3781697750091553
  }
]

RGB: outputs/simulation/realism_study/corpus_v2/courtyard/courtyard_h0.6_d1.8_v1_rgb.png
GT: outputs/simulation/realism_study/corpus_v2/courtyard/courtyard_h0.6_d1.8_v1_gt.npy
Raw DA3: outputs/simulation/da3_improvement/baseline_reproduction/baseline/courtyard_h0.6_d1.8_v1.npy
