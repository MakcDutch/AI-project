# warehouse_h1.5_d0.8_v0

Original command: FORWARD {'left_right': 0, 'forward_backward': 15, 'up_down': 0, 'yaw': 0, 'state': 'FORWARD', 'reason': 'center remains clear'}; GT controller: STOP.

| Sector | GT min m | GT P10 m | DA3 min m | DA3 P10 m | DA3 valid coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| left | 0.75227 | 0.75820 | 2.24783 | 2.30114 | 1.00000 |
| center | 0.78605 | 0.80748 | 2.41604 | 2.43263 | 1.00000 |
| right | 0.82282 | 0.83011 | 2.46447 | 2.51039 | 1.00000 |

Original inference: 116.507 ms. Offline replay age: 0 SIM seconds. Original acquisition-to-decision WALL age was not recorded.

ROI rectangles: {'left': [0, 72, 213, 306], 'center': [213, 72, 426, 306], 'right': [426, 72, 640, 306]}. GT near pixels: 21798; largest connected support: 16758.

Classification: primarily DA3 overestimation. No predicted <=1.8m pixel exists anywhere inside the original center ROI. Percentile/window/component methods at the original threshold cannot recover that absent signal.

Adjacent scan frames (pose/angle changes, not continuous video):

[
  {
    "id": "warehouse_h1.5_d0.5_v1",
    "height": 1.5,
    "distance": 0.5,
    "view": 1,
    "capture": 8.72,
    "confirmed_miss": true,
    "GT_min": 0.505029559135437,
    "predicted_min": 2.2719790935516357
  },
  {
    "id": "warehouse_h1.5_d0.8_v0",
    "height": 1.5,
    "distance": 0.8,
    "view": 0,
    "capture": 8.92,
    "confirmed_miss": true,
    "GT_min": 0.7860547304153442,
    "predicted_min": 2.4160354137420654
  },
  {
    "id": "warehouse_h1.5_d0.8_v1",
    "height": 1.5,
    "distance": 0.8,
    "view": 1,
    "capture": 9.12,
    "confirmed_miss": true,
    "GT_min": 0.7862332463264465,
    "predicted_min": 2.049905776977539
  }
]

RGB: outputs/simulation/realism_study/corpus_v2/warehouse/warehouse_h1.5_d0.8_v0_rgb.png
GT: outputs/simulation/realism_study/corpus_v2/warehouse/warehouse_h1.5_d0.8_v0_gt.npy
Raw DA3: outputs/simulation/da3_improvement/baseline_reproduction/baseline/warehouse_h1.5_d0.8_v0.npy
