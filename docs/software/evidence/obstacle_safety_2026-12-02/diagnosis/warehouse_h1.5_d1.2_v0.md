# warehouse_h1.5_d1.2_v0

Original command: FORWARD {'left_right': 0, 'forward_backward': 15, 'up_down': 0, 'yaw': 0, 'state': 'FORWARD', 'reason': 'center remains clear'}; GT controller: BRAKE.

| Sector | GT min m | GT P10 m | DA3 min m | DA3 P10 m | DA3 valid coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| left | 1.12841 | 1.13729 | 1.70477 | 1.73584 | 1.00000 |
| center | 1.17908 | 1.20365 | 1.80269 | 1.81903 | 1.00000 |
| right | 1.23423 | 1.24517 | 1.87907 | 1.90459 | 1.00000 |

Original inference: 124.130 ms. Offline replay age: 0 SIM seconds. Original acquisition-to-decision WALL age was not recorded.

ROI rectangles: {'left': [0, 72, 213, 306], 'center': [213, 72, 426, 306], 'right': [426, 72, 640, 306]}. GT near pixels: 21798; largest connected support: 16758.

Classification: primarily DA3 overestimation. No predicted <=1.8m pixel exists anywhere inside the original center ROI. Percentile/window/component methods at the original threshold cannot recover that absent signal.

Adjacent scan frames (pose/angle changes, not continuous video):

[
  {
    "id": "warehouse_h1.5_d0.8_v1",
    "height": 1.5,
    "distance": 0.8,
    "view": 1,
    "capture": 9.12,
    "confirmed_miss": true,
    "GT_min": 0.7862332463264465,
    "predicted_min": 2.049905776977539
  },
  {
    "id": "warehouse_h1.5_d1.2_v0",
    "height": 1.5,
    "distance": 1.2,
    "view": 0,
    "capture": 9.32,
    "confirmed_miss": true,
    "GT_min": 1.1790822744369507,
    "predicted_min": 1.8026853799819946
  },
  {
    "id": "warehouse_h1.5_d1.2_v1",
    "height": 1.5,
    "distance": 1.2,
    "view": 1,
    "capture": 9.52,
    "confirmed_miss": false,
    "GT_min": 1.1793497800827026,
    "predicted_min": 1.1691726446151733
  }
]

RGB: outputs/simulation/realism_study/corpus_v2/warehouse/warehouse_h1.5_d1.2_v0_rgb.png
GT: outputs/simulation/realism_study/corpus_v2/warehouse/warehouse_h1.5_d1.2_v0_gt.npy
Raw DA3: outputs/simulation/da3_improvement/baseline_reproduction/baseline/warehouse_h1.5_d1.2_v0.npy
