# warehouse_h1.5_d0.5_v0

Original command: FORWARD {'left_right': 0, 'forward_backward': 15, 'up_down': 0, 'yaw': 0, 'state': 'FORWARD', 'reason': 'center remains clear'}; GT controller: BRAKE.

| Sector | GT min m | GT P10 m | DA3 min m | DA3 P10 m | DA3 valid coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| left | 0.47017 | 0.47387 | 2.20983 | 2.24657 | 1.00000 |
| center | 0.50503 | 0.50942 | 2.28146 | 2.30075 | 1.00000 |
| right | 0.51426 | 0.51882 | 2.32330 | 2.36948 | 1.00000 |

Original inference: 112.921 ms. Offline replay age: 0 SIM seconds. Original acquisition-to-decision WALL age was not recorded.

ROI rectangles: {'left': [0, 72, 213, 306], 'center': [213, 72, 426, 306], 'right': [426, 72, 640, 306]}. GT near pixels: 21042; largest connected support: 16380.

Classification: primarily DA3 overestimation. No predicted <=1.8m pixel exists anywhere inside the original center ROI. Percentile/window/component methods at the original threshold cannot recover that absent signal.

Adjacent scan frames (pose/angle changes, not continuous video):

[
  {
    "id": "warehouse_h1_d8_v1",
    "height": 1.0,
    "distance": 8.0,
    "view": 1,
    "capture": 8.32,
    "confirmed_miss": false,
    "GT_min": 3.712394952774048,
    "predicted_min": 2.153435707092285
  },
  {
    "id": "warehouse_h1.5_d0.5_v0",
    "height": 1.5,
    "distance": 0.5,
    "view": 0,
    "capture": 8.52,
    "confirmed_miss": true,
    "GT_min": 0.5050294995307922,
    "predicted_min": 2.2814600467681885
  },
  {
    "id": "warehouse_h1.5_d0.5_v1",
    "height": 1.5,
    "distance": 0.5,
    "view": 1,
    "capture": 8.72,
    "confirmed_miss": true,
    "GT_min": 0.505029559135437,
    "predicted_min": 2.2719790935516357
  }
]

RGB: outputs/simulation/realism_study/corpus_v2/warehouse/warehouse_h1.5_d0.5_v0_rgb.png
GT: outputs/simulation/realism_study/corpus_v2/warehouse/warehouse_h1.5_d0.5_v0_gt.npy
Raw DA3: outputs/simulation/da3_improvement/baseline_reproduction/baseline/warehouse_h1.5_d0.5_v0.npy
