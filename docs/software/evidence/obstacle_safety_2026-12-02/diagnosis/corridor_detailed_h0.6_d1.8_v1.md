# corridor_detailed_h0.6_d1.8_v1

Original command: FORWARD {'left_right': 0, 'forward_backward': 15, 'up_down': 0, 'yaw': 0, 'state': 'FORWARD', 'reason': 'center clear beyond hysteresis for recovery frames'}; GT controller: BRAKE.

| Sector | GT min m | GT P10 m | DA3 min m | DA3 P10 m | DA3 valid coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| left | 1.85178 | 1.86062 | 2.76288 | 2.80523 | 1.00000 |
| center | 1.73217 | 1.73967 | 2.54482 | 2.58543 | 1.00000 |
| right | 1.69261 | 1.69962 | 2.48225 | 2.50739 | 1.00000 |

Original inference: 145.154 ms. Offline replay age: 0 SIM seconds. Original acquisition-to-decision WALL age was not recorded.

ROI rectangles: {'left': [0, 72, 213, 306], 'center': [213, 72, 426, 306], 'right': [426, 72, 640, 306]}. GT near pixels: 42120; largest connected support: 42120.

Classification: primarily DA3 overestimation. No predicted <=1.8m pixel exists anywhere inside the original center ROI. Percentile/window/component methods at the original threshold cannot recover that absent signal.

Adjacent scan frames (pose/angle changes, not continuous video):

[
  {
    "id": "corridor_detailed_h0.6_d1.8_v0",
    "height": 0.6,
    "distance": 1.8,
    "view": 0,
    "capture": 3.04,
    "confirmed_miss": false,
    "GT_min": 1.7317758798599243,
    "predicted_min": 2.321074962615967
  },
  {
    "id": "corridor_detailed_h0.6_d1.8_v1",
    "height": 0.6,
    "distance": 1.8,
    "view": 1,
    "capture": 3.24,
    "confirmed_miss": true,
    "GT_min": 1.7321689128875732,
    "predicted_min": 2.544816493988037
  },
  {
    "id": "corridor_detailed_h0.6_d2.5_v0",
    "height": 0.6,
    "distance": 2.5,
    "view": 0,
    "capture": 3.44,
    "confirmed_miss": false,
    "GT_min": 2.227447986602783,
    "predicted_min": 2.9042673110961914
  }
]

RGB: outputs/simulation/realism_study/corpus_v2/corridor_detailed/corridor_detailed_h0.6_d1.8_v1_rgb.png
GT: outputs/simulation/realism_study/corpus_v2/corridor_detailed/corridor_detailed_h0.6_d1.8_v1_gt.npy
Raw DA3: outputs/simulation/da3_improvement/baseline_reproduction/baseline/corridor_detailed_h0.6_d1.8_v1.npy
