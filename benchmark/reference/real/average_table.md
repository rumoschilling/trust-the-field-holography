| method | crop kind | n crops x groups | error (rad) | without plane (rad) | vs best classical (paired, %) |
|---|---|---|---|---|---|
| best classical | particle | 12 | 0.053 | 0.051 | — |
| best classical | film edge | 8 | 0.042 | 0.042 | — |
| best classical | flat | 20 | 0.041 | 0.041 | — |
| our network | particle | 12 | 0.049 | 0.046 | -9.2 [-15.2, -3.6] |
| our network | film edge | 8 | 0.038 | 0.037 | -10.2 [-14.5, -5.0] |
| our network | flat | 20 | 0.041 | 0.040 | -1.1 [-7.2, +6.8] |
| plain average | particle | 12 | 0.125 | 0.102 | +133.6 [+94.3, +173.6] |
| plain average | film edge | 8 | 0.054 | 0.053 | +28.6 [+17.4, +40.2] |
| plain average | flat | 20 | 0.048 | 0.048 | +16.8 [+9.2, +26.6] |

Error = unbiased estimate against two averages of held-out images; squared errors can come out slightly negative per crop and are clipped at 0 only for the paired ratio. Crops share images: the intervals are too narrow.
