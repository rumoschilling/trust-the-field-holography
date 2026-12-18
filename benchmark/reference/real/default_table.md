| method | crop kind | n crops x groups | error (rad) | without plane (rad) | vs best classical (paired, %) |
|---|---|---|---|---|---|
| best classical | particle | 12 | 0.053 | 0.051 | — |
| best classical | film edge | 8 | 0.042 | 0.042 | — |
| best classical | flat | 20 | 0.041 | 0.041 | — |
| our network | particle | 12 | 0.049 | 0.046 | -9.2 [-15.2, -3.6] |
| our network | film edge | 8 | 0.038 | 0.037 | -10.2 [-14.5, -5.0] |
| our network | flat | 20 | 0.041 | 0.040 | -1.1 [-7.2, +6.8] |
| published default | particle | 12 | 0.063 | 0.060 | +17.8 [+9.3, +26.3] |
| published default | film edge | 8 | 0.049 | 0.049 | +17.3 [+7.3, +30.7] |
| published default | flat | 20 | 0.052 | 0.052 | +27.2 [+17.2, +39.8] |

Error = unbiased estimate against two averages of held-out images; squared errors can come out slightly negative per crop and are clipped at 0 only for the paired ratio. Crops share images: the intervals are too narrow.
