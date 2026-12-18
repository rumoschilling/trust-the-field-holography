| method | crop kind | n crops x groups | error (rad) | without plane (rad) | vs best classical (paired, %) |
|---|---|---|---|---|---|
| our network | particle | 12 | 0.049 | 0.046 | -9.2 [-15.2, -3.6] |
| our network | film edge | 8 | 0.038 | 0.037 | -10.2 [-14.5, -5.0] |
| our network | flat | 20 | 0.041 | 0.040 | -1.1 [-7.2, +6.8] |
| best classical | particle | 12 | 0.053 | 0.051 | — |
| best classical | film edge | 8 | 0.042 | 0.042 | — |
| best classical | flat | 20 | 0.041 | 0.041 | — |
| best classical, 2 px version | particle | 12 | 0.053 | 0.051 | -1.0 [-9.0, +7.8] |
| best classical, 2 px version | film edge | 8 | 0.042 | 0.042 | +0.7 [-2.0, +4.1] |
| best classical, 2 px version | flat | 20 | 0.041 | 0.041 | +0.1 [-2.3, +2.4] |

Error = unbiased estimate against two averages of held-out images; squared errors can come out slightly negative per crop and are clipped at 0 only for the paired ratio. Crops share images: the intervals are too narrow.
