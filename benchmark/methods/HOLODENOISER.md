# HoloDenoiser: adapter as a description only

HoloDenoiser's repository has no licence, so none of its code (and none of our patches to it) is
copied here. Anybody with their own copy can write the adapter in about ten lines:

1. Load their Keras model with their code (`keras.models.load_model(path, custom_objects=...)`,
   as their README says). TensorFlow is then needed in addition to `requirements.txt`.
2. In `reconstruct(objects, references, info)`: pass every raw image (objects and references, each
   `(S, S)`, scaled as their training data) through the model one by one; it returns a denoised
   hologram of the same size.
3. Reconstruct the denoised series like a hologram series without a network, e.g. with
   `benchmark/methods/classical.py` (call its `reconstruct` on the denoised images) or with the
   side-band step of `benchmark/example_method.py` (their paper uses an aperture of about a third
   of the carrier frequency, 8th-order Butterworth).
4. Return the phase.

Their model was trained on 256 px holograms of their own instrument. We retrained it at reduced
scale on our simulator (`holodenoiser_test/`); call that a "reduced-scale retraining", not a test
of HoloDenoiser itself.
