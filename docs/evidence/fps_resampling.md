# Frame rate of the live demo and the resampling to 30 fps

The training videos are 30 fps. The live demo stamps every camera frame with its capture time (a grabber thread, so a slow detection does not corrupt the times) and, before the preparation, resamples the stream to 30 fps by these timestamps (`prepare_data.resample_stream`; `--no-resample` switches it off). Training preprocessing is unchanged (checked: identical output on 40 stored videos).

## Measured on this machine (`python src/live_demo.py --fps-test 4`, frames discarded)

Camera: 640x480, the driver says 30 fps.

| loop | processed fps |
|---|---|
| A camera alone | 29.8 |
| B sequential read + MediaPipe | 29.4 |
| C grabber thread + MediaPipe | 30.1 (camera delivers 30.4, dropped 0) |
| **D sequential + the drawing of the first version of the demo** (6 texts, one image conversion each) | **16.4** |
| **E grabber thread + current drawing** (one conversion per frame; the drawing went from ~57 ms to ~11 ms per frame) | **25.5** (camera 30.4, 16 of ~120 frames dropped) |

So the camera itself delivers 30 fps; the first version of the demo ran at only about **16 fps** because the drawing was in the same loop as the detection, i.e. the model received a stream that was about twice as fast as the dataset. Now: ~25 fps processed, the missing frames are filled by the resampling. (D and E emulate the drawing cost; they are not the full demo with a window. Numbers vary a little between runs.)

## What a slower stream does to the model (offline simulation, no camera)

Stored features of person 03 (30 fps, unseen by the model), every k-th frame kept with its timestamp:

Top-1 on 300 videos of the held-out person (holdout_03), model holdout_03_cnn_transformer_noflip_s0:

| stream | top-1 % |
|---|---|
| 30 fps (original) | 77.0 |
| 15 fps, no resampling | 75.3 |
| 15 fps, resampled to 30 fps | 78.3 |
| 10 fps, no resampling | 72.7 |
| 10 fps, resampled to 30 fps | 76.7 |

(`scripts/simulate_slow_camera.py`; only the time axis is simulated, a real slow camera also changes the MediaPipe tracking.) Conclusion: the resampling repairs most of the loss caused by a low frame rate (about 4 points at 10 fps) but the loss on dataset videos is modest, so a low frame rate alone does not explain a very low confidence; use `--record` and `scripts/compare_live_vs_dataset.py` to see what else differs (which hand moves, shoulder width, hand detection, sign speed).
