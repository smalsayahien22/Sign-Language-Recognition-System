# Does a closer camera hurt the model? (offline test)

Made by `scripts/distance_test.py`. 50 random videos of person 03 (unseen by the holdout_03 model, one random video per draw, seed 3); every frame is cropped at the centre and enlarged back to the full size (zoom 1.3 / 1.6 = the camera is 1.3 / 1.6 times closer). The SAME extraction (MediaPipe settings of the dataset), preparation and model are used for every version. 'stored' = the stored features of the dataset; 1.0 = re-extracted without zoom.

| version | videos | top-1 | probability of the true word | accepted by the game (>= 1 star) | 3 stars | left hand found | right hand found | shoulders found | videos where a wrist/hand leaves the picture |
|---|---|---|---|---|---|---|---|---|---|
| stored features | 50 | 78% | 65% | 86% | 70% | 96% | 97% | 100% | 0% |
| zoom 1.0 (re-extracted) | 50 | 78% | 65% | 86% | 70% | 96% | 97% | 100% | 0% |
| zoom 1.3 (re-extracted) | 50 | 78% | 66% | 84% | 70% | 97% | 81% | 100% | 2% |
| zoom 1.6 (re-extracted) | 50 | 66% | 56% | 82% | 60% | 94% | 40% | 100% | 8% |

## Reading

- The re-extraction without zoom reproduces the stored features exactly (checked in the code), so the differences below come from the zoom only.
- Top-1: 78% (no zoom) -> 78% (zoom 1.3) -> 66% (zoom 1.6); accepted by the game: 86% -> 84% -> 82%; probability of the true word: 65% -> 66% -> 56%.
- What changes with the zoom is the hands, not the shoulders: the right hand is found in 97% -> 81% -> 40% of the frames. The right hand of the signers rests low in the picture, so the zoom cuts it off at the BOTTOM edge first and it is no longer detected. Hands leaving the picture on the left, right or top (what the game warns about; the bottom edge is not counted, see sign_logic.hands_out_of_frame) happen in 0% -> 2% -> 8% of the videos. So being close hurts when the hands get cut by the picture; a moderate zoom (1.3) did not change top-1.
- 50 videos: the uncertainty of each percentage is about +-14 points (95%), so only large differences mean something (the -12 points at zoom 1.6 are at the edge).
- A crop-and-enlarge is not a real closer camera: the enlarged picture is blurrier than a real closer shot (it cannot show a benefit of more pixels on the hands).
