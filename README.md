# optical-flow-network

Given two frames of a video, say where every pixel of the first has moved to in the second. A small network of the
RAFT design, written and trained from scratch in PyTorch on synthetic scenes where the true motion is known exactly,
then tested on scenes it has not seen and on real driving footage, against a single-pass network of the same size and
two classical methods from OpenCV.

On new synthetic scenes the network's average error is 0.60 pixels, against 2.67 for the best classical method,
OpenCV's DIS. On real driving footage, which it never trained on, it is behind DIS (4.47 pixels against 3.19): it is
better on pixels that move less than 15 pixels and much worse on the fastest ones.

## Results

Each network was trained for 6,000 steps of 16 scenes on an Apple M3 Pro: 89 minutes for the refiner, 59 for the
refiner with one correlation level and 10 for the direct network. All were then tested on 500 new scenes built from
700 pet photos that training never used, on the same scenes with the motion doubled, and on 150 pairs of frames from a
KITTI drive. The error is the end-point error: the distance in pixels between the motion found and the true motion,
averaged over every pixel where the truth is known. Answering "nothing moved" scores the mean motion itself.

![Error of every method on the three tests, the refiner's error against the number of refinement steps, and error by how far a pixel moved](docs/overview.png)

| Mean error (pixels) | New scenes | Twice the motion | Real driving |
|---|---|---|---|
| **Refiner** | **0.60** | 2.94 | 4.47 |
| Refiner, one correlation level | 0.62 | **2.92** | 4.20 |
| Direct network | 2.00 | 6.79 | 7.28 |
| DIS (OpenCV) | 2.67 | 6.30 | **3.19** |
| Farneback (OpenCV) | 3.49 | 7.18 | 6.21 |
| "Nothing moved" | 5.87 | 11.73 | 11.30 |

Share of pixels that are badly wrong, by more than 3 pixels and more than 5% of their motion (the measure KITTI uses):

| | New scenes | Twice the motion | Real driving |
|---|---|---|---|
| **Refiner** | **3.3%** | **10.7%** | 23.5% |
| Refiner, one correlation level | 3.4% | 10.8% | 22.0% |
| Direct network | 15.9% | 43.9% | 46.9% |
| DIS (OpenCV) | 19.2% | 28.9% | **21.5%** |
| Farneback (OpenCV) | 28.7% | 39.1% | 35.7% |

On real driving, by how far the pixel truly moved:

| Mean error (pixels) | 0 to 5 px | 5 to 15 px | 15 px and more |
|---|---|---|---|
| **Refiner** | **0.74** | 1.68 | 13.28 |
| Refiner, one correlation level | 0.76 | **1.55** | 12.46 |
| Direct network | 0.85 | 3.93 | 20.34 |
| DIS (OpenCV) | 1.45 | 1.76 | **7.49** |
| Farneback (OpenCV) | 1.02 | 3.23 | 17.14 |

The refiner was trained with 8 refinement steps; at test time it can take any number:

| Refinement steps | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| New scenes | 1.31 | 0.84 | 0.65 | **0.60** | 0.61 | 0.65 |
| Twice the motion | 5.81 | 4.43 | 3.48 | 2.94 | 2.80 | **2.79** |
| Real driving | 7.13 | 5.96 | 5.07 | 4.47 | 4.11 | **3.91** |

- **Far ahead on scenes like the ones it trained on.** 0.60 pixels against 2.67 for DIS, and 3.3% of pixels badly
  wrong against 19.2%. It also does better where a pixel is hidden in the second frame and there is nothing to match:
  1.53 pixels there against 5.65 for DIS.
- **On real driving the whole gap is in the fastest pixels.** Below 5 pixels of motion its error is half that of DIS
  (0.74 against 1.45), from 5 to 15 pixels the two are level, and above 15 it is far behind (13.28 against 7.49). With
  the synthetic motion doubled it still beats DIS on the fastest pixels (14.6 against 27.1), so it is fast *real*
  motion it gets wrong. In this drive 27% of the scored pixels move 15 pixels or more; 81% of those are in the lower
  half of the frame and 71% in its outer fifths, close to the camera, where the world streams outward as the car
  drives forward. The flat training layers only ever slide, turn and scale. That this is the cause is a guess, not
  tested.
- **More steps at test time help on harder input.** Going from the 8 steps of training to 32 lowers the error on real
  driving from 4.47 to 3.91 pixels, still behind DIS. On scenes like the training ones, 8 steps is already the best.
- **The similarity lookup earns its keep; the pyramid did not, here.** The direct network has as many parameters as the
  refiner (1.30 million against 1.13) but no lookup. It beats both classical methods on new scenes (2.00 pixels) and falls apart on real driving
  (7.28, worse than Farneback). Dropping the refiner from three correlation levels to one changed nothing that a second
  training run could not (0.62 against 0.60 pixels, 4.20 against 4.47 on real driving) and halved the run time. At
  this frame size the single level already looks up to 12 pixels around the current guess at every step, and the guess
  moves.
- **The classical methods are much faster.** One 128 x 128 pair takes the refiner 41 ms on the M3 Pro's GPU with 8
  steps, the one-level refiner 20 ms and the direct network 2.3 ms. DIS takes 1.7 ms and Farneback 2.1 ms on the CPU.

![Flow found on four new scenes; colour gives the direction of motion and its strength the speed](docs/examples.png)

The pictures show what the numbers average over: DIS and Farneback smear motion across object edges, the direct network
finds the right motion in roughly the right place with soft edges, and the refiner follows the outlines.

## How it works

1. **Training scenes with exact answers** ([`flow/scenes.py`](flow/scenes.py)). A background photo and one to three
   animals cut out of other photos along their hand-drawn outlines. Every layer is placed with its own scale, rotation
   and shift, then moved a little for the second frame, so the motion of every pixel is known, and so is whether it
   is hidden in the second frame. Scenes are made as training goes; none is seen twice. This is the idea of
   FlyingChairs (Dosovitskiy et al., 2015).
2. **The refiner** ([`flow/model.py`](flow/model.py), 1.13 million parameters) follows RAFT (Teed and Deng, 2020):
   - features of both frames at a quarter of the resolution;
   - the similarity of every pixel of frame 1 to every pixel of frame 2, pooled into three levels so that both small
     and large motions are within reach;
   - a recurrent unit that looks up the similarities around where each pixel currently lands and corrects the flow,
     eight times in training with the same weights;
   - a learned upsampling back to full resolution.

   A variant with one correlation level instead of three (`refiner-one-level`) asks whether the pyramid is needed.
3. **The direct network** (1.30 million parameters) stacks the two frames and outputs the flow in one pass, as
   FlowNetS did. It is the baseline for the question "does the similarity lookup earn its keep?".
4. **A test on real footage** ([`flow/kitti.py`](flow/kitti.py)). On a KITTI drive, a LiDAR point and the car's known
   motion give the exact flow of everything that stands still: buildings, road, parked cars. The networks never saw
   a real pair of frames.

PyTorch cannot train through its own `grid_sample` on Apple GPUs, so the similarity lookup uses a sampler written
with `gather`; a test holds it to PyTorch's result.

## Limits

- **Flat layers, not a 3-D world.** Training motion is cut-outs sliding, turning and scaling over a photo. There is
  no depth, no bending, and no lighting change between frames beyond a little brightness and contrast jitter.
- **Small frames**: 128 x 128 in training, 416 x 128 on the driving test.
- **The real test scores still things only.** Where a LiDAR point lies on a moving car the "true" flow is wrong, and
  LiDAR covers the lower part of the picture sparsely. It is one drive.
- **Each network was trained once**, with one seed, so differences of a few hundredths of a pixel between them mean
  nothing.
- Trained weights are not included: the copyright of the pet photos remains with their owners.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
```

The tests need no data. To train, download `images.tar.gz` and `annotations.tar.gz` from the
[Oxford-IIIT Pet page](https://www.robots.ox.ac.uk/~vgg/data/pets/) (about 800 MB) and unpack both in
`../datasets/oxford-pets`. For the driving test, download from the
[KITTI raw data page](https://www.cvlibs.net/datasets/kitti/raw_data.php) the synced drive 2011_09_30_drive_0027 and
the calibration for 2011_09_30, and from the [odometry page](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)
the ground-truth poses, into `../datasets/kitti-raw`, `../datasets/kitti-raw-calib` and `../datasets/kitti-poses`.

```bash
python3 train.py --model refiner             # or refiner-one-level, direct
python3 evaluate.py                          # networks and classical methods, synthetic and real
python3 scripts/plot.py
python3 scripts/fast_pixels.py               # where the fastest pixels of the drive are
```

## Tests

17 tests. Scenes: layers placed where asked; the true flow turning frame 2 back into frame 1 on visible pixels; no
motion giving zero flow; more motion and other seeds; warping; reading the photos. Network: the sampler against
PyTorch's; the lookup finding a shifted copy at every level; the learned upsampling; shapes and saving; the loss
weighing later iterations more; a small network learning to follow a shift. Scoring: the error measures on cases
worked out by hand; the classical methods following a shift; the wrapper that runs a network over many frames.
Driving: the flow of a still point when the camera moves, and intrinsics after resizing.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). The Oxford-IIIT Pet dataset is by Parkhi, Vedaldi, Zisserman and Jawahar; KITTI is by
Geiger, Lenz, Stiller and Urtasun. Neither is included.
