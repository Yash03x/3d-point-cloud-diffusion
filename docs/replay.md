# Why two diffusion models share one camera

[Open the comparison](https://yash03x.github.io/?view=compare#diffusion) and drag the slider to step 0. Every point on the left should have a twin on the right. At step 100, the helix occupies a smaller part of its panel than the sine surface does. That difference is deliberate.

Our IIT Bombay team trained the two models. I built the viewer to answer a question I couldn’t answer from our final plots alone. How do two different shapes emerge from exactly the same noise?

## Keep the start fixed

Each call to [`sample`](../model.py) begins by drawing 2,048 three-dimensional points from a standard normal distribution. The [exporter](https://github.com/Yash03x/Yash03x.github.io/blob/main/tools/export_samples.py) resets the PyTorch seed to 1618 immediately before sampling each checkpoint. The exported first frames match byte for byte.

There’s a small indexing trap here. The model returns a stack of 100 intermediate states **including the starting noise** and a separate final result. Appending that result gives the slider 101 positions. Stopping at the last element of the stack would drop the model’s final step.

## Let the points set the scale

For each frame I measured the distance from the origin to the farthest point, in standardised model coordinates. Here are three frames from the published recordings.

| Step | Helix radius | Sine surface radius |
| ---: | ---: | ---: |
| 0 | 4.306 | 4.306 |
| 50 | 3.066 | 3.814 |
| 100 | 2.412 | 3.789 |

If each camera filled its panel independently, a unit of distance on the helix side would look about **57% longer** at the final step. Rotating a cloud could also change its apparent scale if the camera fitted a rectangle around the projected points.

The [renderer](https://github.com/Yash03x/Yash03x.github.io/blob/main/diffusion.js) uses the 3D radius, smooths the zoom over nearby frames and takes the larger bound for both panels. Rotation leaves that bound unchanged. The camera can still zoom as time passes, so compare distances **within a step**.

## Check the numbers

Run this with Python 3.8 or newer from a checkout of the [portfolio](https://github.com/Yash03x/Yash03x.github.io). The recordings store signed 16-bit coordinates at 4,096 units per model unit. Each file takes 1,241,088 bytes.

```python
from math import hypot
from pathlib import Path
from struct import iter_unpack

stride = 2048 * 3 * 2
runs = [Path("assets", f"{name}.bin").read_bytes() for name in ("helix", "sine")]
assert all(len(run) == 101 * stride for run in runs)
assert runs[0][:stride] == runs[1][:stride]

def radius(run, step):
    frame = run[step * stride : (step + 1) * stride]
    return max(hypot(*point) for point in iter_unpack("<hhh", frame)) / 4096

for step in (0, 50, 100):
    print(step, *(f"{radius(run, step):.3f}" for run in runs))
```

The replay changes both the target and the noise schedule. To isolate the effect of a schedule, compare runs on one target at a time. Figures 13 and 26 in the [experiment report](../report.pdf) do that using Earth mover’s distance on held-out data.
