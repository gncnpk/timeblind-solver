# timeblind-solver

> **AI agents:** read [SKILL.md](SKILL.md) first. It is the operating procedure for using this tool to read motion-only video, written for you.

Recover words and figures that are hidden in video motion alone.

Some videos contain figures that do not exist in any single frame. Every frame looks like moving static, but the region inside the figure behaves differently over time than the region outside it, so a human watching the motion reads the figure effortlessly. Video-language models cannot: they sample sparse still frames, and the information lives in the change between frames, which they discard.

This tool recovers the figure with classical signal processing instead of a neural network. No model, no training, just arithmetic on pixels.

## Background

Upadhyay, Ranjan, Shen and Elhoseiny, "Time Blindness: Why Video-Language Models Can't See What Humans Can?", CVPR 2026, built clips where things only exist through motion. Human readers got about 98% of them. All 29 AI models in the paper's Table 1 scored 0%.

* Paper: https://openaccess.thecvf.com/content/CVPR2026/papers/Upadhyay_Time_Blindness_Why_Video-Language_Models_Cant_See_What_Humans_Can_CVPR_2026_paper.pdf
* Project page: https://timeblindness.github.io/

## How it works

Given a video, the solver:

1. Extracts every frame with ffmpeg.
2. **Frame difference accumulation.** Adds up the absolute pixel change between consecutive frames. Regions whose texture changes at a different rate or pattern than the background accumulate a different total, and the figure's silhouette appears.
3. **Temporal mean.** Averages all frames in a segment. Noise cancels, and any region with different temporal behaviour survives as a visible shape. In practice this is often the clearest view.
4. **Temporal standard deviation.** Maps how much each pixel varies over time, which separates the figure from the background when their brightness distributions overlap.
5. **Enhanced map.** Raises the difference map to a power (`--gamma`, default 2.0) so strong change gets much brighter, and multiplies it by the temporal standard deviation so pixels that stay static for long periods go dark. Change over time is highlighted; anything that merely sits there is suppressed.
6. **Windowed passes.** Repeats the difference accumulation in short windows (5 seconds by default), because a compilation video smears its figures together if you process it as one block. Find the right window first, then deep dive that segment at full resolution with `--segment`.
7. **Boxed stripe edges.** Locates the figure automatically from texture orientation (a structure tensor over the temporal mean: the figure's fill runs in a different direction than the background's), draws a box around it, and runs edge detection inside the box only, keeping the edges that run along the figure's fill direction. Outside the box there is no edge detection, so the background texture cannot drown the figure. This is the clearest read of all when it lands.

All statistics run in one streaming pass over the frames, so memory use stays flat regardless of video length.

If the figure moves coherently in one direction while the background moves incoherently, magnitude maps wash out and the fix is optical flow: map the motion vector per pixel and the figure appears as a region of coherent flow. That is the known next step, not yet implemented here.

## Install

You need Python 3, ffmpeg and ffprobe on your PATH, and:

```
pip install -r requirements.txt
```

yt-dlp is optional and only needed when the input is a URL.

## Usage

```
python timeblind.py video.mp4
python timeblind.py https://youtube.com/shorts/VIDEO_ID
python timeblind.py video.mp4 --segment 39:45 --out results
```

Output lands in the output directory:

* `whole_diff.png`, `whole_mean.png`, `whole_std.png`, `whole_enhanced.png` for the full video
* `window_NN_TTTs_diff.png` per window, to locate which segment holds a figure
* `segment_diff.png`, `segment_mean.png`, `segment_std.png`, `segment_enhanced.png` for a full resolution deep dive
* `*_boxed.png` and `*_boxed_crop.png`: the figure boxed, with its fill-direction edges drawn in red inside the box

Read the images with any viewer, or hand them to a vision model. A model that scored 0% on the video can usually read the recovered still immediately, which is rather the point.

## Worked example

A YouTube Short built from the paper's clips ends with the challenge "Can you read the hidden word at the end?" Processing the final segment (39 to 45 seconds) with this solver, the temporal mean resolves into striped block letters spelling:

```
HUMAN
```

Humans read it in motion at about 98%. The models got 0%. The arithmetic got it in one pass.

## Limitations

* Burned-in captions and ordinary visible text also appear in the outputs. They are supposed to be there; the hidden figure is the one you cannot see in any single frame.
* A figure defined purely by motion direction, with matched change rates inside and out, needs optical flow rather than magnitude differencing.
* Very long videos produce many frames. The scan pass works at reduced width (360 by default) for speed; use `--segment` for the full resolution pass only where it matters.

## License

MIT. See LICENSE.
