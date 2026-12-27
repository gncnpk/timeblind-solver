# SKILL: Reading Motion-Only Video (Time Blindness / SpookyBench)

You are an AI agent with shell access. A video has been given to you whose
frames look like pure noise, yet it contains a word, number, or figure.
This is a motion-only stimulus: the content exists only in how pixels
change over time. Do not try to read the raw frames. You will fail the
same way all 29 models in the benchmark did. Transform the video first,
then read the transformed still images with your vision.

## Procedure

1. Get the video locally. For a URL, download it with yt-dlp.
2. Sanity-check the container before extracting frames:
   `ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate,width,height -of csv=p=0 <file>`
   WebM screen recordings often carry a bogus frame rate (120 or 1000 fps)
   and no duration. If the rate looks wrong, normalize first:
   `ffmpeg -i <file> -vf fps=30 -c:v libx264 -pix_fmt yuv420p -an fixed.mp4`
   Skipping this can make ffmpeg emit thousands of duplicate frames.
3. Run the solver:
   `python3 timeblind.py <video> --out out`
   For a compilation video, first read the `window_*_diff.png` outputs to
   find which segment holds the figure, then rerun on that segment alone:
   `python3 timeblind.py <video> --segment START:END --out out`
4. Read the outputs in this order:
   - `*_boxed_crop.png` (figure boxed, fill-direction edges in red), if present
   - `*_enhanced.png` (change boosted, static darkened)
   - `*_mean.png` (temporal average)
   - `*_std.png` and `*_diff.png` if the above are unclear
5. Report only what you can actually read in a transformed image. If no
   output is legible, say so. Do not guess a word from context.

## Why this works

- Frame differencing accumulates motion energy; regions whose pixels move
  differently from the background separate out.
- Temporal averaging cancels independent noise and keeps the figure.
- The enhanced map raises change to a power and multiplies by temporal
  variance, so static pixels go dark.
- The boxed step finds the figure by texture orientation (structure
  tensor) and edge-detects inside the box only, along the fill direction,
  so background texture cannot drown the figure.

## Limits and failure modes

- The box finder assumes the figure sits in the upper 55% of the frame
  (it skips caption regions) and that the figure's fill texture runs in a
  different direction than the background's. When it finds no box, the
  enhanced and mean maps usually still read fine.
- Figures defined purely by motion direction with matched change rates
  can wash out under magnitude differencing. If all maps are blank, the
  next step is dense optical flow (for example Farneback) rendered as a
  still. That path is not implemented here yet.
- Keep frame dumps off small tmpfs mounts; a few hundred full-resolution
  PNG frames can fill 512 MB and kill ffmpeg mid-run. Work on real disk
  and delete frame directories when done.
- The solver streams frames one at a time; memory use is flat. If you
  rewrite it, do not stack all frames into one array, that OOM-kills on
  clips under a minute.

## Verified results

- Benchmark demo clip, final segment: **HUMAN** (boxed crop is unambiguous)
- 5 second text clip: **NOISE**
- 5 second text clip: **blah blah / ooga booga**

Humans read these stimuli at 98%. Video-language models score 0% because
they sample sparse still frames and never compute a temporal transform.
With this tool, the same task takes under a minute.
