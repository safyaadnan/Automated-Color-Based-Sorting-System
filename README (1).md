# Automated Color-Based Sorting System Simulator

Computer Vision – Project 3 | Python, OpenCV and Google Colab

## Project Overview

This project simulates a color-based conveyor sorting system using computer vision. It detects red, green, yellow, and blue objects in a prerecorded video, tracks them across frames, and counts them by color. The output is an annotated video showing bounding boxes, tracking IDs, color labels, and cumulative counts. The system is a software simulation and does not control physical sorting equipment.

## System Modules

| Module | Description |
| --- | --- |
| 1. Video Input and Preprocessing | Read video frames, resize to a width of 640 pixels while preserving the aspect ratio, and convert BGR to HSV. |
| 2. Color Detection and Histogram Analysis | Create HSV color masks, clean them using morphological opening and closing, and calculate hue histograms for color analysis. |
| 3. Object Detection and Geometric Analysis | Resolve color-mask conflicts, detect connected regions, measure object geometry, attempt to separate touching objects with watershed segmentation, and merge visible fragments of partially occluded objects. |
| 4. Object Tracking, Sorting, and Counting | Match detections using color and predicted center positions, maintain tracking IDs, count newly registered objects, and generate the output video. |

The final sorting category is determined by HSV thresholding. Histograms and geometric shape labels are used for analysis, not for the sorting decision. Objects are counted when their tracking IDs are first registered, not when they cross a virtual sorting line.

## Requirements and Setup

The notebook is designed to run in Google Colab. No GPU is required.

- Python 3
- OpenCV (`opencv-python`)
- NumPy
- Matplotlib
- SciPy
- IPython and Google Colab utilities
- FFmpeg (for converting the final video into a browser-playable preview)

The required libraries and FFmpeg are normally available in Colab. If any Python libraries are missing, run the following in a Colab code cell:

```python
!pip install opencv-python numpy matplotlib scipy
```

If FFmpeg is missing, run:

```python
!apt-get -qq update && apt-get -qq install -y ffmpeg
```

Open the notebook directly in Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/safyaadnan/Automated-Color-Based-Sorting-System/blob/main/CV_PROJECT.ipynb)

Alternatively, download the repository as a ZIP or clone it:

```bash
git clone https://github.com/safyaadnan/Automated-Color-Based-Sorting-System.git
cd Automated-Color-Based-Sorting-System
```

Upload `CV_PROJECT.ipynb` to [Google Colab](https://colab.research.google.com/) if using a downloaded copy. The notebook uses Colab-specific upload and display functions, so Colab is the recommended execution environment.

## Dataset / Input Videos

The system uses three synthetic videos of colored shapes moving on a light background. The final project report evaluates all three videos to test straight-line motion, variable movement, and overlap handling.

| Property | Horizontal movement | Random movement | Overlap and occlusion |
| --- | --- | --- | --- |
| Repository filename | `horizontal movement.mp4` | `Random movement.mp4` | `overlap_test.mp4` |
| Duration | 12 seconds | 20 seconds | 30 seconds |
| Frames | 360 | 600 | 900 |
| Objects | 4 (one per color) | 4 (one per color) | 5 (two red, one green, one yellow, one blue) |
| Purpose | Straight-line motion | Variable movement | Touching, overlap and partial occlusion |

All three videos have a resolution of 1280 × 720 at 30 FPS and are processed at 640 × 360. Expected object counts are known from the video design; no per-frame ground-truth annotations are provided.

Download all three MP4 files from the repository using the ZIP or clone command above. For other inputs, use a stable camera, clear lighting, a plain contrasting background, and sufficiently large, visible objects.

### Video Generation Prompts

The three synthetic test videos were generated with the assistance of Claude. The original prompts for the first two videos are reproduced below. The overlap prompt is reconstructed from the original discussion; its exact wording is not available.

#### 1. Horizontal-movement video

**Original prompt:**

```text
i want u to genereate a video which has :

* One red object.
* One green object.
* One yellow object.
* One blue object.
* A plain white or light-colored background.

objects moving across the frame.
For your first video:

* Keep the camera stationary.
* Use good lighting.
* Make sure all four objects are visible.
* Move the objects slowly.
* Avoid overlapping them initially.
```

#### 2. Random-movement video

**Original follow-up prompt:**

```text
okhay i want random movement of the objects
```

#### 3. Overlap and occlusion video

```text
Generate one synthetic video in the same visual style as the previous videos, with a stationary camera, a plain light background and controlled lighting. Use two red circles, one blue circle, a green vertical bar and a yellow triangle.

Include five controlled scenarios:
1. Two red circles touch without substantial overlap.
2. The red circles overlap moderately and then separate.
3. The red circles overlap severely and then separate.
4. The blue circle partly covers a red circle.
5. The green bar crosses in front of a red circle, leaving two visible red fragments.

Keep the five objects in frame and include separated-object intervals. Provide the MP4 and a description of the scenarios and expected object counts.
```

### Standalone Prompts

These versions describe how to generate similar test videos without the earlier conversation. The supplied MP4 files should be used to reproduce the reported numerical results.

#### Horizontal movement

```text
Generate a 12-second video with a stationary camera and a plain light background. Show one red, one green, one yellow and one blue object, each in its own horizontal lane, moving slowly left and right across the frame. Use even lighting, keep all four fully visible, and never let them overlap.
```

#### Random movement

```text
Generate a 20-second video with a stationary camera and a plain light background. Show one red, one green, one yellow and one blue object moving randomly. Each should pick random destinations, change direction and speed unpredictably, and sometimes pause. Keep all four fully in frame with good lighting, and don’t let them overlap.
```

#### Overlap and occlusion

```text
Generate a 30-second, 1280×720 video at 30 fps with a stationary camera, a light background and five moving shapes: two red circles, a blue circle, a green vertical bar and a yellow triangle. In sequence, show the red circles touching, moderately overlapping and severely overlapping; then show the blue circle partly covering a red circle and the green bar occluding a red circle so two red fragments remain visible. Include separated-object intervals and keep all objects within the frame. Save as overlap_test.mp4.
```

## How to Run and Reproduce Results

1. Open `CV_PROJECT.ipynb` in Google Colab and connect to a runtime.
2. Run the notebook cells in order (Runtime → Run all).
3. When the file-upload prompt appears, select the test video from the repository. Run the notebook separately with each of the three videos to reproduce the final report. The notebook contains two upload cells; select the same video at both prompts.
4. Continue through all four modules and their included tests. Inspect the video properties, color masks, hue histogram, region classification, and annotated object detections.
5. Inspect the built-in synthetic detection tests for separate objects, touching red circles, red-blue overlap, and partial occlusion. Inspect the tracking tests for different speeds, temporary disappearance, repeated movement, and brief same-color overlap.
6. At the final integration step, `run_sorting(video_path)` processes the video and saves `sorting_output.mp4`.
7. The final cell prints `FINAL SORTING STATISTICS` and the total count, and displays the converted preview (`sorting_preview.mp4`). Download either output video from the Colab Files panel if needed.
8. Compare the printed counts with the results below. To try a different input, rerun the notebook and select the same new video at both upload prompts. Download or rename previous output files before rerunning, since the default output filenames are reused.

No additional evaluation script is required to reproduce the final counts or the built-in tests.

## Results

The following table shows the final counts produced by the notebook for all three synthetic videos (counted / expected):

| Test video | Red | Green | Yellow | Blue | Total | Count error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Horizontal movement | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 | 0 |
| Random movement | 1/1 | 1/1 | 1/1 | 1/1 | 4/4 | 0 |
| Overlap and occlusion | 3/2 | 4/1 | 1/1 | 1/1 | 9/5 | 4 |

The horizontal and random-movement videos produced the expected counts for all four colors.

In the overlap video, the system separated touching and moderately overlapping objects and handled partial occlusion in selected cases. Severe same-color overlap and incorrect splitting of the elongated green bar caused extra registrations, producing one extra red count and three extra green counts.

The notebook includes built-in tests for separate objects, touching same-color circles, different-color overlap, merging visible fragments of a partly occluded object, tracking at different speeds, temporary disappearance, and duplicate-count prevention for an existing track.

These tests demonstrate the system's behavior under controlled conditions. Detection precision, recall, formal tracking accuracy, and real-time processing speed were not measured.

## Limitations

- Complex same-color overlap may cause objects to merge into one detection or be split incorrectly.
- Partial occlusion can affect shape labels, and fragment merging is heuristic.
- Lost tracks or false detections can cause additional counts because counting occurs at registration.
- Fixed HSV thresholds can be affected by lighting and background changes.
- Testing is limited to three synthetic videos and small controlled tests; performance on real camera recordings has not been evaluated.

## Repository Structure

The key files for reproducing the report results are:

```text
Automated-Color-Based-Sorting-System/
├── README.md
├── CV_PROJECT.ipynb
├── Random movement.mp4
├── horizontal movement.mp4
└── overlap_test.mp4
```

The project report documents the methodology, testing, results, and references. The output videos are generated during execution and are not required as input files.

## Team Contributions

| Team member | Responsibility |
| --- | --- |
| Lamis Mohamed | Video Input and Preprocessing |
| Safya Ashraf | Color Detection and Histogram Analysis |
| Hawra Alhashim | Object Detection and Geometric Analysis |
| Ragheed Magadmi | Object Tracking, Sorting, and Counting |

## References

- K. Dawson-Howe, *A Practical Introduction to Computer Vision with OpenCV*, Wiley, 2014.
- A. R. Smith, “Color gamut transform pairs,” ACM SIGGRAPH Computer Graphics, 1978.
- A. Bewley et al., “Simple online and realtime tracking,” ICIP, 2016.
- F. Meyer, “Topographic distance and watershed lines,” Signal Processing, 1994.
- [OpenCV documentation](https://docs.opencv.org/)
- [NumPy documentation](https://numpy.org/doc/)
- [Matplotlib documentation](https://matplotlib.org/stable/)
- [SciPy linear assignment documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)
