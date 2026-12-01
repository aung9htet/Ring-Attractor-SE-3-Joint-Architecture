# presentation: the poster and the videos

| File | What it is |
|---|---|
| `poster.pdf` | the poster (A0, portrait) |
| `poster_overleaf.zip` | the poster's LaTeX project: in Overleaf, choose **New Project > Upload Project** and select this file |
| `poster/` | the same project: `main.tex` (all the text; add the authors and affiliation at the top) and `figures/` |
| `presentation_video.mp4` | the video for talks: how the model works, step by step, and its results (captions, no sound) |
| `poster_video.mp4` | a shorter video to play in a loop beside the poster (no sound) |

Every robot clip is a run of the model in simulation: TIAGo, Franka Research 3 and UR5e in Gazebo, Kangaroo in MuJoCo.
The rings, sheets and shares show the network's activity in the same run. The network takes longer to compute than the
robot takes to move, so the clips play in the robot's time (or at the speed shown). The clips are examples. The numbers
are the paper's results ([results/](../results)).
