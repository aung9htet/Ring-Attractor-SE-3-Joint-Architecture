# experiments/supplementary/derivations: checks of the Supplement's equations

`verify.py` checks the equations in the Supplement's section "Why the circuit works, step by step" with numbers. It uses
the project's own kinematics and cascade in exact arithmetic, at random poses of the TIAGo 4-DoF, TIAGo 7-DoF and
synthetic 7-DoF arms. It doesn't simulate neurons, and takes about 3 minutes:

```bash
docker/run.bash nest -- 'python3 -B experiments/supplementary/derivations/verify.py'
```

| Check | What it compares |
|---|---|
| 1 | the orientation comparison with `sin(D) n`, for turns of 0–180° |
| 2 | the sheet anchor with its three separate parts |
| 3 | the formula for the orientation error from the lift, pitch and yaw differences |
| 4–8 | how fast the error measure V falls (against a finite difference); the bound on that rate with step caps and joint limits; the size of the cascade's error update; V over one 50 ms tick |
| 9 | the delay limit κτ ≤ 1/2 |
| 10 | a stuck joint, with and without the cascade being told |
| 11 | the size of the error update with the cascade, and with every joint correcting the whole error |
| 12 | that on TIAGo 7-DoF, joint 6's share cannot change joint 7's |
