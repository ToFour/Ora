# Standard PiPER pair

Run `scripts/piper.sh --probe` to read two SocketCAN arms and three RGB feeds. Run
`scripts/piper.sh --prompt "Put the yellow cube in the cup."` for one prediction, or
`scripts/piper.sh` to keep BF16 weights resident between independent prompts. These
commands never send motion or enable requests. The JSON record contains the measured
anchor (radians and opening in metres), model state, five tokens, five 20D actions
and inference time. IK diagnostics follow the JSON.

This launcher targets a station with an existing local RGB-D snapshot service
on port 8766, pyAgxArm, and a Fast-RUA station export. Set PIPER_PYTHON and PIPER_SDK
to override the interpreter and SDK checkout. Tested with torch 2.10, transformers
5.5.4, accelerate, scipy, numpy, pillow, python-can and the repository on PYTHONPATH.
Use --model for a local Ora BF16 checkpoint, --site for the station directory and
--firmware for the SDK profile (v183 for S-V1.8-6).

The adapter checks active calibration and camera serials, loads both chains and TCP
mounts from the calibrated URDF, and aligns their midpoint with the Ora yam_box
frame. Table +Y becomes forward, +X becomes right. Finger opening is normalized from
70 mm open to 0 mm closed. Each pose is relative to the same observation, with the
rotation delta applied on the left. Images retain native 4:3 coverage. The HF reference follows the opening text turn, retains text history, and routes
subsequent observations to text or complete five-token FSQ actions. It recomputes
the short context and does not reproduce the official recurrent streaming runtime.

The separate piper_replay module is limited to supervised, retimed open-gripper
motion near park. It assumes already enabled arms in joint position mode, checks
feedback and waits at every knot. It sets speed to 5 percent and leaves the last
target active. It cannot check scene obstacles, self-collision or cable slack.
A fault interrupts new commands, not the hardware controller. Keep physical stop
access and verify the entire swept volume. Never replay a stale observation.

Run physical closed-loop inference on the station with

```bash
scripts/piper.sh --execute --prompt "Put the yellow cube in the cup."
```

The adapter executes all five poses before capturing the next observation. It runs
until the model reports completion, a check fails, or the operator interrupts.
The execute flag belongs to this PiPER adapter. The five-step horizon comes from
the checkpoint. Playback is slowed for this hardware and does not achieve official
30 Hz timing. Current motion checks support open-gripper hovering and approaching
the tabletop. Contact, closing around an object, and completed pick-and-place
have not been qualified. The process exits before sending a rejected trajectory.
