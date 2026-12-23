# Standard PiPER pair

On the station, install the official SGLang environment and apply its streaming
patch using the supplied environment scripts. On one-vla-2, the installed CUDA
wheels provide the toolkit. The setup links its lib directory as lib64 and links
libcudart.so to libcudart.so.13 so the JIT linker can find the runtime.
Keep the policy server and robot
client in separate terminals.

```bash
cd ~/code/Ora
CUDA_HOME="$PWD/envs/sglang/.venv/lib/python3.12/site-packages/nvidia/cu13" OMNI_VISION_GRAPH=0 \
  serving/sglang/run.sh ~/models/Ora-BF16 0 18060 \
  --camera base_0_rgb=540x960 --camera left_wrist_0_rgb=360x640 --camera right_wrist_0_rgb=360x640 \
  --mem-fraction 0.85 --max-clients 1 --max-context-tokens 16384 --prefill-graph off \
  --engine-json '{"attention_backend":"triton","enable_mixed_chunk":true,"cuda_graph_config":{"decode":{"backend":"disabled"},"prefill":{"backend":"disabled"}}}'
```

```bash
cd ~/code/Ora
./scripts/piper.sh --prompt "Put the yellow cube in the cup."
./scripts/piper.sh --execute --prompt "Put the yellow cube in the cup."
```

The first client command prints one model chunk. The second returns both arms to
the agreed joint-aligned PiPER Home over a 10-second smooth joint ramp, waits for
Home to settle, captures a fresh observation, then executes the policy through
pyAgxArm. After the joint ramp, Home commands both grippers to 70 mm and waits for both to report at least 68 mm for 0.5 s before observation. The preset is
`PIPER_JOINT_HOME` in `ora/robot/poses.py`. Home completion has a 10-second
settling timeout after the ramp. It does not impose an in-motion tracking cutoff.
The measured Home record is saved beside the policy log as `*.home.json`.
Read-only inference and `--probe` never home or send motion commands.

## Playback modes

`piper.sh --execute` checks each interpolated command against a 5 mm floor.
Both the calibrated TCP and the lowest point of the gripper base and finger
meshes must remain at or above world Z = 0.785 m for the current table.
Before IK, the client raises low Cartesian targets along world Z using the
observed opening and predicted orientation. The playback thread limits the
joint path to its safe part and separately limits finger opening using the
measured pose and outstanding command. A lift can proceed while opening
is limited. A safe gripper change can proceed when descent is limited.
Inference continues through both cases. Logs retain the raw model predictions.
Home is preflighted before motion. An unsafe Home cannot start a policy run.
This is a model-based command check. It cannot account for calibration errors,
servo overshoot, held objects or a raised surface. It uses sampled joint paths.
Direct mode has no progress or inter-arm check. Both launchers keep Home
settling, device feedback handling and controller joint bounds.

For checked execution, set X and Y to the target centre in the current
1280×720 head frame before starting the following command.

```bash
./scripts/piper_checked.sh --execute --away-target-pixel "$X" "$Y" --prompt "Pick up the water bottle."
```

This mode checks the end effectors against the calibrated table and checks
inter-arm intersections. It stops after three consecutive increases in active
TCP horizontal distance from the initial depth target. The point stays fixed
when the object moves. The check can interrupt a successful transport and
does not model objects on the table.

During policy playback the dedicated piper-control thread samples the 30 Hz
knots and writes both arms and grippers, waiting 2 ms after each iteration.
Actual timing depends on SDK and CAN latency. On exit the client prints
per-arm write and skip counts, mean sample rate and longest gap (including idle gaps), and
player underflows (including the final chunk without a successor).

The launcher uses the official streaming client, real-preset camera dimensions,
JPEG quality 85 and the real preset's text and action sampling. It shares Ora's
virtual-leader IK and linear playback, with five targets on a 30 Hz clock.
Observation capture starts when a chunk begins. Actual throughput depends on
inference latency and the PiPER controller's configured speed. This station uses
1280×720 RGB source images and applies the official YAM box crop and resize.
The PiPER driver reports finger opening in metres and handles the physical position commands.
The configured PiPER speed remains the hardware limit.

The client assumes enabled arms in joint position mode. Leave the work area
clear and keep access to the physical stop. On feedback faults the client stops
sending commands and the controller retains the last target.

The client prints incoming Ora text fragments as they arrive and appends them
to `logs/piper-<session>.reasoning.txt` with a zero-based action index. A partial
message survives interruption. Action-only turns have no new text.
Each completed policy turn appends a record
to `logs/piper-<session>.jsonl` with the prompt, measured state, text list
(`reasoning`) and predicted actions. An empty list means no text turn preceded
the action. The log records predictions before planning, not motion feedback.

## Ora frame and calibration

The bundled model is a station snapshot. Its fitted base heights and tilts
predate the mount check. Verify the station after recalibration before using
the 5 mm floor. The model includes no experimental joint-zero compensation.

State encoding and Mink IK share [piper-ora.urdf](../ora/robot/models/piper/piper-ora.urdf).
The root `world` uses the YAM Box convention (+X forward, +Y left, +Z up).
The base midpoint maps to XY (0.2525, 0) m. The calibrated tabletop
(`piper_table`) maps to world Z = 0.780 m. Both bases and the head camera
retain their fitted heights above that plane. For this calibration the
base midpoint is at Z = 0.790577 m. Recompute old observation anchors from
recorded joints before replaying them in this frame. Each `*_calibrated_tcp` keeps the original per-arm X and Y
calibration and the local −90° Z rotation. In each gripper base the TCP
Z is 123.7 mm, 12.1 mm behind the standard PiPER fingertip plane at
135.8 mm. This matches the axial setback of the YAM Box grasp site.
Its lateral offset is not transferred. The
head camera follows the world change. Wrist extrinsics remain relative to
the physical gripper bases. FK reads these joints directly and the IK builder
uses the same chains for its MuJoCo sites. Apply neither alignment again.

[piper-ora.extrinsics.json](../ora/robot/models/piper/piper-ora.extrinsics.json)
exports the fixed joints as homogeneous transforms mapping child coordinates
to their parents. The station checks the calibration and generated URDF hashes
at startup. After a new station calibration, regenerate both files offline
from the original table-frame URDF and keep the matching PiPER meshes beside them.

```bash
python -m scripts.build_piper_ora ~/code/Fast-RUA/station/active/dual_piper_calibrated.urdf
python -m pytest -q ora/tests/robot/test_piper.py
```

To compare a pair of level 10 mm mounting plates without changing the active
model, use a new output directory. The contact audit reads saved stationary
CAN captures and reports errors in millimetres. Positive errors mean the
model overestimates clearance. Joint fits are diagnostic only.

```bash
python -m scripts.build_piper_ora ~/code/Fast-RUA/station/active/dual_piper_calibrated.urdf \
    --level-mount-mm 10 --candidate-dir logs/mount-check
python -m scripts.piper_contact_audit logs/contact_cases.json --urdf logs/mount-check/piper-ora.urdf
```

The manifest is a JSON list of entries such as
`{"name":"table","file":"table.json","height_mm":[0,0]}`.
Heights are ordered left then right, with `null` for an unknown contact.
Each capture maps keys such as `can00x2a5` to lists of timestamp and hex
payload pairs. Use separate manifests for different joint calibrations.

## Offline Home fit

On one-vla-2, from the repo root, run

```bash
PYTHONPATH=.:.piper-deps:serving/sglang ../one_vla/.venv/bin/python scripts/piper_home.py
```

This fits the directions of the J2–J3 and J3–J4 segments, the J6 axis and
the finger slide direction of the default YAM HOME_Q in the Ora world frame.
The solver uses the calibrated standard PiPER URDF and joint limits. TCP offsets
and the encoded state are reported after fitting and never enter the objective.
Grippers are assumed fully open. This offline calculation does not connect to
CAN, check collisions, plan a transition or change the startup pose.

## Review the model inputs

Add `--recording` to either PiPER launcher. For a single observation without motion, run
`./scripts/piper.sh --recording --prompt "Stack the small cup on the large cup."`.
Recording is off by default. The terminal prints the session's
`logs/recordings/<session>/index.html`. Open it locally to review all completed
turns, with the head, left wrist and right wrist views in that order.

For example, `000030/` holds the three JPEGs sent for Ora 30 and `turn.json`
with the state, prompt, server text and predicted actions. Image paths in the
JSON are relative to the recording directory. The client timestamps the first
request when preparing the wire message. Text retries reuse the same images.
The session transcript also keeps partial text if interrupted before an action.
These are policy observations, not a continuous video or proof of execution.


With `--recording`, `video/` also holds three continuous native 1280×720
H.264 MP4 files at the source rate (nominally 30 fps). No audio is recorded.
Recording starts before Home. Each camera has its own capture thread and encoder.
The original camera service remains the source. Resolution and frame times are
independent of the model's crop and inference rate.

`events.jsonl` timestamps each server text fragment. `ora_text.srt` provides
subtitles on the common recording timeline, beginning when a message's first
fragment arrives. The full message is displayed for that interval, so use
`events.jsonl` to recreate progressive text. Each camera's `*.frames.jsonl`
records the source sequence and time of each saved frame. `summary.json`
contains frame counts, errors and `timeline_offset_s` to align each MP4 with
that timeline. Ctrl+C closes the encoders and saves metadata. Fragmented MP4
reduces loss on abrupt termination, but orderly shutdown is preferred.
