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

The first client command prints one model chunk. The second sends motion through
pyAgxArm. Use `--probe` to verify cameras and feedback without loading the model.

The launcher uses the official streaming client, real-preset camera dimensions,
JPEG quality 85 and the real preset's text and action sampling. It shares Ora's
virtual-leader IK and linear playback, with five targets on a 30 Hz clock.
Observation capture starts when a chunk begins. Actual throughput depends on
inference latency and the PiPER controller's configured speed. This station uses
640×480 RGB-D source images and resizes them to the YAM box input contract.
The robot model comes from the active calibrated PiPER URDF. The adapter rotates
the calibrated tool frame by -90 degrees about its local Z for both state encoding
and IK. This aligns the jaw axis with Ora's YAM convention and keeps the tool center
and world-frame action axes unchanged. The PiPER driver
reports finger opening in metres and handles the physical position commands.
The configured PiPER speed remains the hardware limit.

The client assumes enabled arms in joint position mode. Leave the work area
clear and keep access to the physical stop. On feedback faults the client stops
sending commands and the controller retains the last target.

Each completed policy turn prints the text returned by Ora and appends a record
to `logs/piper-<session>.jsonl` with the prompt, measured state, text list
(`reasoning`) and predicted actions. An empty list means no text turn preceded
the action. The log records predictions before planning, not motion feedback.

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
