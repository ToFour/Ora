"""Single-observation PiPER action inference. Never sends robot commands."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ora.robot.piper import PiperPair, capture, site_config, station


def load_adapter(path):
    from ora.data.norm_stats import NormStatsRegistry
    from ora.models.qwen3_5_action.adapter import Qwen3_5ActionModelAdapter
    from ora.models.qwen3_5_action.config import Qwen3_5ActionModelCfg as Config

    raw = json.loads((path / "ora_config.json").read_text())
    cfg = Config.model_validate(Config.resolve_checkpoint_artifacts(path, raw))
    adapter = Qwen3_5ActionModelAdapter(cfg)
    stats = NormStatsRegistry.from_json(str(path / "norm_stats.json")).get(EMBODIMENT)
    return adapter, stats


EMBODIMENT = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def prepare(adapter, stats, model, state, images, prompt):
    import torch

    from ora.data.types import BaseObservation, ImageContent, Message, RobotStateContent, TextContent

    content = []
    for key, image in zip(CAMERAS, images, strict=True):
        content.extend([TextContent(type="text", text=f"{key}: "), ImageContent(type="image", image=image, key=key)])
    content.append(RobotStateContent(type="robot_state", state=torch.tensor(state), stats=stats.state))
    content.append(TextContent(type="text", text=prompt))
    obs = BaseObservation(kind="vla", messages=[Message(role="user", content=content)], embodiment_id=EMBODIMENT)
    return adapter._prepare_decode_inputs(obs, model, enable_thinking=True, is_action_generation=True)[0]


def predict(adapter, stats, model, inputs):
    import torch

    tokenizer = adapter.processor.tokenizer
    schedule = adapter._action_tokenizer.generation_schedule(
        adapter.text_vocabulary_size, tokenizer.eos_token_id, adapter.cfg.max_action_steps
    )
    slots = schedule.allowed_ids_per_slot
    prefix = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        result = model.generate(
            **inputs,
            max_new_tokens=len(slots),
            do_sample=False,
            prefix_allowed_tokens_fn=lambda _, ids: slots[len(ids) - prefix],
            pad_token_id=tokenizer.eos_token_id,
        )
    tokens = result[0, prefix:].tolist()
    if len(tokens) != 5 or any(t not in slot for t, slot in zip(tokens, slots)):
        raise RuntimeError("Incomplete action token sequence")
    actions = adapter._finalize_action(tokens, stats.action, False).actions.numpy()
    if actions.shape != (5, 20) or not np.isfinite(actions).all():
        raise RuntimeError("Invalid action chunk")
    return tokens, actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=Path.home() / "code/Fast-RUA/station")
    parser.add_argument("--firmware", default="v183")
    parser.add_argument("--model", type=Path, default=Path.home() / "models/Ora-BF16")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--prompt")
    args = parser.parse_args()
    cfg = site_config(args.site, args.firmware)
    pair = PiperPair(cfg)
    if args.probe:
        with station(cfg) as arms:
            q, images = capture(cfg, arms)
            print(
                "serials",
                cfg["serials"],
                "RGB",
                [im.size for im in images],
                "angles + width (m)",
                q,
                "state",
                pair.encode(q),
            )
        return
    if not (args.prompt or args.interactive):
        parser.error("Provide --prompt or --interactive")
    import torch
    from transformers import Qwen3_5ForConditionalGeneration

    adapter, stats = load_adapter(args.model)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa", local_files_only=True
    ).eval()
    prompt = args.prompt
    with station(cfg) as arms:
        while True:
            if not prompt:
                prompt = input("PiPER preview (empty to exit)> ").strip()
                if not prompt:
                    break
            q, images = capture(cfg, arms)
            state = pair.encode(q)
            t = time.monotonic()
            inputs = prepare(adapter, stats, model, state, images, prompt)
            tokens, actions = predict(adapter, stats, model, inputs)
            print(
                json.dumps(
                    dict(
                        anchor=q.tolist(),
                        state=state.tolist(),
                        tokens=tokens,
                        actions=actions.tolist(),
                        inference_s=time.monotonic() - t,
                    )
                )
            )
            try:
                print("Joint preview (rad, m)", pair.plan(q, actions))
            except ValueError as exc:
                print("No joint plan:", exc)
            if not args.interactive:
                break
            prompt = None


if __name__ == "__main__":
    main()
