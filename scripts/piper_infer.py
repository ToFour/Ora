"""PiPER action inference with a text opening and fresh observations. Pass --execute to drive the PiPER arms."""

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
    if prompt:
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


def append_observation(history, turn):
    """Keep text turns, close each with a newline, then append fresh image and state tensors."""
    import torch

    inputs, tokens = history
    merged = {}
    for key, x in inputs.items():
        if key in ("pixel_values", "image_grid_thw"):
            merged[key] = torch.cat((x, turn[key]), dim=0)
        else:
            tail = x.new_tensor([tokens])
            if key != "input_ids":
                tail.fill_(1 if key == "attention_mask" else 0)
            merged[key] = torch.cat((x, tail, turn[key]), dim=1)
    return merged


class Episode:
    """Short-context BF16 reference. Rebuild retained text turns on each observation."""

    def __init__(self, adapter, stats, model):
        self.adapter, self.stats, self.model = adapter, stats, model
        self.history = None
        self.tokenizer = adapter.processor.tokenizer
        self.think = self.tokenizer.convert_tokens_to_ids("<think>")
        self.end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.done = self.tokenizer.convert_tokens_to_ids("<|robot_task_done|>")
        self.nl = self.tokenizer.encode("\n", add_special_tokens=False)

    def step(self, state, images, prompt):
        import torch

        opening = self.history is None
        inputs = prepare(self.adapter, self.stats, self.model, state, images, prompt if opening else "")
        if not opening:
            inputs = append_observation(self.history, inputs)
        prefix = inputs["input_ids"].shape[1]
        if prefix > 8192:
            raise RuntimeError("Text history exceeded local preview budget")
        with torch.inference_mode():
            if not opening:
                logits = self.model(**inputs, logits_to_keep=1).logits[0, -1].float()
                top = int(logits.argmax())
                if top == self.done:
                    return "done", None
                base = self.adapter.text_vocabulary_size
                if base <= top < base + self.adapter._action_tokenizer.vocab_size:
                    return "action", predict(self.adapter, self.stats, self.model, inputs)
                if top != self.think:
                    raise RuntimeError(f"Unexpected route token {top}")
            # Opening is text, as in Qwen35TrtBackend. Never force an action on a text turn.
            ids = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                eos_token_id=[self.end, self.done],
                pad_token_id=self.end,
                forced_bos_token_id=None,
            )[0, prefix:].tolist()
            if ids and ids[-1] == self.done:
                return "done", None
            if not ids or ids[0] != self.think or ids[-1] != self.end:
                raise RuntimeError("Invalid or truncated opening/text turn; no action issued")
            self.history = (inputs, ids + self.nl)
            return "text", None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=Path.home() / "code/Fast-RUA/station")
    parser.add_argument("--firmware", default="v183")
    parser.add_argument("--model", type=Path, default=Path.home() / "models/Ora-BF16")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--prompt")
    parser.add_argument("--execute", action="store_true", help="Execute complete five-step chunks on the PiPER arms")
    args = parser.parse_args()
    if args.execute and (not args.prompt or args.interactive or args.probe):
        parser.error("--execute requires a fixed --prompt")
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
    episode = Episode(adapter, stats, model)
    with station(cfg) as arms:
        while True:
            if not prompt:
                prompt = input("PiPER preview (empty to exit)> ").strip()
                if not prompt:
                    break
            q, images = capture(cfg, arms)
            state = pair.encode(q)
            t = time.monotonic()
            route, result = episode.step(state, images, prompt)
            if route == "done":
                print("Model reported task done")
                break
            if route == "text":
                print("Text turn complete. Refreshing camera and arm observations.", flush=True)
                continue
            tokens, actions = result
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
            if args.execute:
                from ora.robot.piper_replay import execute_chunk

                # Check camera availability again after model latency.
                from ora.robot.piper_table import TableScene

                fresh, _ = capture(cfg, arms)
                if np.max(abs(fresh - q)) > 0.004:
                    raise RuntimeError("Pose changed during inference")
                scene = TableScene(pair, cfg, images[0])
                execute_chunk(pair, arms, q, actions, scene=scene)
                continue
            try:
                print("Joint preview (rad, m)", pair.plan(q, actions))
            except ValueError as exc:
                print("No joint plan:", exc)
            if not args.interactive:
                break
            prompt = None
            episode = Episode(adapter, stats, model)


if __name__ == "__main__":
    main()
