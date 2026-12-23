import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from ora.robot.client import Turn
from ora.robot.poses import PIPER_JOINT_HOME
from scripts import piper_infer as infer


@pytest.mark.parametrize("follows", [True, False])
def test_home_moves_both_arms_and_opens_grippers(monkeypatch, follows):
    q = np.zeros((2, 7))
    q[:, 6] = [0.061, 0.069]
    clock = [0.0]
    commands = [[], []]

    def arm(side):
        def move_j(row):
            commands[side].append(row)
            if follows:
                q[side, :6] = row

        return SimpleNamespace(move_j=move_j)

    async def sleep(seconds):
        clock[0] += seconds

    monkeypatch.setattr(infer, "checked", lambda arms: q.copy())
    monkeypatch.setattr(infer.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(infer.asyncio, "sleep", sleep)

    def grip(side):
        def move_gripper_m(width):
            np.testing.assert_allclose(q[:, :6], PIPER_JOINT_HOME)
            assert width == 0.070
            q[side, 6] = width - 0.001

        return SimpleNamespace(move_gripper_m=move_gripper_m)

    arms = [(arm(i), grip(i)) for i in range(2)]
    call = infer.return_to_joint_home(arms, duration=0.1, settle_timeout=1)
    if follows:
        record = asyncio.run(call)
        np.testing.assert_allclose(q[:, :6], PIPER_JOINT_HOME)
        np.testing.assert_allclose(np.array(record["measured"])[:, 6], [0.069, 0.069])
    else:
        with pytest.raises(RuntimeError, match="did not reach"):
            asyncio.run(call)
    for side in range(2):
        np.testing.assert_allclose(commands[side][0], 0)
        np.testing.assert_allclose(commands[side][-1], PIPER_JOINT_HOME[side])


@pytest.mark.parametrize("execute", [True, False])
def test_first_model_observation_is_after_home(monkeypatch, tmp_path, execute):
    events = []
    homed = [False]
    images = [np.empty(shape, np.uint8) for shape in [(540, 960, 3), (360, 640, 3), (360, 640, 3)]]
    pair = SimpleNamespace(lo=np.full((2, 6), -3.0), hi=np.full((2, 6), 3.0), table_to_ora=np.eye(4))
    args = SimpleNamespace(model="test", prompt="test", execute=execute)

    def observation(*unused):
        events.append("observe-home" if homed[0] else "observe-start")
        return images, np.full(20, int(homed[0])), np.zeros((2, 7))

    async def home(arms, table=None):
        events.append("home")
        homed[0] = True
        return {"measured": []}

    async def inline(function, *args, **kwargs):
        return function(*args, **kwargs)

    class Client:
        def __init__(self, *args, **kwargs):
            self.jpeg = True
            self.session_id = "test"
            self.hello = dict(
                action_space_id="xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor",
                action_dim=20,
                action_horizon=5,
                camera_shapes=[im.shape for im in images],
            )

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def start(self, *args, **kwargs):
            pass

        async def act(self, images, state):
            events.append("act")
            np.testing.assert_array_equal(state, int(execute))
            return Turn(None)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(infer, "StreamingPolicyClient", Client)
    monkeypatch.setattr(infer, "observation", observation)
    monkeypatch.setattr(infer, "return_to_joint_home", home)
    monkeypatch.setattr(infer, "make_floor", lambda pair, cfg: SimpleNamespace(height=0.78, margin=0.005))
    monkeypatch.setattr(infer, "make_controller", lambda pair: None)
    monkeypatch.setattr(infer, "prepare_joint_mode", lambda *args: events.append("prepare"))
    monkeypatch.setattr(infer.asyncio, "to_thread", inline)
    urdf = tmp_path / "test.urdf"
    urdf.write_text("<robot/>")
    asyncio.run(infer.run(args, {"speed_percent": 10, "urdf": urdf}, pair, []))
    if execute:
        assert events == ["observe-start", "prepare", "home", "observe-home", "act"]
        assert (tmp_path / "logs/test.home.json").exists()
    else:
        assert events == ["observe-start", "act"]
        assert not (tmp_path / "logs/test.home.json").exists()


def test_live_ora_text(tmp_path, monkeypatch, capsys):
    import json

    from ora.robot import client as protocol

    path = tmp_path / "test.reasoning.txt"
    transcript = infer.OraTranscript(path, "测试")
    client = protocol.StreamingPolicyClient("mock", jpeg=False)
    client.on_text = transcript
    actions = np.zeros((5, 20))
    messages = iter(
        [
            dict(type="text_delta", text="第一"),
            dict(type="text_delta", text="段"),
            dict(type="text_done"),
            dict(type="text_delta", text="第二段"),
            dict(type="text_done"),
            dict(type="action_chunk", actions=actions),
            dict(type="action_chunk", actions=actions),
            dict(type="text_delta", text="中断前"),
            dict(type="error", code="test", message="interrupted"),
        ]
    )

    async def recv():
        msg = next(messages)
        if msg.get("text") == "段":
            assert path.read_text().endswith("第一")
        return msg

    async def send(*args, **kwargs):
        pass

    client.ws = SimpleNamespace(recv=recv)
    monkeypatch.setattr(client, "_send", send)
    monkeypatch.setattr(protocol, "unpack_message", lambda m: m)
    log = tmp_path / "test.jsonl"

    async def run():
        for index in range(3):
            transcript.index = index
            turn = await client.act([], np.zeros(20))
            infer.log_turn(log, index, "测试", np.zeros(20), turn, streamed=True)

    with pytest.raises(protocol.PolicyError, match="interrupted"):
        asyncio.run(run())
    assert path.read_text() == "Prompt: 测试\n[Ora 0] 第一段\n[Ora 0] 第二段\n[Ora 2] 中断前"
    output = capsys.readouterr().out
    assert output.count("第一段") == 1 and "[Ora 1]" not in output and "gripper" not in output
    assert [json.loads(line)["reasoning"] for line in log.read_text().splitlines()] == [["第一段", "第二段"], []]


def test_recording_matches_sent_jpegs(tmp_path, monkeypatch):
    import json

    from ora.robot import client as protocol

    assert not infer.parse_args(["--prompt", "test"]).recording
    assert infer.parse_args(["--prompt", "test", "--recording"]).recording
    client = protocol.StreamingPolicyClient("mock")
    log = tmp_path / "session.jsonl"
    log.with_suffix(".config.json").write_text("{}")
    client.on_text = infer.OraTranscript(log.with_suffix(".reasoning.txt"), "<test>")
    recording = infer.OraRecording(log, "<test>")
    client.on_observation = recording.capture
    sent = []
    messages = iter(
        [
            dict(type="text_delta", text="杯子 <pink>"),
            dict(type="text_done"),
            dict(type="action_chunk", actions=np.zeros((5, 20))),
            dict(type="action_chunk", actions=np.ones((5, 20))),
        ]
    )

    async def recv():
        return next(messages)

    async def send(kind, **kwargs):
        sent.append(kwargs["images"])

    monkeypatch.setattr(client, "_send", send)
    monkeypatch.setattr(protocol, "unpack_message", lambda m: m)
    client.ws = SimpleNamespace(recv=recv)

    async def run():
        for i in range(2):
            recording.index = client.on_text.index = i
            images = [np.full((16, 24, 3), i * 100 + j * 20, np.uint8) for j in range(3)]
            state = np.zeros(20)
            turn = await client.act(images, state)
            infer.log_turn(log, i, "<test>", state, turn, streamed=True, recording=recording)

    asyncio.run(run())
    assert len(sent) == 3 and sent[0] == sent[1]
    root = recording.root
    assert len(list(root.glob("*/*.jpg"))) == 6
    assert (root / log.name).read_bytes() == log.read_bytes()
    for i, line in enumerate(log.read_text().splitlines()):
        row = json.loads(line)
        assert row == json.loads((root / f"{i:06d}/turn.json").read_text())
        assert [(root / path).read_bytes() for path in row["images"].values()] == sent[i * 2]
        assert row["observation_seq"] == 1 + i * 2
        assert row["reasoning"] == (["杯子 <pink>"] if i == 0 else [])
    assert "杯子 &lt;pink&gt;" in recording.page.read_text()
    assert (root / "session.reasoning.txt").read_text().endswith("杯子 <pink>\n")
