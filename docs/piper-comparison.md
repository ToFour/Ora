# PiPER 端点对比测试

工具默认离线运行，读取同一轮 input.json 和 policy.jsonl，生成 compare-plan.json。没有 --execute 时不会连接 CAN。

测试目标是比较同一 Ora 目标经 Mink 与 PiPER 固件 move_p 后的静态端点误差。每次只执行指定行，夹爪和另一条臂不接收动作。它不复现 30 Hz 连续轨迹，也不运行完整抓取。

目标转换为 T_base_flange = inverse(T_ora_base) @ T_ora_tcp_goal @ inverse(T_flange_tcp)。其中 TCP 包含两臂局部 Z −90° 的修正。平移使用米，SDK xyz 欧拉角使用弧度。转换的往返检查和测试已通过。

二号机仓库根目录可以运行以下预览命令。

```bash
PYTHONPATH=.:.piper-deps ../one_vla/.venv/bin/python scripts/piper_compare.py logs/readonly-720p-1797913342
```

准备的第一组是最新 720p 只读推理的首行，左臂 Ora 位移约为 [24.10, -7.60, -5.10] mm。该行 Mink 预计位置误差 13.85 mm。其余四行均已离线解算。compare-plan.json 含每行的目标 TCP、SDK 法兰位姿、Mink 关节和残差。

实际测试采用两次独立运行，选择同一 row、side，并确保两次起始关节姿态都与冻结观测一致。工具对双臂和夹爪起始状态做核对，状态不符时不会发送目标。不会自动回位，也不会发送夹爪动作。以下为准备好的执行入口，本轮未运行。

```bash
PYTHONPATH=.:.piper-deps ../one_vla/.venv/bin/python scripts/piper_compare.py logs/readonly-720p-1797913342 --method mink --side left --row 0 --execute
PYTHONPATH=.:.piper-deps ../one_vla/.venv/bin/python scripts/piper_compare.py logs/readonly-720p-1797913342 --method movep --side left --row 0 --execute
```

第二条命令不能直接接在第一条后连续运行。必须先回到同一冻结起点，否则工具会拒绝。实际运动前仍需依据当时环境检查过渡路径，本轮没有执行这一物理测试。

每次执行写入独立 compare-<method>-<side>-<row>-<timestamp>.json，含执行前状态、目标、完整采样反馈、停稳后状态、位置和旋转误差及异常。误差由反馈关节在同一标定 URDF 下 FK 计算。它反映两条链路的端点差异，不是独立外部测量的绝对物理精度。

当前 v183 驱动未提供固件纯离线逆解，move_p 的结果栏仍待实际测试，不能用软件预测冒充官方固件结果。
