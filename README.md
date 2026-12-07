# Insert 在线真机交互

这个目录是单独的在线实验仓库。`Insert` 下面原有的 44 个示教会话只作为离线数据，本仓库不改它们。

学习者在服务器上，沿用 EXPO-FT 官方的环境协议和本仓库 LIBERO 在线训练的回合协议：

- 学习者监听，rollout 拨入。
- 每拍执行动作可以是 `policy` 或 `human`。`human` 会丢掉还没执行的 action chunk。
- 回合结束时奖励为 1（成功）或 0（失败），然后按回合更新。
- 超参数与 LIBERO task 1 的在线脚本一致：seed 7，replan 8，每回合 3 次更新，batch 64，UTD 20，`offline_ratio=0`。
- 初始策略是 Insert π0.5 50k：`expo_pi05_insert_gripper_direction_lora` 的 step 50000。
- 动作是 6 个关节目标（弧度，与 `robot.csv` 的角度同一坐标系）加夹爪意图。`+1` 闭合，`-1` 张开。控制频率 10 Hz。单拍关节变化限制为 8 度。

人工接管用控制器拖动示教（`start_drag_teach` / `stop_drag_teach`），不用 PICO 遥操。示教期间记录实测关节，`action_type=human`。

图像和轨迹只进入服务器上的 replay。操作电脑只保留一条 SSH 转发，不写文件。

## 启动顺序

1. 在 AGX 上，用已经能导入 RealSense 和 `vdo-rm65b` 的环境：

```bash
cd /home/agx/insert-real-online
python agx_robot.py --addr 192.168.1.18:8080
```

先不要按 `r`。这一步会连接控制器并退出残留的拖动示教，不会自动运动。

2. 在操作电脑上只开隧道：

```powershell
ssh -p 60022 -N -o ExitOnForwardFailure=yes -R 127.0.0.1:18112:10.201.44.254:18112 sdg@180.201.174.219
```

3. 在服务器上开学习者，它会等到 rollout 拨入：

```bash
bash /root/disk/Residual-RL/Insert/real-online/scripts/train_online_insert.sh
```

4. 在服务器上另开一个终端，拨入学习者并连到隧道后面的 AGX：

```bash
cd /root/disk/Residual-RL/Insert/real-online
export PYTHONPATH="$PWD:/root/disk/Residual-RL/EXPO-FT-libero90-task1/expo-ft"
/root/disk/Residual-RL/EXPO-FT-libero90-task1/.venv/bin/python insert_rollout.py
```

## 回合操作

AGX 那个终端需要是交互终端（`ssh -t`）。

- `r`：场景摆好后开始本回合，并允许策略运动。
- `g`：暂停或恢复策略。暂停时机械臂停在当前位置。
- `t`：进入或退出拖动示教。
- `o` / `c`：张开或闭合夹爪。
- `s` / `f`：本回合成功或失败。学习者据此写奖励并开始更新。
- `q`：退出 AGX 端。

前 10 个完整回合只采集，不更新。这是学习者里的 `warmup_episodes=10`。
