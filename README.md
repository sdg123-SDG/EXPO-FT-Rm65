# Insert 在线真机交互

这个目录是单独的在线实验仓库。`Insert` 下面原有的 44 个示教会话只作为离线数据，本仓库不改它们。

## 在 Windows 上启动

双击仓库根目录的 `start-insert.cmd`，或在仓库目录运行：

```powershell
.\start-insert.cmd
```

**启动前先让末端脱离夹具，清空回位路径。** 每次手动启动（含 `--resume`），等服务器 Learner 加载、AGX 相机就绪后，机械臂会在按 `r` 之前自动以 10% 关节速度回到 Insert 示教初始姿态。控制器角度 J1–J6 为 `[-6.424, -29.915, -31.696, 0.828, -96.681, -4.909]°`。六轴都在 0.3° 内时跳过回位指令。需要移动时，连续三次反馈到位并确认保持后才启动 rollout。回位或保持失败会终止本次启动。

保持这个窗口打开。看到“摆好后按 r”时，按 `r` 确认场景并允许张开夹爪。策略动作还要等学习者放行。切换回合和本次会话的 SSH 自动重连都会等待现场确认，均不重复启动回位。按键不用回车。

- `r` 场景就绪，`g` 暂停或恢复，`t` 切换拖动示教，`s` / `f` 标记成功或失败，`q` 结束本次会话。
- `.\start-insert.cmd --check` 使用独立端口、模拟机械臂和 CPU 测试程序，检查两段 SSH、双视角数据、HOLD 和按键回传。生产端口为 AGX 18112、电脑 18113、Learner 18120，自检使用 19112、19113、19120。
- `.\start-insert.cmd --resume 已保存的运行名` 从服务器现有断点恢复。默认启动创建带 UTC 时间的新实验目录。

入口使用 Windows 上的 Python、OpenSSH、已有的 `sdg` 别名和 AGX 登录密钥。图像和轨迹通过电脑内存转发，replay、训练日志和 checkpoint 都在服务器。

学习者在服务器上，沿用 EXPO-FT 官方的环境协议和本仓库 LIBERO 在线训练的回合协议：

- 学习者监听，rollout 拨入。
- 每拍只有三种控制：`policy`（绝对关节目标）、`human`（拖动示教）、`hold`（停在当前姿态）。空动作和六维零向量都不是关节目标。
- 拖动示教松开后先保持当前位置，下一拍才允许新的 action chunk。
- `s` 或 `f` 撤销策略动作并记录本回合结果。下一次策略运动需要现场按 `r` 确认场景、AGX 核对保持状态、学习者完成更新。
- Critic 在四类有效 8 步窗口都出现之后，每个 minibatch 各抽 16 条，并独立重复 20 次。某一类还是空的时候，这一轮退回原来的均匀采样。VLA 仍只从成功轨迹抽 64 条；Edit 另抽 64 条均匀样本。`--critic_sampling=uniform` 保留原来的采样。对应的 EXPO-FT 改动在 `patches/expo_ft_insert.diff`，训练脚本启动前会打上这些补丁。
- 回合结束时奖励为 1（成功）或 0（失败），然后按回合更新。
- Insert 采用 seed 7、replan 8、每个有效回合 3 次更新、batch 64、UTD 20 和 `offline_ratio=0`。Task 1 最终对照实验每回合更新 8 次。
- 初始策略是 Insert π0.5 50k：`expo_pi05_insert_gripper_direction_lora` 的 step 50000。
- 动作是 6 个关节目标（弧度，与 `robot.csv` 的角度同一坐标系）加夹爪意图。模型的 `+1` 闭合，对应真机 `set_gripper_position` 信号 1；`-1` 张开，对应信号 1000。这和遥操的开度单位相同。控制频率 10 Hz。单拍关节变化限制为 8 度。

人工接管用控制器拖动示教（`start_drag_teach` / `stop_drag_teach`），不用 PICO 遥操。示教动作是这一拍结束时的实测关节，不是这一拍开始时的状态，因此不会把“停在原地”写成示范。策略动作仍是限幅后下发的关节目标。

关节范围沿用 RM65-B 的 `preview_target` 限位，每拍最多 8 度。运动中如果失去反馈、相机过期或控制器报错，AGX 取消策略动作，尝试退出拖动示教并请求停臂。若回合已有操作员标签，学习者仍然提交该结果。无标签的设备中断会丢弃本回合待提交的转移。暂停期间控制器暂时断线可以保留本回合。等待操作员或学习者时允许长时间静默。

正常按 `g` 暂停或按 `s/f` 结束时，AGX 读取最新的控制器关节角，以该角度发送一次低速 `movej`（`v=10`）。沿用 RM65_PICO 的判据：需要可识别的接受或完成应答，以及至少 3 次关节反馈，跨度至少 90 ms，各轴距离目标不超过 0.05°、窗口内极差不超过 0.01°。在同一连接上结束暂停回合或进入下一次复位时，已经确认的保持目标只做反馈复核。首次连接、故障恢复及进入拖动示教仍按原流程请求 `set_arm_stop`，并检查控制器应答。

AGX 和 rollout 重连接后恢复通信，现场再次确认后才放行策略。丢失应答的动作不会重发。一键启动会在 AGX 的共享内存中保留待提交的 `s/f` 标记，下一次复位时清除。如果电脑到 AGX 的 SSH 中断，启动窗口会重连 AGX，服务器学习者继续等待。此机制依赖启动窗口和服务器学习者进程存活。

`s` / `f`、暂停和进入拖动示教都会先请求停止。夹爪控制器不回包，命令写入后就按 `+1` 或 `-1` 继续；这不表示手指已经到位。命令没写出去的那一拍记成 hold，不写入 replay，关节目标也不会发出。暂停或 HOLD 本身不写入 replay。比较基准是暂停开始时的观测。之后关节或夹爪变化超过阈值，或者按 `a` 标记场景被挪动，下一条记录才换 `segment_id`。任务本身不会因此被标成结束。Critic、均匀回退、VLA 和 Edit 共用这条连续性约束：Critic 和 Edit 要 8 步动作加后面那一条状态；VLA 的 16 步里，片段结束之后只能是最后一条真实动作的填充。回合更新开始前会丢掉上一次预取的 batch。第一轮真机脚本关闭了 batch 预取。

AGX 可以监听局域网地址，但非本机连接必须带相同的 `INSERT_ARM_TOKEN`。现场急停保持可用。44 条示教没有单独的成败标注，它们是 50k SFT 用的示范；加载时最后一帧奖励为 1，并标成 `is_expert`。前 10 个回合结束时还不更新，第一次更新在第 11 个回合结束。

## 手动分端调试

50k 示教中的 `robot.csv` 和下发关节目标都使用控制器坐标。在线观测、拖动示教、8° 限幅和 CANFD 编码使用相同的 J2/J3/J5 符号。双视角按 D435i 的 global-time 帧配对，腕相机和关节反馈取该时刻之前最近的样本，夹爪取该时刻已经发送的意图。`s/f` 的结果保持到 reset。设备中断计入 `hardware/aborted_episode`，只有带任务标签的回合进入成功率、warmup 和回合更新。

1. 在 AGX 上，用已经能导入 RealSense 和 `vdo-rm65b` 的环境：

```bash
cd /home/agx/insert-real-online
export INSERT_ARM_TOKEN=一组只在现场使用的口令
PYTHONPATH="/usr/lib/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}" \
  /home/agx/RM65_PICO_Linux/.venv/bin/python agx_robot.py --addr 192.168.1.18:8080
```

手动启动真机 AGX 端也会立即执行同一套启动回位。AGX 确认回位和保持后才接收 rollout 请求。看到等待提示后由操作员按 `r`。

2. 在操作电脑上只开隧道：

```powershell
ssh -p 60022 -N -o ExitOnForwardFailure=yes -R 127.0.0.1:18112:192.168.1.240:18112 sdg@180.201.174.219
```

3. 在服务器上开学习者，它会等到 rollout 拨入：

```bash
bash /root/disk/Residual-RL/Insert/real-online/scripts/train_online_insert.sh
```

新实验的默认目录名带 UTC 时间。恢复某次实验时，使用 `--resume --run_name=<已保存的运行名>`。

4. 在服务器上另开一个终端，拨入学习者并连到隧道后面的 AGX：

```bash
cd /root/disk/Residual-RL/Insert/real-online
export PYTHONPATH="$PWD:/root/disk/Residual-RL/EXPO-FT-libero90-task1/expo-ft"
export INSERT_ARM_TOKEN=与AGX相同的口令
/root/disk/Residual-RL/EXPO-FT-libero90-task1/.venv/bin/python insert_rollout.py
```

## 回合操作

一键启动时直接在 Windows 启动窗口按键。手动调试时在 AGX 交互终端（`ssh -t`）按键。

- `r`：场景摆好。策略要等学习者这次更新结束后才允许运动。
- `g` 暂停本回合并请求停臂。暂停期间控制器掉线，程序会重连并核对停臂应答和反馈。现场确认后再按一次 `g`，策略从新观测重新规划。暂停等待期间不消耗训练步数。
- `t`：进入或退出拖动示教。进入前会先请求停止。退出后先保持，下一条策略指令不会立刻执行。
- `a`：暂停期间如果挪动了零件，按一下。下一条记录会另起片段。
- `o` / `c`：张开或闭合夹爪。
- `s` / `f` 标记本回合成功或失败。AGX 接受的标签保留到下一次复位，即使随后停臂应答丢失，学习者也能收到结果。运动中断连且没有标签时，本回合记作设备中断，排除在成功率和 replay 之外。下一回合仍要按 `r`。
- `q`：退出 AGX 端。

前 10 个完整回合只采集，不更新。这是学习者里的 `warmup_episodes=10`。
