# GGA Lab

**一个只看画面、边玩边学方向键的 Python 实验项目。** 玩家是方块，目标是圆形。如果玩到第 15 秒，四个方向键突然换了含义，控制器需要多久才能重新追上目标？

GGA Lab is an offline, CPU-only lab for learning unfamiliar controls from JPEG frames. It includes a simulator, paired evaluation runs and interactive replays. All reported scores are local hit rates.

研究灵感来自 [Kaggle Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent)。仓库使用自建二维追踪任务，未接入官方游戏或提交接口。无需 Kaggle 账号、模型权重、API 密钥或 GPU。安装依赖后可离线运行。

[Agent 上手指南](AGENTS.md) · [第三轮结果](ROUND3_RESULTS.md) · [逐局证据](runs/006-holdout/episodes.csv) · [历史台账](EXPERIMENTS.md)

## 先看一局

下载项目后，在浏览器中打开本地 [round3.html](round3.html)。选择「换键恢复」，跳到 **15.0 秒**，右侧 E07 在 **16.4 秒**检测到连续的方向冲突并重新试按。最终 E06 命中 3 次，E07 命中 6 次。再看「退步案例」了解额外重试可能造成的损失。

回放已内嵌 JPEG，可直接双击。GitHub 文件页显示源码时，请下载文件后在本地打开。示例按对照差值挑选，整体表现见下表。

## 第一次运行

在仓库根目录使用 Python 3.13。归档环境为 Python 3.13.2、NumPy 2.2.3、Pillow 11.2.1。仅需 [requirements.txt](requirements.txt) 内的两个包。

**macOS / Linux**

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B check.py
```

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B check.py
```

已配好环境时直接运行 `python -B check.py`。Windows 未激活虚拟环境时，把后续命令的 `python` 换成 `.\.venv\Scripts\python.exe`。

快速检查会跑单元测试、检查六批归档、实际运行两局 E08 并核对结果。预期最后三行如下。

```text
E08 switch 3008: 6/6, recovered=1 (matches archive)
E08 combined 3011: 0/6, recovered=0 (matches archive)
PASS: tests, 6 archives, E08 smoke
```

第二局是故意保留的失败案例。用 `python -B check.py --full` 可逐行复跑全部 4,296 条记录，包括同一开发集的两个版本。全量复跑会使用多个 CPU 进程，机器计时单独归档。

## 单独跑自己的案例

```python
from challenge import Trial, run_one

result, timing = run_one(Trial(scene="switch", seed=3008, version="E08"))
print(result["hits"], result["recovery_s"])
print(timing["step_mean_ms"])
```

每局 30 秒，每 5 秒出现一个目标。控制器只接收 JPEG 和当前帧序号。环境以 20 FPS 运行，在 200 ms 的决策间隔上模拟输入延迟。真实位置、键位表和命中数只供评测端使用。计时文件中的实际计算耗时与模拟延迟分开统计。

## 目前保留 E08

每版使用相同的 48 个留出种子，跨六个场景共 288 局、1,728 个目标。表中为目标命中率。

|版本|主要变化|六场景平均|中途换键|视觉变化|综合干扰|
|---|---|---:|---:|---:|---:|
|E04|预测目标与自身位移|50.52%|47.92%|18.06%|2.78%|
|E06|受阻后重试|56.02%|50.00%|18.75%|3.82%|
|E07|检测冲突并重新校准|61.52%|81.94%|18.75%|4.86%|
|**E08**|**结合颜色、形状与运动**|**81.31%**|**81.94%**|**91.67%**|**50.69%**|
|E09|停滞重试与回退|81.48%|82.99%|91.67%|50.69%|

E09 平均多命中 3 个目标，但在预先指定的综合场景与 E08 打平，未达到[采用门槛](ROUND3.md)。E08 在单独换键场景中 48 局全部恢复，平均 3.53 秒。综合场景有 11 局未恢复，其中 9 局始终无法定位贴墙的方块。详见[留出组摘要](runs/006-holdout/summary.md)与[失败诊断](failures3.csv)。

下一个值得检验的问题是方块紧贴墙壁时，怎样分离两个相邻轮廓。首帧去墙对照只证明了定位问题，整局收益还需要新种子验证。这些任务共享相似的二维几何结构，结果不能外推到陌生的官方游戏。

## 项目入口

|想做的事|从这里开始|
|---|---|
|理解输入延迟与环境计分|[arena.py](arena.py) · [challenge.py](challenge.py)|
|查看策略和视觉实现|[controller.py](controller.py) · [adaptive.py](adaptive.py) · [tracking.py](tracking.py)|
|复核实验设计与结果|[ROUND3.md](ROUND3.md) · [trial3.py](trial3.py) · [ROUND3_RESULTS.md](ROUND3_RESULTS.md)|
|定位失败或重建回放|[diagnose3.py](diagnose3.py) · [review3.py](review3.py)|
|让编程 Agent 接手|[AGENTS.md](AGENTS.md)|

历史归档按文件字节校验。遇到 `source mismatch` 或 `file mismatch` 时，先检查本地改动、文件完整性和换行符。保留原始清单，在新的 `local/` 子目录生成实验输出。
