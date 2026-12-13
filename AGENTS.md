# GGA Lab · Agent 运行指南

## 用户只要求运行、验证或复现

1. 在仓库根目录检查 `git status --short`，保留已有修改。用 `python --version` 确认解释器。依赖缺失时按 [README.md](README.md) 建立项目内虚拟环境，使用 Python 3.13 与锁定的依赖版本。
2. 运行 `python -B check.py`。默认只需快速检查。看到测试通过、十批归档校验成功、六局 E08/E10/E12 均匹配，且进程退出码为 0，即可报告。第二局 E08 `combined 3011` 预期 0/6。此时停止，不为提高分数改代码。
3. 用户明确要求全量复现时运行 `python -B check.py --full`。完成条件是十批合计 8,136 条确定性记录逐行匹配。快速检查只抽查六个归档样例，不能据此声称全量复现。
4. 报告解释器版本、实际命令、退出状态、样例命中与恢复情况。发生失败时指出第一处不一致、涉及的路径和哪些检查尚未通过。保留失败证据。

## 定位问题

- **归档校验失败**　先检查工作树、[.gitattributes](.gitattributes) 和对应的 `manifest.json`。004 使用归档自己的源码快照，006 绑定 005 的清单哈希，008 绑定 007，010 绑定 009。不要重写原始文件或哈希来让检查通过。
- **第四轮回放**　运行 `python -B review4.py local-review.html`，输出路径须未被占用。重点对照 `5086` 退步局与 `5031` 方向错误局。
- **玩家定位失败**　读 [ROUND3_RESULTS.md](ROUND3_RESULTS.md) 的失败复盘和 [failures3.csv](failures3.csv)。如需再生成诊断，先创建一个全新的本地目录，再运行下列命令。路径已存在时改用新名称。
- **需要检查回放**　可直接打开本地 `round3.html`。重建时，`review3.py` 会核对选中案例和归档 CSV。

```sh
python -c "from pathlib import Path; Path('local/audit-01').mkdir(parents=True)"
python -B diagnose3.py runs/006-holdout local/audit-01/failures.csv
python -B review3.py runs/006-holdout local/audit-01/replay.html
```

## 用户要求继续优化时

先读 [ROUND5.md](ROUND5.md) 和 [第五轮台账](ROUND5_RESULTS.md)。当前对照是 `fast_calibration.E12()`（由 Gemini 4 Neon 优化），整局评测使用 `trial5.run_one`。不要向旧版 `Adaptive`、`challenge.run_one` 或 `trial4.run_one` 直接传入 `"E12"`。优先在 `local/` 中做独立开发/留出验证（避开已使用的 `100–9127` 种子），试验改动放在新模块与新测试中，保持历史源码与归档可复现。

- 先记下单一假设、对照版本、开发与留出种子、评价指标和采用门槛。旧种子已公开，仅用于复现和回归。新种子范围须与已有批次分开，留出组在冻结实现后再运行。
- 策略只读取 JPEG、帧时钟与自身动作历史。模拟器的真值、分数、随机种子和场景名仅用于评估。每局重置状态，区分旧按键造成的位移和刚生效的输入。
- 对照与候选共享轨迹和延迟条件。分别报告首帧定位率、丢失时长、命中率、原场景回归和失败样例。按种子配对统计。计时变化单列，不混入模拟评分。
- 使用 `local/` 内的新目录保存实验结果，记录代码版本、命令、参数、原始结果与结论。运行新增测试及 `python -B check.py`。保留负结果，说明是否达到预设门槛。
- 此仓库只含原创本地模拟。运行实验无需账号或在线服务。未获用户明确授权时，不执行发布、推送、付费计算或 Kaggle 提交。不要把凭据、官方受限数据、模型权重或个人路径写进仓库。
