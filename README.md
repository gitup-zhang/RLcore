# RLcore

`RLcore` 是一个面向面试展示整理过的 ALFWorld 强化学习项目，只保留了我实际使用的核心链路：`GRPO + LoRA + 技能记忆 + 动态技能更新`。

当前仓库主要包含：

- ALFWorld 环境封装与 prompt 组装
- 基于 `verl` 的训练入口
- `skills_only_memory` 技能检索与注入
- `skill_updater` 基于失败轨迹的技能更新

运行入口：

```bash
bash examples/grpo_trainer/run_alfworld_4x32g_lora.sh
```
