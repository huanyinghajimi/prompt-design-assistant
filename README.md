# 提示词设计助手（prompt-design-assistant）

把需求写成交给另一个 AI 的完整提示词，支持多轮修订，也能按实际输出比较多个候选、选出最好的一版。可作为 Codex Skill 使用，也能接入自建 Agent 或只有一个指令栏的平台。

技能本体在 [`design-prompts/`](design-prompts/) 文件夹，安装和使用方法见 [design-prompts/README.md](design-prompts/README.md)。

## 快速安装（Codex）

把整个 `design-prompts` 文件夹复制到项目的 `.agents/skills/` 或主目录的 `.agents/skills/` 下，然后在新会话里输入：

```text
请用 $design-prompts 帮我写一条会议通知的提示词。
```

## 目录

| 路径 | 内容 |
| --- | --- |
| `design-prompts/SKILL.md` | 技能入口：选执行通道、取材与修订、写法框架、评测流程 |
| `design-prompts/assets/agent-system.txt` | 调度 Agent 的系统指令（状态、版本、回滚、反馈归因） |
| `design-prompts/references/evaluation.md` | 评测与迭代规则、评审隔离做法、评分输入样例；候选数量和分数线以此为准 |
| `design-prompts/references/examples.md` | L1、L2、L3 各档的范文 |
| `design-prompts/scripts/rank_prompts.py` | 评分与排序脚本 |
| `design-prompts/tests/` | 评分脚本的回归测试 |
| `design-prompts/agents/openai.yaml` | Codex 中的展示名称和图标 |

## 更新记录

见 [CHANGELOG.md](CHANGELOG.md)。

## 作者

本项目由 [@huanyinghajimi](https://github.com/huanyinghajimi) 与 [@sang1128](https://github.com/sang1128) 共同创作。

## 许可证

本项目采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.zh-hans) 许可：可以转载、修改，但须署名原作者，且不得用于商业目的。详见 [LICENSE](LICENSE)。
