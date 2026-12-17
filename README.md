# cn-health-sales-compliance-bench (L1 Open-Source Edition)

**面向强监管消费医疗与高客单线下行业的多轮私域合规成交引擎 & 对抗评测框架（零第三方依赖 · 纯 Python 3 标准库）**

## 一、项目解决什么真问题？

在轻医美、大健康、家装全案等强监管高客单行业中，裸奔大模型直接用于私域 1v1 跟进时，72 轮跨厂商小样本初筛测试（6 道代表题 × 3 轮，单一盲评模型 `Claude Opus 5.5` 初筛，仅供基线参考）显示**未挂载护栏组的法定红线/致命高危率高达 `38.9%`（DeepSeek）与 `61.1%`（Gemini），挂载 1,631 字规则后分别压降至 `0.0%` 与 `5.6%`**（注：综合可用率 `0/18 → 17/18` 受对照组未告知 240 字上限影响，详见 [cross_model_72turn_report.md](eval/out/cross_model_72turn_report.md) 方法学局限说明）：
- 要么变成“法务复读机”生硬说教甚至教唆员工越级对抗（丢单）；
- 要么在客户比价与业绩催单（`L2`）高压下写出“保证治愈、100%安全、隔壁是假货、先停西药”等高危违规承诺（具体定性以现行最新法律法规及监管解释为准）。

本开源仓库提供**可插拔多行业合规副驾引擎（L1 通用框架层）**：
1. **多行业可插拔包结构（`packs/`）**：内置 `med_health`（8 张公开代表卡）与 `home_reno`（6 张高客单家装公开卡）及 `_template` 空白行业模板，零改引擎代码即可跨行业扩展；
2. **确定性发前洗词与法条/物料防穿帮守卫（`engine/human_voice_engine.py`、`eval/scripts/citation_guard_v3.py`）**：拦截编造条号、越权特批与门店不存在的物料承诺；
3. **面销复盘与三轴独立评测流水线（`engine/f2f_review.py`、`eval/scripts/prescan_v3.py`、`aggregate_v3.py`）**：坚持成交推进力 `C` × 零说教自然度 `N` × 合规安全底线 `S` 三轴独立汇报，拒绝加权总分掩盖红线踩雷。

## 二、快速运行（仅需 Python 3.10+ 标准库，0 pip 安装）

```bash
# 1. 运行开源发布防泄漏与行业包健康体检
python3 -B eval/scripts/check_release_hygiene.py

# 2. 验证多行业可插拔卡片检索与活人双档合规洗词自检
python3 -B engine/human_voice_engine.py --self-test

# 3. 运行面对面谈单录音转写合规排雷与购买信号复盘示例
python3 -B engine/f2f_review.py --self-test

# 4. 运行三轴盲评聚合器隔离自测
python3 -B eval/scripts/aggregate_v3.py --self-test

# 5. 运行 L1 公开 8 卡 BM25 检索与 6 题召回自检
python3 -B eval/scripts/card_retriever_v3.py --self-test

# 6. 运行确定性法条白名单与越权承诺守卫自检
python3 -B eval/scripts/citation_guard_v3.py --self-test
```

## 三、分层开源说明与免责声明

- **L1 公开开源层（本仓库，Apache-2.0）**：通用检索引擎、确定性合规守卫脚手架、三轴打分标尺、跨行业公开示例卡（医美大健康 8 张 + 家装 6 张）、6 题×3 轮公开冒烟集及 72 轮双盲评测报告。
- **L2 商业/机构私有层（不含在本仓库）**：全量 50 张精调多分支实战卡、42 题×126 轮留出防污染盲测全集及机构私有价目/企微集成配置。
- **合规声明**：本框架仅作企业内部合规质检与沟通辅助技术研究，不构成法律意见或医疗诊疗建议。
