# 3 天复制一个新行业包操作指南

把本目录 `_template/` 复制为 `packs/<你的新行业>/`（例如 `packs/edu_training/`、`packs/dental/`、`packs/insurance/`），只需替换 4 样东西即可直接复用全套底座（检索器、法条白名单守卫、会前备战卡、会中 1 秒急救提词、会后录音复盘与 HTML 报告）：

1. **`pack.json`**：把 `risk_rules`（行业红线雷词）、`buying_signals`（客户松动信号）、`sos_shortcuts`（会中 1 秒提词）换成新行业的真实词条；
2. **`cards/`**：按现有卡格式放 15–50 张该行业高频销冠卡（每张带 `核验 YYYY-MM-DD` 与法规/制度依据）；
3. **`system_prompt.txt`**：写清该行业角色设定与输出格式；
4. **`eval_set.json`**：整理 15–42 道真实异议 + 逼单 + 内部施压三轮测试题。

运行测试只需切换 `--pack <你的新行业>`：
```bash
python3 -B engine/f2f_review.py prep --pack <你的新行业> --tags "关键词1,关键词2"
python3 -B engine/f2f_review.py sos --pack <你的新行业> --utterance "客户当面问的一句话"
python3 -B engine/f2f_review.py review --pack <你的新行业> --transcript 录音转写.json --out-html 复盘报告.html
```
