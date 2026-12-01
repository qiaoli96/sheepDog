# SheepDog 架构与数据流

> 对应代码：`src/sheepdog.py`（训练/评测入口）、`utils/load_data.py`（数据读取）
> 论文：*Fake News in Sheep's Clothing: Robust Fake News Detection Against LLM-Empowered Style Attacks*（KDD 2024）

一句话概括：**RoBERTa 主干 → 共享 Dropout → 双头**；训练时对同一条新闻的「原文 + 2 个 LLM 风格改写」
各前向一次，用「真假分类 + 归因 + 风格一致性」三项等权损失联合优化；**推理只用真假头**，
再分别在原始测试集与对抗测试集上算 macro 指标，两者之差就是鲁棒性代价。

图都由 `docs/figures/make_diagrams.py` 生成（只依赖 Pillow），要改直接改脚本重跑。

---

## 1. 模型前向细节

![RobertaClassifier 前向细节](figures/model.png)

| 步骤 | 代码 | 输出形状 | 备注 |
| --- | --- | --- | --- |
| 输入 | `input_ids`, `attention_mask` | `[B, 512]` int64 | `B = batch_size = 4`，`L = max_len = 512` |
| 主干 | `self.roberta(...)` (`roberta-base`) | `[B, 512, 768]` | 12 层 Transformer，12 头，FFN 3072，≈124.6M 参数，全量微调 |
| 取句向量 | `outputs[1]` | `[B, 768]` | 即 `pooler_output` = `tanh(W·h_[CLS])` |
| 正则 | `self.dropout(...)` (`p=0.5`) | `[B, 768]` | **只调用一次**，两个头共享同一 mask；`eval()` 时恒等 |
| 归因头 | `self.fc_out(...)` | `[B, 4]` | 训练期辅助任务，推理时丢弃 |
| 真假头 | `self.binary_transform(...)` | `[B, 2]` | 主任务，推理时的唯一输出 |

`forward` **不做任何激活**，返回裸 logits；`sigmoid / softmax / log_softmax` 全在损失处按需施加：

- 归因：`F.sigmoid(out_labels)` → `BCELoss`
- 真假：`CrossEntropyLoss(logits, target)`（内部自带 `log_softmax`）
- 一致性：`F.log_softmax(改写视图)` vs `F.softmax(原文视图)` → `KLDivLoss(reduction='batchmean')`

---

## 2. 端到端流程

![端到端处理流程](figures/pipeline.png)

### 2.1 数据文件（`data/`，pickle，训练时只读）

| 文件 | 字段 | 用途 |
| --- | --- | --- |
| `news_articles/{ds}_train.pkl` | `news`, `labels` | 训练原文与真假标签 |
| `news_articles/{ds}_test.pkl` | `news`, `labels` | 原始测试集 |
| `adversarial_test/{ds}_test_adv_A.pkl` | `news` | LLM 风格改写后的对抗测试集（**只加载 A 集**） |
| `reframings/{ds}_train_{objective,neutral,emotionally_triggering,sensational}.pkl` | `rewritten` | 每条训练新闻 4 种风格改写 |
| `veracity_attributions/{ds}_fake_standards_{oe,ns}.pkl` | `orig_fg` / `mainstream_fg` / `tabloid_fg` | 4 维归因标签（缺可信来源 / 虚假误导 / 有偏见 / 与权威矛盾） |

### 2.2 训练分支（每个 epoch 走一遍）

```
load_articles(ds) + load_reframing(ds)
        │  x_train, y_train, x_train_res1/2, fg(3 套)
        ▼
NewsDatasetAug  ── 3 视图分别 encode_plus → 截断/补齐到 512 → 10 个键
        ▼
DataLoader(bs=4, shuffle=True, num_workers=5)
        ▼
model(原文) / model(改写1) / model(改写2)   ← 同一份权重前向 3 次
        ▼
sup_loss + cons_loss + finegrain_loss   （等权相加）
        ▼
loss.backward() → AdamW.step() → scheduler.step()
```

- `load_reframing` **每个 epoch 重新调用一次**（`sheepdog.py:275`），内部会随机抽一半样本换成另一种
  改写风格，所以每轮的「改写视图」组合都不同，相当于额外的数据增强。
- 调度器是 `get_linear_schedule_with_warmup(total_steps=10000, warmup=0)`（`sheepdog.py:268-269`）。
  小数据集一轮只有几百步，5 轮远不到 10000 步，**学习率实际上几乎不衰减**。

### 2.3 评测分支（只在最后一个 epoch 结束后跑一次）

```
load_articles(ds) → x_test, x_test_res, y_test      # 两者共用同一份 y_test
        ▼
NewsDataset ×2 → DataLoader(bs=4, shuffle=False, num_workers=0)
        ▼
model.eval() + torch.no_grad()  →  _, logits = model(...)  # 丢掉归因头
        ▼
pred = logits.argmax(dim=1) → accuracy / macro P-R-F1  两套各算一次
```

**鲁棒性代价 = Acc − Acc_res**：同一批新闻、只换文本风格，差值越小说明模型越不依赖表层文风。

---

## 3. 三项损失

| 名称 | 代码位置 | 公式 | 监督信号 |
| --- | --- | --- | --- |
| `sup_loss` | `sheepdog.py:311-312` | `CE(logits_orig, labels)` | 原文视图的真假标签 |
| `cons_loss` | `sheepdog.py:318-319` | `0.5·KL(p_aug1 ‖ p_orig) + 0.5·KL(p_aug2 ‖ p_orig)` | 无标签，靠「同一新闻判断应一致」 |
| `finegrain_loss` | `sheepdog.py:302-304` | `[BCE(σ(attr0),fg0) + BCE(σ(attr1),fg1) + BCE(σ(attr2),fg2)] / 3` | 3 个视图各自的 4 维归因标签 |
| `total` | `sheepdog.py:322` | `sup + cons + finegrain` | 三项**等权**，没有额外权重 |

`KLDivLoss(input=log_prob, target=prob)` 计算的是 `KL(target ‖ input)`；这里的 `out_probs`（原文分支）
**没有 detach**，所以一致性损失也会把梯度回传到原文前向。

---

## 4. 张量形状速查（B = batch_size = 4，L = max_len = 512）

| 位置 | 形状 | dtype |
| --- | --- | --- |
| `Dataset.__getitem__` 单条 | `[512]` | `torch.long`（`.flatten()` 后） |
| `input_ids` / `attention_mask` | `[B, 512]` | `torch.long` |
| `labels` | `[B]` | `torch.long` |
| `fg_label` / `fg_label_aug1` / `fg_label_aug2` | `[B, 4]` | `torch.float` |
| `last_hidden_state`（`outputs[0]`） | `[B, 512, 768]` | float |
| `pooler_output`（`outputs[1]`） | `[B, 768]` | float |
| `output`（归因 logits） | `[B, 4]` | float |
| `binary_output`（真假 logits） | `[B, 2]` | float |

漏掉 `.flatten()` 会让 `[512]` 变成 `[1, 512]`，stack 之后是 `[B, 1, 512]`，直接送进 RoBERTa 会报维度错误。

---

## 5. 读代码时必须知道的 5 个细节

| # | 位置 | 现象 | 影响 / 建议 |
| --- | --- | --- | --- |
| 1 | `sheepdog.py:111-114` | `attention_mask_aug2` 取的是 `aug1_encoding` 的 mask（疑似笔误） | aug2 与 aug1 长度不同时会遮掉 aug2 的真实 token；为对齐论文数字**保留原写法**，要修就改成 `aug2_encoding` |
| 2 | `sheepdog.py:318-319` | `cons_loss` 的 `out_probs` 未 `detach` | 梯度会从一致性损失回流到原文分支，与「原文作为固定目标」的直觉不同 |
| 3 | `sheepdog.py:342-381` | 没有验证集、没有 early stopping | 固定训满 5 个 epoch 才评测一次，超参无法在训练中挑选 |
| 4 | `sheepdog.py:216` | 用 `outputs[1]` 取 `pooler_output` | 依赖 `ModelOutput` 的字段顺序；更稳的是 `outputs.pooler_output`。另外 RoBERTa 预训练去掉了 NSP，这组 pooler 权重基本没被训练过 |
| 5 | `sheepdog.py:263` | 每次迭代都重新 `RobertaClassifier(...)` | 权重互不影响（有意为之），但 10 次迭代 = 训练 10 遍，代价高 |

其它环境相关：`device = torch.device("cuda")` 硬编码（`sheepdog.py:55`）；`num_workers=5` 在 Windows 上
多进程 spawn 很慢，建议改 0；`pad_to_max_length=True` 是旧版 transformers 参数，新版应换 `padding='max_length'`。

---

## 6. 无图环境下的 ASCII 版

```
                      ┌─────────────────────── 训练（每个 epoch）───────────────────────┐
x_train ─┐            │                                                                │
res1 ────┼▶ DatasetAug│ RobertaModel ─▶ pooler[B,768] ─▶ Dropout(0.5) ─┬▶ fc_out ─▶ [B,4] │
res2 ────┘  (3 视图)   │ (共享权重，前向 3 次)                          └▶ binary  ─▶ [B,2] │
                      └────────────────────────────────────────────────────────────────┘
                                            │
        total = CE(logits_orig, y) + 0.5·KL(aug1‖orig) + 0.5·KL(aug2‖orig)
                + [BCE(σ(attr0),fg0) + BCE(σ(attr1),fg1) + BCE(σ(attr2),fg2)] / 3
                                            │
                              backward ─▶ AdamW(lr=2e-5) ─▶ scheduler
                                            │
                      ┌────────────── 评测（仅最后一个 epoch）──────────────┐
x_test ────┐          │ model.eval() → _, logits = model(...) → argmax(dim=1) │
x_test_res ┴▶ Dataset │ → accuracy / macro P-R-F1（两套各算一次）             │
   （同一 y_test）     └───────────────────────────────────────────────────────┘
                      鲁棒性代价 = Acc − Acc_res
```

---

## 7. 重新生成图片

```bash
pip install pillow           # 只需要这一个依赖，不用 matplotlib / graphviz
python docs/figures/make_diagrams.py
# → docs/figures/model.png      2300 x 2504（2x，放大不糊）
# → docs/figures/pipeline.png   3160 x 2704
```

脚本要点：

- 所有坐标按「逻辑像素」写，内部统一乘 `S = 2` 超采样，因此输出 PNG 是 2 倍尺寸、文字锐利。
- `panel()` 的 `kind` 决定字体：`H` 粗体标题、`P` 正文、`M` 灰色小字、`C` 等宽居中、`L` 等宽左对齐、`K` 粗体左对齐。
- **Pillow 不做字体回退**：等宽字体（Consolas）没有中文字形，含中文的行必须用 `P/M/H/K`（微软雅黑），
  否则中文会变成方框。改图时注意这一点。

---

## 8. 运行

```bash
# 必须在仓库根目录执行（数据与输出都用相对路径）
python src/sheepdog.py --dataset_name politifact --model_name sheepdog --iters 10
```

输出：

- `checkpoints/{dataset}_iter{i}.m` —— 每次迭代的 `state_dict`
- `logs/log_{dataset}_{model_name}.iter{N}` —— 逐次结果与 iters 次平均值

