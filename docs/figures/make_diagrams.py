"""
生成 SheepDog 架构图（PNG）。

    python docs/figures/make_diagrams.py

输出（与本脚本同目录）:
    model.png      RobertaClassifier 的前向细节（含张量形状、参数、激活/损失分工）
    pipeline.png   端到端流程：数据文件 -> load_data -> Dataset -> DataLoader -> 前向 -> 三项损失 -> 评测

只用 Pillow 绘制（无需 matplotlib / graphviz），以 2x 分辨率绘制并直接输出 2x PNG，
放大查看时文字依然锐利。

注意：Pillow 不做字体回退，等宽字体（Consolas）没有中文字形。
含中文的行必须用 "P"/"M"/"H"/"K"（微软雅黑），"C"/"L" 只能写纯 ASCII，
否则中文会渲染成方框（豆腐块）。
"""

import os

from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- 基础设置
S = 2                       # 超采样倍率
BG = (250, 250, 252)        # 画布底色
INK = (33, 37, 41)          # 主文字
MUTED = (110, 118, 128)     # 次要文字

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

YAHEI = r"C:\Windows\Fonts\msyh.ttc"
YAHEI_B = r"C:\Windows\Fonts\msyhbd.ttc"
MONO = r"C:\Windows\Fonts\consola.ttf"
MONO_B = r"C:\Windows\Fonts\consolab.ttf"

# 配色：(填充, 边框)
C_DATA = ((232, 240, 254), (74, 126, 187))      # 数据 / 输入
C_MODEL = ((233, 246, 238), (46, 139, 87))      # 模型 / 计算
C_TENSOR = ((240, 240, 244), (140, 146, 156))   # 张量 / 中间量
C_LOSS = ((255, 243, 224), (214, 137, 16))      # 损失
C_EVAL = ((243, 236, 250), (128, 90, 186))      # 评测 / 指标
C_WARN = ((255, 248, 214), (200, 150, 20))      # 注意 / 坑位

_font_cache = {}


def font(path, size, ):
    key = (path, size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(path, int(size * S))
    return _font_cache[key]


def lh(f):
    """一行文字占用的（逻辑）高度。"""
    a, d = f.getmetrics()
    return (a + d) / S


def new_canvas(w, h):
    img = Image.new("RGB", (w * S, h * S), BG)
    return img, ImageDraw.Draw(img)


def text(d, x, y, s, f, fill=INK, anchor="la"):
    d.text((x * S, y * S), s, font=f, fill=fill, anchor=anchor)


def rrect(d, x, y, w, h, fill, outline, r=8, width=2):
    d.rounded_rectangle(
        [x * S, y * S, (x + w) * S, (y + h) * S],
        radius=r * S, fill=fill, outline=outline, width=max(1, int(width * S)),
    )


def panel(d, x, y, w, h, rows, colors, r=8, pad=10, gap=3, side=None):
    """
    rows: [(kind, text), ...]
      H = 加粗居中(标题)  P = 居中  M = 小号灰色居中
      C = 等宽居中       L = 等宽左对齐(缩进可用 '  ' 前缀)   K = 加粗左对齐
    side: 左侧色条颜色（强调类型），None 则不画
    """
    fill, stroke = colors
    rrect(d, x, y, w, h, fill, stroke, r=r)

    spec = {
        "H": (font(YAHEI_B, 12.5), INK, "mm"),
        "P": (font(YAHEI, 11.5), INK, "mm"),
        "M": (font(YAHEI, 10.5), MUTED, "mm"),
        "C": (font(MONO, 11), INK, "mm"),
        "L": (font(MONO, 10.5), INK, "lm"),
        "K": (font(YAHEI_B, 11.5), INK, "lm"),
    }
    heights = [lh(spec[k][0]) for k, _ in rows]
    total = sum(heights) + gap * (len(rows) - 1)
    cur = y + (h - total) / 2

    if side:
        d.rectangle([x * S, y * S, (x + 5) * S, (y + h) * S], fill=side)

    for (kind, s), hh in zip(rows, heights):
        f, color, anchor = spec[kind]
        if anchor == "mm":
            text(d, x + w / 2, cur + hh / 2, s, f, color, anchor="mm")
        else:
            text(d, x + pad, cur + hh / 2, s, f, color, anchor="lm")
        cur += hh + gap


def arrow(d, pts, color=(120, 128, 140), w=1.8, head=7):
    d.line([(p[0] * S, p[1] * S) for p in pts], fill=color,
           width=max(1, int(w * S)), joint="curve")
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    dx, dy = x2 - x1, y2 - y1
    n = (dx * dx + dy * dy) ** 0.5 or 1.0
    ux, uy = dx / n, dy / n
    px, py = -uy, ux
    bx, by = x2 - ux * head, y2 - uy * head
    d.polygon([(x2 * S, y2 * S),
               ((bx + px * head * 0.55) * S, (by + py * head * 0.55) * S),
               ((bx - px * head * 0.55) * S, (by - py * head * 0.55) * S)], fill=color)


def elbow(d, x1, y1, x2, y2, color=(120, 128, 140), w=1.8):
    """先竖后横的折线箭头（用于同层横向连接）。"""
    arrow(d, [(x1, y1), (x1, (y1 + y2) / 2), (x2, (y1 + y2) / 2), (x2, y2)], color, w)


def section(d, x, y, s, color=(60, 72, 96)):
    text(d, x, y, s, font(YAHEI_B, 13), color, anchor="la")


def title(d, x, y, s, sub=None):
    text(d, x, y, s, font(YAHEI_B, 19), (28, 32, 40), anchor="la")
    if sub:
        text(d, x, y + 27, sub, font(YAHEI, 11.5), MUTED, anchor="la")


# ============================================================ 图 1：模型前向
def figure_model(path):
    W, H = 1150, 1252
    img, d = new_canvas(W, H)

    title(d, 36, 22, "图 1  RobertaClassifier 前向细节",
          "src/sheepdog.py:205-221  ·  B = batch_size(默认 4)，L = max_len(512)，H = 768")

    X, BW = 292, 470           # 主干列
    XC = X + BW / 2
    LX = 36                    # 左侧阶段标签
    RX = X + BW + 26           # 右侧注解列
    RW = W - RX - 30

    def tag(y, s):
        text(d, LX, y, s, font(YAHEI_B, 11.5), (90, 100, 118), anchor="la")

    # ---- ① 输入
    tag(112, "① 输入张量")
    panel(d, X, 96, 228, 48, [("H", "input_ids"), ("M", "[B, 512] · int64")], C_DATA)
    panel(d, X + 242, 96, 228, 48, [("H", "attention_mask"), ("M", "[B, 512] · int64 0/1")], C_DATA)

    arrow(d, [(X + 114, 144), (X + 114, 168)])
    arrow(d, [(X + 356, 144), (X + 356, 168)])

    # ---- ② 编码器
    tag(260, "② 主干编码")
    panel(d, X, 168, BW, 196, [
        ("H", "self.roberta = RobertaModel('roberta-base')"),
        ("P", "Embeddings: token + position + pad_idx  →  LayerNorm  →  Dropout(0.1)"),
        ("P", "× 12 × TransformerEncoderLayer(H=768, 12 heads, FFN 3072, GELU)"),
        ("M", "每层: LN → MHSA → 残差 → LN → FFN → 残差"),
        ("M", "attention_mask 在这里把 <pad> 位置的注意力权重置 0"),
        ("M", "≈ 124.6 M 参数 · 全量微调(未冻结) · max_position_embeddings = 514"),
    ], C_MODEL, gap=5)

    panel(d, RX, 168, RW, 96, [
        ("K", "AdamW(lr=2e-5)"),
        ("K", "线性衰减 10000 步"),
        ("K", "5 epoch，无验证集"),
    ], C_TENSOR)

    arrow(d, [(XC, 364), (XC, 392)])

    # ---- ③ 输出对象
    tag(430, "③ 输出对象")
    panel(d, X, 392, BW, 92, [
        ("H", "BaseModelOutputWithPoolingAndCrossAttentions"),
        ("C", "[0] last_hidden_state   [B, 512, 768]"),
        ("P", "[1] pooler_output       [B, 768]      ←  代码取 outputs[1]"),
    ], C_TENSOR, gap=4)

    panel(d, RX, 392, RW, 140, [
        ("K", "注意 outputs[1]"),
        ("M", "transformers 4.x 默认返回"),
        ("M", "ModelOutput(4.0+ 为对象)，"),
        ("M", "但它实现了 __getitem__，"),
        ("M", "整数索引即 to_tuple()[k]，"),
        ("M", "所以 [1] 仍是 pooler_output；"),
        ("M", "更稳写法: outputs.pooler_output"),
    ], C_WARN, gap=2)

    arrow(d, [(XC, 484), (XC, 506)])

    # ---- ④ pooler
    tag(540, "④ 句向量")
    panel(d, X, 506, BW, 76, [
        ("H", "pooler: Linear(768→768) + tanh，作用于 [CLS] 末层隐状态"),
        ("C", "pooled_outputs   [B, 768]"),
    ], C_MODEL, gap=4)

    panel(d, RX, 506, RW, 120, [
        ("K", "潜在瓶颈"),
        ("M", "RoBERTa 预训练去掉了 NSP，"),
        ("M", "这组 pooler 权重基本没被"),
        ("M", "训练过；社区常用"),
        ("M", "last_hidden_state[:,0,:] 或"),
        ("M", "mean-pooling 替代。"),
    ], C_WARN, gap=2)

    arrow(d, [(XC, 582), (XC, 604)])

    # ---- ⑤ dropout
    tag(660, "⑤ 正则化")
    panel(d, X, 604, BW, 104, [
        ("H", "self.dropout = nn.Dropout(p = 0.5)   ← 只调用一次，两个头共享同一 mask"),
        ("P", "训练: y = x * m / (1-p)，m ~ Bernoulli(0.5) → 约 384/768 维存活"),
        ("M", "推理 model.eval(): y = x（恒等）→ 评测确定性、可复现"),
    ], C_MODEL, gap=4)

    # ---- ⑥ 双头分叉
    tag(760, "⑥ 两个头")
    arrow(d, [(XC, 708), (XC, 726)])
    arrow(d, [(XC, 726), (365, 726), (365, 748)])
    arrow(d, [(XC, 726), (689, 726), (689, 748)])

    panel(d, 150, 748, 430, 92, [
        ("H", "fc_out = Linear(768 → 4)"),
        ("P", "output   [B, 4]   归因 logits"),
        ("M", "3,076 参数 · 辅助任务，只在训练期使用"),
    ], C_MODEL, gap=4)

    panel(d, 619, 748, 430, 92, [
        ("H", "binary_transform = Linear(768 → 2)"),
        ("P", "binary_output   [B, 2]   真假 logits"),
        ("M", "1,538 参数 · 主任务，推理时唯一输出"),
    ], C_MODEL, gap=4)

    arrow(d, [(365, 840), (365, 866), (XC, 866), (XC, 884)])
    arrow(d, [(689, 840), (689, 866), (XC, 866), (XC, 884)])

    panel(d, X, 884, BW, 54, [
        ("H", "return output, binary_output"),
        ("M", "裸 logits，不做 sigmoid / softmax（激活交给损失函数）"),
    ], C_TENSOR, gap=3)

    # ---- ⑦ 激活与损失分工
    tag(946, "⑦ 损失侧")
    arrow(d, [(365, 938), (365, 986)])
    arrow(d, [(689, 938), (689, 986)])
    arrow(d, [(925, 938), (925, 986)])

    panel(d, 60, 986, 330, 110, [
        ("H", "归因头 → BCE"),
        ("C", "F.sigmoid(output)"),
        ("C", "vs fg_label [B,4] float"),
        ("M", "3 个视图各算一次，取平均"),
        ("M", "→ finegrain_loss"),
    ], C_LOSS, gap=3)

    panel(d, 410, 986, 330, 110, [
        ("H", "真假头 → CE"),
        ("C", "CrossEntropy(binary, labels)"),
        ("P", "内部自带 log_softmax"),
        ("M", "只用原文视图的 logits"),
        ("M", "→ sup_loss"),
    ], C_LOSS, gap=3)

    panel(d, 760, 986, 330, 110, [
        ("H", "真假头 → KL 一致性"),
        ("P", "log_softmax(改写i) vs softmax(原文)"),
        ("C", "0.5*KL( aug1 || orig ) + 0.5*KL( aug2 || orig )"),
        ("M", "原文分支未 detach，梯度会回流"),
        ("M", "→ cons_loss"),
    ], C_LOSS, gap=3)

    panel(d, 60, 1116, 1030, 60, [
        ("H", "推理阶段: 只取 binary_output → argmax(dim=1) 即为预测"),
        ("M", "fc_out 的结果被 _ 丢弃，权重可整体删除（load_state_dict(strict=False)）而不影响任何预测"),
    ], C_EVAL, gap=3)

    panel(d, 60, 1192, 1030, 44, [
        ("M", "形状约定: Dataset 每次返回 1 条 [512]，default_collate 把 B 条 stack 成 [B,512]；漏掉 .flatten() 会变成 [B,1,512]"),
    ], C_TENSOR, gap=0)

    img.save(path)          # 直接输出 2x 原尺寸（超采样结果），放大不失真
    return path


# ============================================================ 图 2：端到端流程
def figure_pipeline(path):
    W, H = 1580, 1352
    img, d = new_canvas(W, H)

    title(d, 36, 22, "图 2  SheepDog 端到端处理流程（训练 / 评测两条分支）",
          "src/sheepdog.py  ·  默认 politifact，batch_size=4，max_len=512，n_epochs=5，iters 次重复取平均")

    # ---- ① 数据文件
    section(d, 36, 74, "① 数据文件（data/ 下的 pickle，改写与归因均由离线 LLM 阶段生成，训练时只读）")
    files = [
        ("news_articles/{ds}_train.pkl", ["news", "labels"]),
        ("news_articles/{ds}_test.pkl", ["news", "labels"]),
        ("adversarial_test/{ds}_test_adv_A.pkl", ["news（LLM 改写）"]),
        ("reframings/{ds}_train_{objective|neutral|", ["emotionally_triggering|sensational}.pkl", "rewritten x 4"]),
        ("veracity_attributions/", ["{ds}_fake_standards_{oe|ns}.pkl", "orig/mainstream/tabloid_fg"]),
    ]
    bx, bw, gap = 36, 286, 14
    for i, (name, keys) in enumerate(files):
        x = bx + i * (bw + gap)
        panel(d, x, 100, bw, 86, [("P", name)] + [("M", k) for k in keys], C_DATA, gap=3)
    box_centers = [bx + i * (bw + gap) + bw / 2 for i in range(len(files))]

    # ---- 汇流母线
    for cx in box_centers:
        arrow(d, [(cx, 186), (cx, 198)], color=(150, 158, 172), w=1.4, head=5)
    d.line([(box_centers[0] * S, 198 * S), (box_centers[-1] * S, 198 * S)],
           fill=(150, 158, 172), width=int(1.4 * S))

    LX, LW = 36, 724
    RX, RW = 800, 724
    LXC, RXC = LX + LW / 2, RX + RW / 2

    for cx in (LXC, RXC):
        arrow(d, [(cx, 198), (cx, 228)], color=(150, 158, 172), w=1.4, head=5)

    # ---- 车道标题
    rrect(d, LX, 228, LW, 26, (226, 242, 233), (46, 139, 87), r=6, width=1.5)
    text(d, LXC, 241, "训练分支 · 每个 epoch 重新载入改写数据", font(YAHEI_B, 11.5), (24, 92, 58), anchor="mm")
    rrect(d, RX, 228, RW, 26, (240, 233, 249), (128, 90, 186), r=6, width=1.5)
    text(d, RXC, 241, "评测分支 · 仅在最后一个 epoch 结束后执行一次", font(YAHEI_B, 11.5), (78, 54, 116), anchor="mm")

    arrow(d, [(LXC, 254), (LXC, 268)], color=(150, 158, 172), w=1.4, head=5)
    arrow(d, [(RXC, 254), (RXC, 268)], color=(150, 158, 172), w=1.4, head=5)

    draw_lane(d, LEFT_STEPS, LX, LW)
    draw_lane(d, RIGHT_STEPS, RX, RW)

    # ---- ⑨ 坑位与细节
    section(d, 36, 1200, "⑨ 读代码时值得盯住的 5 个细节（均已写进源码注释，行为未改）")
    notes = [
        ("attention_mask_aug2", ["sheepdog.py:114 取了 aug1 的 mask", "aug2 与 aug1 长度不同会误遮 token"]),
        ("cons_loss 未 detach", ["原文分支 out_probs 无 detach", "梯度会同时回流原文前向"]),
        ("无验证集 / 无早停", ["固定训满 5 epoch 才评测一次", "超参无法在训练过程中挑选"]),
        ("pooler 未预训练", ["RoBERTa 去掉 NSP，pooler 近似随机", "可换 [CLS] 或 mean-pooling"]),
        ("算力与显存", ["bs=4 x 3 视图 ≈ 等效 12 条/步", "OOM 时优先把 batch_size 降到 1~2"]),
    ]
    nw, ngap = 292, 14
    for i, (head, lines) in enumerate(notes):
        panel(d, 36 + i * (nw + ngap), 1222, nw, 104,
              [("H", head)] + [("M", t) for t in lines], C_WARN, gap=5)

    img.save(path)          # 2x 原尺寸
    return path


# ---- 车道内容（数据驱动，方便以后改图只改这里）
LANE_LEFT = (36, 724)
LANE_RIGHT = (800, 724)

LEFT_STEPS = [
    (268, 86, [
        ("H", "load_articles(ds)   +   load_reframing(ds)"),
        ("C", "x_train, y_train, x_train_res1, x_train_res2, fg x3"),
        ("M", "load_reframing 每 epoch 随机抽一半样本换用另一种风格 → 风格混合"),
    ], C_DATA),
    (370, 78, [
        ("P", "文本与标签：x_train 为 list[str]，y_train 为 0/1"),
        ("C", "x_train_res1/2: ndarray(N,)    fg: (N,4) 0/1"),
        ("M", "真新闻在数据构造时，归因标签被设为全 0"),
    ], C_TENSOR),
    (464, 86, [
        ("H", "NewsDatasetAug（Dataset，训练专用）"),
        ("P", "3 个视图各自 encode_plus → 截断 / 补齐 → 定长 512"),
        ("P", "10 键: input_ids/mask x3 + labels + fg_label x3"),
    ], C_MODEL),
    (566, 64, [
        ("H", "DataLoader(batch_size=4, shuffle=True, num_workers=5)"),
        ("M", "Windows 下多进程 spawn 较慢，建议改 num_workers=0"),
    ], C_MODEL),
    (646, 78, [
        ("P", "一个 batch：原文 + 改写1 + 改写2 的 input_ids 与 attention_mask"),
        ("M", "注意 attention_mask_aug2 实际取的是 aug1 的 mask（原代码疑似笔误，未修）"),
    ], C_TENSOR),
    (740, 100, [
        ("H", "同一份权重前向 3 次（算力 ≈ 普通训练的 3 倍）"),
        ("C", "model(ids, mask) -> (attr[B,4], logits[B,2])   x3"),
        ("M", "dropout 每次重新采样 → 三个视图被独立扰动"),
    ], C_MODEL),
    (856, 150, [
        ("H", "三项损失等权相加，没有任何额外权重"),
        ("L", "sup  = CrossEntropy(logits_orig, labels)"),
        ("L", "cons = 0.5*KL(logp_aug1 | p_orig)"),
        ("L", "     + 0.5*KL(logp_aug2 | p_orig)"),
        ("L", "fg   = [BCE(sig(attr0),fg0) + BCE(sig(attr1),fg1)"),
        ("L", "        + BCE(sig(attr2),fg2)] / 3"),
        ("M", "cons 的原文分支未 detach，梯度会回流"),
    ], C_LOSS),
    (1022, 78, [
        ("H", "反传与参数更新"),
        ("C", "total.backward(); optimizer.step(); scheduler.step()"),
        ("M", "AdamW(lr=2e-5) · 线性衰减 10000 步 · 共 5 个 epoch"),
    ], C_MODEL),
    (1116, 64, [
        ("C", "torch.save -> checkpoints/{ds}_iter{i}.m"),
        ("M", "外层重复 iters 次（set_seed(iter)），结果记入 logs/"),
    ], C_TENSOR),
]

RIGHT_STEPS = [
    (268, 86, [
        ("H", "load_articles(ds)（同一个函数）"),
        ("C", "x_test, x_test_res, y_test"),
        ("M", "对抗集固定加载 A 集；要评 B/C/D 需改 utils/load_data.py"),
    ], C_DATA),
    (370, 78, [
        ("P", "原始测试集与对抗测试集：文本不同、标签相同"),
        ("C", "len(x_test) == len(x_test_res)"),
        ("M", "共用 y_test → 两套指标可直接相减 = 鲁棒性代价"),
    ], C_TENSOR),
    (464, 86, [
        ("H", "NewsDataset（Dataset，评测专用）"),
        ("P", "只有 1 个视图，不做任何增强或风格改写"),
        ("P", "4 键: input_ids / attention_mask / labels / news_text"),
    ], C_MODEL),
    (566, 64, [
        ("H", "DataLoader(batch_size=4, shuffle=False, num_workers=0)"),
        ("M", "顺序固定 → 预测顺序与 y_test 严格对齐"),
    ], C_MODEL),
    (646, 78, [
        ("P", "一个 batch：input_ids[B,512] · attention_mask[B,512] · labels[B]"),
        ("M", "news_text 只是留档字符串，模型不使用"),
    ], C_TENSOR),
    (740, 100, [
        ("H", "model.eval()  →  dropout 关闭，前向确定性"),
        ("C", "with torch.no_grad(): _, logits = model(...)"),
        ("M", "只取第二个返回值（真假 logits），归因头被丢弃"),
    ], C_MODEL),
    (856, 150, [
        ("H", "预测与指标（macro 平均，两类等权）"),
        ("L", "pred = logits.argmax(dim=1)"),
        ("L", "acc / precision / recall / f1     <- x_test"),
        ("L", "acc_res / precision_res / ...     <- x_test_res"),
        ("M", "对抗集不重新训练，只替换文本"),
        ("M", "y_pred_res 与 y_test 顺序对齐后逐元素比较"),
    ], C_EVAL),
    (1022, 78, [
        ("H", "鲁棒性代价 = Acc - Acc_res"),
        ("M", "论文主指标：差值越小，说明模型越不受文风变化影响"),
    ], C_EVAL),
    (1116, 64, [
        ("C", "logs/log_{ds}_{model}.iter{N}"),
        ("M", "iters 次结果取平均后写入日志"),
    ], C_TENSOR),
]


def draw_lane(d, steps, x, w):
    cx = x + w / 2
    for i, (y, h, rows, col) in enumerate(steps):
        panel(d, x, y, w, h, rows, col, gap=4)
        if i:
            py = steps[i - 1][0] + steps[i - 1][1]
            arrow(d, [(cx, py), (cx, y)], color=(150, 158, 172), w=1.5, head=6)


if __name__ == "__main__":
    for fn, name in ((figure_model, "model.png"), (figure_pipeline, "pipeline.png")):
        out = os.path.join(OUT_DIR, name)
        fn(out)
        print("wrote", out, os.path.getsize(out) // 1024, "KB")

