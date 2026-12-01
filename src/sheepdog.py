"""
SheepDog: 面向 LLM 风格攻击的鲁棒假新闻检测（KDD 2024, Wu et al.）

论文: Fake News in Sheep's Clothing: Robust Fake News Detection Against
      LLM-Empowered Style Attacks
作用: 训练入口。读 data/ 下的 pickle 数据，训练 RoBERTa 双头分类器，
      在「原始测试集」与「LLM 风格攻击后的对抗测试集」上分别评测。

三路信号（对应论文的三点设计）:
  1) 风格多样的改写: data/reframings/ 里每条训练新闻有 4 种风格改写（离线用 LLM 生成）
  2) 风格无关训练:   同一条新闻同时前向 原文 + 2 个改写视图，用 KL 一致性约束把改写视图的
                     预测拉回原文预测
  3) 内容导向归因:   4 维二分类辅助任务（缺可信来源/虚假误导/有偏见/与权威矛盾），
                     只做训练监督，推理时不使用

运行:
    python src/sheepdog.py --dataset_name politifact --model_name sheepdog --iters 10
（必须在仓库根目录执行，因为数据与输出都用相对路径）

输出:
    checkpoints/{dataset}_iter{i}.m      每次迭代的模型权重
    logs/log_{dataset}_{model_name}.iter{N}   所有迭代的逐次结果与平均值
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaModel, RobertaTokenizer, AdamW, get_linear_schedule_with_warmup
import torch
import argparse
import numpy as np
import sys, os
# 允许从仓库根目录以 `python src/sheepdog.py` 的方式导入 utils/ 下的模块
sys.path.append(os.getcwd())
from utils.load_data import *
import warnings
from sklearn.metrics import precision_recall_fscore_support as score
from sklearn.metrics import accuracy_score
from tqdm import tqdm
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 命令行参数
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument('--dataset_name', default='politifact', type=str)   # politifact / gossipcop / lun
parser.add_argument('--model_name', default='Pretrained-LM', type=str)  # 仅用于日志文件命名，不影响 backbone
parser.add_argument('--iters', default=2, type=int)                     # 重复训练次数（换种子），结果取平均
parser.add_argument('--batch_size', default=4, type=int)                # 显存不足时先降这个（每个 batch 实际要前向 3 次）
parser.add_argument('--n_epochs', default=5, type=int)
args = parser.parse_args()

# 硬编码使用 GPU；无 CUDA 环境需改为 torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cuda")

# 全局固定随机种子（保证可复现；每次迭代会用 set_seed(iter) 再覆盖一次）
torch.manual_seed(0)
np.random.seed(0)
torch.backends.cudnn.deterministic = True
torch.cuda.manual_seed_all(0)


# ---------------------------------------------------------------------------
# 数据集：训练集需要「原文 + 两个改写视图 + 归因标签」，所以是多字段 Dataset
# ---------------------------------------------------------------------------
class NewsDatasetAug(Dataset):
    """
    texts:      原文
    aug_texts1/2: 同一批新闻的两个风格改写（来自 load_reframing）
    labels:     真假标签（0 真 / 1 假）
    fg_label:   4 维归因标签（真新闻在数据构造时被设为全 0）
    aug_fg1/2:  两个改写视图对应的 4 维归因标签
    """
    def __init__(self, texts, aug_texts1, aug_texts2, labels, fg_label, aug_fg1, aug_fg2, tokenizer, max_len):
        self.texts = texts
        self.aug_texts1 = aug_texts1
        self.aug_texts2 = aug_texts2
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.labels = labels
        self.fg_label = fg_label
        self.aug_fg1 = aug_fg1
        self.aug_fg2 = aug_fg2

    def __getitem__(self, item):
        text = self.texts[item]
        aug_text1 = self.aug_texts1[item]
        aug_text2 = self.aug_texts2[item]
        label = self.labels[item]
        fg_label = self.fg_label[item]
        aug_fg1 = self.aug_fg1[item]
        aug_fg2 = self.aug_fg2[item]
        # 三个视图各自分词；统一截断/补齐到 max_len(=512)
        # 注意: pad_to_max_length 是旧版 transformers 的参数，新版需换成 padding='max_length'
        encoding = self.tokenizer.encode_plus(text, add_special_tokens=True, max_length=self.max_len,
                pad_to_max_length=True, truncation=True, return_token_type_ids=False, return_attention_mask=True, return_tensors='pt')

        aug1_encoding = self.tokenizer.encode_plus(aug_text1, add_special_tokens=True, max_length=self.max_len,
                pad_to_max_length=True, truncation=True, return_token_type_ids=False, return_attention_mask=True, return_tensors='pt')

        aug2_encoding = self.tokenizer.encode_plus(aug_text2, add_special_tokens=True, max_length=self.max_len,
                pad_to_max_length=True, truncation=True, return_token_type_ids=False, return_attention_mask=True, return_tensors='pt')

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'input_ids_aug1': aug1_encoding['input_ids'].flatten(),
            'input_ids_aug2': aug2_encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'attention_mask_aug1': aug1_encoding['attention_mask'].flatten(),
            # 注意: 原文这里写的是 aug1_encoding，即第二个改写视图复用了第一个视图的 mask，
            #       很可能是笔误（aug2 与 aug1 长度不同时，会遮掉 aug2 的真实 token）。
            #       为了与论文数字保持一致，此处保留原写法；若要修，把它改成 aug2_encoding 即可。
            'attention_mask_aug2': aug1_encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long),
            # 归因是多标签（4 个独立 0/1），所以用 float 张量配 BCE
            'fg_label': torch.FloatTensor(fg_label),
            'fg_label_aug1': torch.FloatTensor(aug_fg1),
            'fg_label_aug2': torch.FloatTensor(aug_fg2),
        }

    def __len__(self):
        return len(self.texts)


class NewsDataset(Dataset):
    """
    推理/评测用的「干净版」数据集：一条新闻 + 一个真假标签，不做任何风格增强。

    与训练用的 NewsDatasetAug 的分工:
        NewsDatasetAug   原文 + 2 个 LLM 风格改写视图 + 4 维归因标签   -> 训练
        NewsDataset      只有原文                                      -> 评测
    两者共用同一个 tokenizer 与 max_len，保证训练/评测的词表、截断长度完全一致。
    评测时不喂改写视图，是因为鲁棒性要看模型在「没见过的文风」上的表现，
    而不是在训练时已经用 KL 一致性对齐过的那几种改写上。

    典型用法（见 create_eval_loader）:
        ds = NewsDataset(x_test, np.array(y_test), tokenizer, max_len=512)
        loader = DataLoader(ds, batch_size=4, num_workers=0)   # 默认 shuffle=False
        for batch in loader:
            batch['input_ids']      # [B, 512]
            batch['attention_mask'] # [B, 512]
            batch['labels']         # [B]

    注意:
        1) texts 与 labels 必须等长且一一对应，类内不做校验；长度不一致只会在
           取到越界索引时才 IndexError，报错位置离真正原因很远。
        2) 本类只服务推理，所以不返回 4 维归因标签：归因头 fc_out 是训练期的辅助任务，
           推理只取 RobertaClassifier.forward 的第二个返回值（真假 logits）。
        3) 原始测试集与对抗测试集共用同一份 y_test（load_articles 的 'labels'），
           因此两套指标可以直接相减，得到「被风格攻击后」的性能下降。
    """

    def __init__(self, texts, labels, tokenizer, max_len):
        # list[str]，新闻正文（对应 pkl 里的 'news' 字段）
        self.texts = texts
        # 0 = 真 / 1 = 假；调用方已转成 np.array，这里可直接用整数下标取
        self.labels = labels
        # RobertaTokenizer：提供 BPE 切词 + 词表映射
        self.tokenizer = tokenizer
        # 定长 512；roberta-base 的 max_position_embeddings = 514，去掉 2 个特殊符正好 512
        self.max_len = max_len

    def __getitem__(self, item):
        # 惰性编码：只有被 DataLoader 取到的那条样本才做 tokenize，
        # 所以内存里始终只存原始字符串，而不是全量 token 张量。
        text = self.texts[item]
        label = self.labels[item]
        # 编码 + 截断 + 补齐一次完成；所有样本都被做成等长的 max_len，便于 default_collate 直接 stack
        encoding = self.tokenizer.encode_plus(text, add_special_tokens=True, max_length=self.max_len,
                pad_to_max_length=True, truncation=True, return_token_type_ids=False, return_attention_mask=True, return_tensors='pt')
        # 参数含义:
        #   add_special_tokens=True  自动加 <s> ... </s>
        #   truncation=True          超长从右侧截掉（新闻普遍超过 512 个 subword，必然被截断）
        #   pad_to_max_length=True   不足 512 用 <pad> 补齐。注意：这是 transformers<3.0 的旧参数名，
        #                            4.x 上应换成 padding='max_length'，否则会被吞进 **kwargs 并触发弃用警告
        #   attention_mask=True      必需项，缺了它 <pad> 会参与 self-attention，污染句表示
        #   token_type_ids=False     RoBERTa 输入里没有 segment id，不生成可省一份张量
        #   return_tensors='pt'      直接返回 Tensor，此时形状是 [1, max_len]（把单条当成 batch=1）

        return {
            # 原文保留在 batch 里，模型完全不用，仅供人工检查误判样本。
            # 注意：这是 str，default_collate 会把它拼成 list[str]；开多 worker 或 pin_memory 时要留意这份额外开销，
            #       若不需要，改成返回索引 'idx': torch.tensor(item) 更省，回查时用 self.texts[idx] 即可。
            'news_text': text,
            # [1, max_len] -> [max_len]：Dataset 的约定是返回「单条」样本，
            # 由 DataLoader 负责把 B 条 stack 成 [B, max_len]；忘了 flatten 会得到 [B, 1, max_len] 并被模型报形状错误
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            # CrossEntropyLoss 要求 target 是 int64 的类别索引（不是 one-hot），collate 后形状为 [B]
            'labels': torch.tensor(label, dtype=torch.long)
        }

    def __len__(self):
        # DataLoader 用它决定一个 epoch 的 batch 数、以及 shuffle 的索引范围
        return len(self.texts)


# ---------------------------------------------------------------------------
# 模型：RoBERTa 主干 + 两个头
#   fc_out        -> 4 维归因（辅助任务，训练用）
#   binary_transform -> 2 维真假分类（真正输出）
# 两个头共享同一个 [CLS] 表示，归因头起到「逼表示包含内容特征」的作用
# ---------------------------------------------------------------------------
class RobertaClassifier(nn.Module):
    def __init__(self, n_classes):
        super(RobertaClassifier, self).__init__()
        self.roberta = RobertaModel.from_pretrained('roberta-base')   # 首次运行会自动下载权重
        self.dropout = nn.Dropout(p = 0.5)
        self.fc_out = nn.Linear(self.roberta.config.hidden_size, n_classes)        # 768 -> 4，归因头
        self.binary_transform = nn.Linear(self.roberta.config.hidden_size, 2)      # 768 -> 2，真假头


    def forward(self, input_ids, attention_mask):
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        pooled_outputs = outputs[1]          # [CLS] 经 pooler 后的句向量
        pooled_outputs = self.dropout(pooled_outputs)
        output = self.fc_out(pooled_outputs)             # 归因 logits
        binary_output = self.binary_transform(pooled_outputs)   # 真假 logits

        return output, binary_output




def create_train_loader(contents, contents_aug1, contents_aug2, labels, fg_label, aug_fg1, aug_fg2, tokenizer, max_len, batch_size):
    """
    把「原文 + 2 个风格改写视图」及其标签打包成一个训练用 DataLoader。

    参数（全部是位置参数，调用处 sheepdog.py 有逐项注释，换序不会报错但会掉精度）:
        contents      list[str]     原文（视图 0）
        contents_aug1 ndarray(N,)   改写视图 1：objective / neutral 随机各半
        contents_aug2 ndarray(N,)   改写视图 2：emotionally_triggering / sensational 随机各半
        labels        (N,)          真假标签 0/1，三个视图共用
        fg_label      (N, 4)        原文的 4 维归因标签（orig_fg）
        aug_fg1       (N, 4)        视图 1 的归因标签（mainstream_fg）
        aug_fg2       (N, 4)        视图 2 的归因标签（tabloid_fg）
        tokenizer / max_len / batch_size

    返回:
        DataLoader，每个 batch 含 10 个键（见 NewsDatasetAug.__getitem__）。
    """
    ds = NewsDatasetAug(texts = contents, aug_texts1 = contents_aug1, aug_texts2 = contents_aug2, labels = np.array(labels), \
                        fg_label = fg_label, aug_fg1 = aug_fg1, aug_fg2 = aug_fg2, tokenizer=tokenizer, max_len=max_len)
    # num_workers=5 在 Linux 上没问题，Windows 上多进程 spawn 较慢，建议改 0
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=5)

def create_eval_loader(contents, labels, tokenizer, max_len, batch_size):
    ds = NewsDataset(texts = contents, labels = np.array(labels), tokenizer=tokenizer, max_len=max_len)

    return DataLoader(ds, batch_size=batch_size, num_workers=0)



def set_seed(seed):
    """每次迭代换种子，用来估计算法的稳定性（论文报告的是多次平均）。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)


def train_model(tokenizer, max_len, n_epochs, batch_size, datasetname, iter):
    """
    单次完整训练 + 评测，返回 (原始测试集指标, 对抗测试集指标)。

    参数:
        iter: 当前是第几次重复（只用于日志和权重文件名）
    返回:
        acc, precision, recall, fscore                  原始测试集
        acc_res, precision_res, recall_res, fscore_res  对抗测试集
    """
    # 训练集/原始测试集/对抗测试集一次读入
    # 注意: load_articles 内部写死只加载对抗集 A；要评测 B/C/D 需改 utils/load_data.py
    x_train, x_test, x_test_res, y_train, y_test = load_articles(datasetname)
    test_loader = create_eval_loader(x_test, y_test, tokenizer, max_len, batch_size)
    test_loader_res = create_eval_loader(x_test_res, y_test, tokenizer, max_len, batch_size)

    model = RobertaClassifier(n_classes = 4).to(device)   # 每次迭代都重新初始化，互不影响
    train_losses = []
    train_accs = []
    optimizer = AdamW(model.parameters(), lr=2e-5)
    # 调度器按固定 10000 步衰减：小数据集一轮只有几百步，学习率实际上几乎不降
    total_steps = 10000
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    for epoch in range(n_epochs):
        model.train()
        # 每个 epoch 重新读改写数据：文件较大（数十 MB），但每轮会重新随机混合风格，相当于额外增强
        # 返回: 两个改写视图 + 对应的 4 维归因标签
        x_train_res1, x_train_res2, y_train_fg, y_train_fg_m, y_train_fg_t = load_reframing(args.dataset_name)

        # ------------------------------------------------------------------
        # 构造训练 DataLoader：7 个数组 + tokenizer 打包成
        #   NewsDatasetAug(texts, aug_texts1, aug_texts2, labels, fg_label, aug_fg1, aug_fg2, tokenizer, max_len)
        # 外面再套一层 DataLoader(batch_size=4, shuffle=True, num_workers=5)。
        #
        # 实参 -> Dataset 字段（与 create_train_loader 的形参严格按位置对应，不能换序）:
        #   x_train        -> texts        原文（视图 0）        list[str]    长度 N
        #   x_train_res1   -> aug_texts1   改写视图 1            ndarray(N,)  objective / neutral 随机各半
        #   x_train_res2   -> aug_texts2   改写视图 2            ndarray(N,)  emotional / sensational 随机各半
        #   y_train        -> labels       真假标签 0/1          list[int]    三个视图共用
        #   y_train_fg     -> fg_label     原文的 4 维归因标签   (N, 4) 0/1   orig_fg
        #   y_train_fg_m   -> aug_fg1      视图 1 的 4 维归因    (N, 4)       mainstream_fg
        #   y_train_fg_t   -> aug_fg2      视图 2 的 4 维归因    (N, 4)       tabloid_fg
        #   tokenizer / max_len / batch_size：分别用于分词、定长 512、每 batch 条数（4）
        #
        # 注意:
        # 1) 后三个 (N,4) 数组形状完全相同，写错顺序不会报错，只会静默掉精度；
        #    改成关键字实参可彻底避免（行为完全等价）。
        # 2) 三个 fg 标签必须与各自视图的文本配对：load_reframing 换文本时会用同一批
        #    replace_idx 换标签，所以这里拿到手就是配好的，不要再自己打乱顺序。
        # 3) 构造 Dataset 不触发分词（懒加载），真正的 encode_plus 发生在 DataLoader
        #    取 batch 时；num_workers=5 在 Windows 上建议改 0。
        # ------------------------------------------------------------------
        train_loader = create_train_loader(
            x_train,          # 视图 0：原文
            x_train_res1,     # 视图 1：objective / neutral
            x_train_res2,     # 视图 2：emotionally_triggering / sensational
            y_train,          # 真假标签，三视图共用
            y_train_fg,       # 原文的归因标签
            y_train_fg_m,     # 视图 1（主流口径）的归因标签
            y_train_fg_t,     # 视图 2（小报口径）的归因标签
            tokenizer, max_len, batch_size,
        )

        avg_loss = []
        avg_acc = []
        batch_idx = 0

        for Batch_data in tqdm(train_loader):

            # ---- 取一个 batch 的三个视图 ----
            input_ids = Batch_data["input_ids"].to(device)
            attention_mask = Batch_data["attention_mask"].to(device)
            input_ids_aug1 = Batch_data["input_ids_aug1"].to(device)
            attention_mask_aug1 = Batch_data["attention_mask_aug1"].to(device)
            input_ids_aug2 = Batch_data["input_ids_aug2"].to(device)
            attention_mask_aug2 = Batch_data["attention_mask_aug2"].to(device)
            targets = Batch_data["labels"].to(device)
            fg_labels = Batch_data["fg_label"].to(device)
            fg_labels_aug1 = Batch_data["fg_label_aug1"].to(device)
            fg_labels_aug2 = Batch_data["fg_label_aug2"].to(device)

            # ---- 三个视图各前向一次（算力约为普通训练的 3 倍）----
            out_labels, out_labels_bi = model(input_ids=input_ids, attention_mask=attention_mask)
            out_labels_aug1, out_labels_bi_aug1  = model(input_ids=input_ids_aug1, attention_mask=attention_mask_aug1)
            out_labels_aug2, out_labels_bi_aug2 = model(input_ids=input_ids_aug2, attention_mask=attention_mask_aug2)

            # ---- 损失 1: 归因辅助任务（4 维二分类），三个视图取平均 ----
            fg_criterion = nn.BCELoss()
            finegrain_loss = (fg_criterion(F.sigmoid(out_labels),fg_labels) + fg_criterion(F.sigmoid(out_labels_aug1),fg_labels_aug1) + \
                               fg_criterion(F.sigmoid(out_labels_aug2),fg_labels_aug2)) / 3

            # ---- 损失 2: 真假分类（主任务）----
            out_probs = F.softmax(out_labels_bi, dim = -1)
            aug_log_prob1 = F.log_softmax(out_labels_bi_aug1, dim = -1)
            aug_log_prob2 = F.log_softmax(out_labels_bi_aug2, dim = -1)

            sup_criterion = nn.CrossEntropyLoss()
            sup_loss = sup_criterion(out_labels_bi, targets)

            # ---- 损失 3: 风格一致性 ----
            # 让「改写视图」的预测分布接近「原文视图」的预测分布：不管文风怎么变，判断应一致
            # 注: KLDivLoss(input=log_prob, target=prob) 计算的是 KL(target || input)，
            #     这里 out_probs 未 detach，梯度也会流回原文分支（作者可能本意是 detach）
            cons_criterion = nn.KLDivLoss(reduction = 'batchmean')
            cons_loss = 0.5 * cons_criterion(aug_log_prob1, out_probs) + 0.5 * cons_criterion(aug_log_prob2, out_probs)
       
            # 三项等权相加，没有额外调权
            loss = sup_loss + cons_loss + finegrain_loss

            optimizer.zero_grad()
            loss.backward()
            avg_loss.append(loss.item())
            optimizer.step()
            scheduler.step()
            _, pred = out_labels_bi.max(dim=-1)
            correct = pred.eq(targets).sum().item()
            train_acc = correct / len(targets)
            avg_acc.append(train_acc)
            batch_idx = batch_idx + 1

        train_losses.append(np.mean(avg_loss))
        train_accs.append(np.mean(avg_acc))


        print("Iter {:03d} | Epoch {:05d} | Train Acc. {:.4f}".format(iter, epoch, train_acc))

        # ---- 只在最后一个 epoch 之后评测（不做 early stopping，也没有验证集）----
        if epoch == n_epochs - 1:
            model.eval()
            y_pred = []
            y_pred_res = []
            y_test = []

            # 原始测试集
            for Batch_data in tqdm(test_loader):
                with torch.no_grad():
                    input_ids = Batch_data["input_ids"].to(device)
                    attention_mask = Batch_data["attention_mask"].to(device)
                    targets = Batch_data["labels"].to(device)
                    # 只取第二个返回值（真假 logits），归因头在推理时不用
                    _, val_out = model(input_ids=input_ids, attention_mask=attention_mask)
                    _, val_pred = val_out.max(dim=1)

                    y_pred.append(val_pred)
                    y_test.append(targets)

            # 对抗测试集（LLM 改写后的同一批新闻）
            for Batch_data in tqdm(test_loader_res):
                with torch.no_grad():
                    input_ids_aug = Batch_data["input_ids"].to(device)
                    attention_mask_aug = Batch_data["attention_mask"].to(device)
                    _, val_out_aug = model(input_ids=input_ids_aug, attention_mask=attention_mask_aug)
                    _, val_pred_aug = val_out_aug.max(dim=1)
                    y_pred_res.append(val_pred_aug)


            y_pred = torch.cat(y_pred, dim=0)
            y_test = torch.cat(y_test, dim=0)
            y_pred_res = torch.cat(y_pred_res, dim=0)

            # macro 平均：两类等权，避免类别不平衡时被多数类淹没
            acc = accuracy_score(y_test.detach().cpu().numpy(), y_pred.detach().cpu().numpy())
            precision, recall, fscore, _ = score(y_test.detach().cpu().numpy(), y_pred.detach().cpu().numpy(), average='macro')


            acc_res = accuracy_score(y_test.detach().cpu().numpy(), y_pred_res.detach().cpu().numpy())
            precision_res, recall_res, fscore_res, _ = score(y_test.detach().cpu().numpy(), y_pred_res.detach().cpu().numpy(), average='macro')


    # 每次迭代单独存一个权重文件
    torch.save(model.state_dict(), 'checkpoints/' + datasetname + '_iter' + str(iter) + '.m')

    print("-----------------End of Iter {:03d}-----------------".format(iter))
    print(['Global Test Accuracy:{:.4f}'.format(acc),
        'Precision:{:.4f}'.format(precision),
        'Recall:{:.4f}'.format(recall),
        'F1:{:.4f}'.format(fscore)])

    print("-----------------Restyle-----------------")
    print(['Global Test Accuracy:{:.4f}'.format(acc_res),
        'Precision:{:.4f}'.format(precision_res),
        'Recall:{:.4f}'.format(recall_res),
        'F1:{:.4f}'.format(fscore_res)])
    
    return acc, precision, recall, fscore, acc_res, precision_res, recall_res, fscore_res


# ---------------------------------------------------------------------------
# 主流程：重复 iters 次（换种子），最后汇报平均值
# ---------------------------------------------------------------------------
datasetname=args.dataset_name
batch_size = args.batch_size
max_len = 512        # RoBERTa 最大长度；politifact 约 43% 的文章会被截断
tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
n_epochs = args.n_epochs
iterations=args.iters

test_accs = []
prec_all, rec_all, f1_all = [], [], []
test_accs_res = []
prec_all_res, rec_all_res, f1_all_res = [], [], []


for iter in range(iterations):
    set_seed(iter)
    acc, prec, recall, f1, \
    acc_res, prec_res, recall_res, f1_res = train_model(tokenizer,
                                                max_len,
                                                n_epochs,
                                                batch_size,
                                                datasetname,
                                                iter)

    test_accs.append(acc)
    prec_all.append(prec)
    rec_all.append(recall)
    f1_all.append(f1)
    test_accs_res.append(acc_res)
    prec_all_res.append(prec_res)
    rec_all_res.append(recall_res)
    f1_all_res.append(f1_res)

# 多轮平均：单个结果方差较大（尤其 politifact 测试集只有 90 条）
print("Total_Test_Accuracy: {:.4f}|Prec_Macro: {:.4f}|Rec_Macro: {:.4f}|F1_Macro: {:.4f}".format(
    sum(test_accs) / iterations, sum(prec_all) /iterations, sum(rec_all) /iterations, sum(f1_all) / iterations))

print("Restyle_Test_Accuracy: {:.4f}|Prec_Macro: {:.4f}|Rec_Macro: {:.4f}|F1_Macro: {:.4f}".format(
    sum(test_accs_res) / iterations, sum(prec_all_res) /iterations, sum(rec_all_res) /iterations, sum(f1_all_res) / iterations))


# 逐次结果 + 平均值写入日志，便于之后做显著性比较
with open('logs/log_' +  datasetname + '_' + args.model_name + '.' + 'iter' + str(iterations), 'a+') as f:
    f.write('-------------Original-------------\n')
    f.write('All Acc.s:{}\n'.format(test_accs))
    f.write('All Prec.s:{}\n'.format(prec_all))
    f.write('All Rec.s:{}\n'.format(rec_all))
    f.write('All F1.s:{}\n'.format(f1_all))
    f.write('Average acc.: {} \n'.format(sum(test_accs) / iterations))
    f.write('Average Prec / Rec / F1 (macro): {}, {}, {} \n'.format(sum(prec_all) /iterations, sum(rec_all) /iterations, sum(f1_all) / iterations))


    f.write('\n-------------Adversarial------------\n')
    f.write('All Acc.s:{}\n'.format(test_accs_res))
    f.write('All Prec.s:{}\n'.format(prec_all_res))
    f.write('All Rec.s:{}\n'.format(rec_all_res))
    f.write('All F1.s:{}\n'.format(f1_all_res))    
    f.write('Average acc.: {} \n'.format(sum(test_accs_res) / iterations))
    f.write('Average Prec / Rec / F1 (macro): {}, {}, {} \n'.format(sum(prec_all_res) /iterations, sum(rec_all_res) /iterations, sum(f1_all_res) / iterations))
