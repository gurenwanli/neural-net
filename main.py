import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, matthews_corrcoef, confusion_matrix, roc_curve, auc
from sklearn.model_selection import StratifiedKFold
from Bio import SeqIO
from collections import Counter
from data.data_loader import *
from torch.utils.data import TensorDataset, DataLoader

import sys
# ==========================================
# 1. 全局参数配置
# ==========================================
CONFIG = {
    'seq_len': 41,          # 序列长度，必须为41
    'n_splits': 5,          # 5折交叉验证
    'batch_size': 32,
    'epochs': 50,
    'patience': 10,         # 早停机制
    'lr': 0.0021,
    'dropout': 0.6,
    'device': torch.device("cuda" if torch.cuda.is_available() else "cpu")
}

# ==========================================
# 3. TS-m6A-DL 模型架构
# ==========================================
class ConvBlock(nn.Module):
    def __init__(self, in_channels):
        super(ConvBlock, self).__init__()
        # 标准卷积
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=3, stride=1, padding=1)
        # 1x1 卷积 (降维/特征融合)
        self.conv2 = nn.Conv1d(64, 16, kernel_size=1, stride=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.dropout = nn.Dropout(p=0.6)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = self.dropout(x)
        return x


class TSm6ADL(nn.Module):
    def __init__(self):
        super(TSm6ADL, self).__init__()
        # 输入维度 (Batch, 4, 41)
        self.block1 = ConvBlock(in_channels=4)  # -> Length 20
        self.block2 = ConvBlock(in_channels=16)  # -> Length 10
        self.block3 = ConvBlock(in_channels=16)  # -> Length 5

        # Flatten Concatenation
        # Block1 out: 16 * 20 = 320
        # Block2 out: 16 * 10 = 160
        # Block3 out: 16 * 5  = 80
        # Total = 560
        self.fc = nn.Linear(560, 16)
        self.relu_fc = nn.ReLU()
        self.out = nn.Linear(16, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out1 = self.block1(x)
        out2 = self.block2(out1)
        out3 = self.block3(out2)

        flat1 = out1.view(out1.size(0), -1)
        flat2 = out2.view(out2.size(0), -1)
        flat3 = out3.view(out3.size(0), -1)

        combined = torch.cat((flat1, flat2, flat3), dim=1)
        x = self.relu_fc(self.fc(combined))
        x = self.sigmoid(self.out(x))
        return x


# ==========================================
# 4. 训练与评估功能
# ==========================================
def calculate_metrics(y_true, y_pred_prob):
    """计算 ACC, SN, SP, MCC, AUC"""
    y_pred = (np.array(y_pred_prob) > 0.5).astype(int)
    y_true = np.array(y_true)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    sn = tp / (tp + fn) if (tp + fn) > 0 else 0
    sp = tn / (tn + fp) if (tn + fp) > 0 else 0
    acc = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_pred_prob)
    except:
        auc = 0.5
    return [acc, sn, sp, mcc, auc]


# ==========================================
# 4. 训练与评估功能
# ==========================================
def calculate_metrics(y_true, y_pred_prob):
    """计算 ACC, SN, SP, MCC, AUC"""
    y_pred = (np.array(y_pred_prob) > 0.5).astype(int)
    y_true = np.array(y_true)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    sn = tp / (tp + fn) if (tp + fn) > 0 else 0
    sp = tn / (tn + fp) if (tn + fp) > 0 else 0
    acc = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_pred_prob)
    except:
        auc = 0.5
    return [acc, sn, sp, mcc, auc]


def train_fold(fold_idx, train_data, fold_info, config):
    print(f"\n>>> 开始训练 Fold {fold_idx + 1} ...")
    device = config['device']

    # 1. 获取数据并进行维度转置 (N, 41, 4) -> (N, 4, 41)
    X_train = train_data['train_tokens'][fold_info['train_idx']]
    y_train = train_data['train_labels'][fold_info['train_idx']]
    X_val = train_data['train_tokens'][fold_info['val_idx']]
    y_val = train_data['train_labels'][fold_info['val_idx']]

    # 关键修正：转换形状以符合 Conv1d 要求
    X_train = torch.tensor(X_train).permute(0, 2, 1).float()
    X_val = torch.tensor(X_val).permute(0, 2, 1).float()
    y_train = torch.tensor(y_train).view(-1, 1).float()
    y_val = torch.tensor(y_val).view(-1, 1).float()

    # 构建 DataLoader
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=config['batch_size'], shuffle=False)

    # 2. 初始化模型与优化器
    model = TSm6ADL().to(device)
    # 论文指定使用 Nadam
    optimizer = optim.NAdam(model.parameters(), lr=config['lr'], weight_decay=config['l2_reg'])
    criterion = nn.BCELoss()

    best_loss = float('inf')
    patience_cnt = 0
    best_state = None

    for epoch in range(config['epochs']):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()

        # 验证
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                val_loss += criterion(model(x), y).item()

        avg_val_loss = val_loss / len(val_loader)

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            patience_cnt = 0
            best_state = model.state_dict()
        else:
            patience_cnt += 1
            if patience_cnt >= config['patience']:
                break

    # 恢复最佳权重
    model.load_state_dict(best_state)
    model.eval()
    probs, targets = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            probs.extend(model(x).cpu().numpy())
            targets.extend(y.numpy())

    metrics = calculate_metrics(targets, probs)
    print(f"  Fold {fold_idx + 1} Result: ACC={metrics[0]:.4f}, AUC={metrics[4]:.4f}")

    return metrics, model


if __name__ == "__main__":
    # 配置
    CONFIG = {
        'batch_size': 32,
        'epochs': 50,
        'patience': 10,
        'lr': 0.0021,
        'l2_reg': 0.001,
        'device': torch.device("cuda" if torch.cuda.is_available() else "cpu")
    }

    TRAIN_FASTA = "data/train/r_k_all.fa"
    TEST_FASTA = "data/test/r_k_Test.fa"

    try:
        # 1. 加载数据
        train_data, test_data, fold_indices = load_dataset(TRAIN_FASTA, TEST_FASTA, k=5)

        # 2. 5折交叉验证
        cv_metrics = []
        trained_models = []
        for i, fold_info in enumerate(fold_indices):
            met, model = train_fold(i, train_data, fold_info, CONFIG)
            cv_metrics.append(met)
            trained_models.append(model)

        total_params = sum(p.numel() for p in model.parameters())
        print(f"  Trained models: {total_params}")
        # 汇总展示 CV 结果
        means = np.mean(cv_metrics, axis=0)
        print("\n" + "=" * 50)
        print(" Training Set: 5-Fold Cross Validation Results")
        print("=" * 50)
        print(
            f" ACC: {means[0]:.4f} | Sn: {means[1]:.4f} | Sp: {means[2]:.4f} | MCC: {means[3]:.4f} | AUC: {means[4]:.4f}")

        # 3. 独立测试集评估
        print("\n>>> 开始独立测试集评估 (Ensemble 5 models)...")

        # 修正测试集形状 (N, 41, 4) -> (N, 4, 41)
        X_test = torch.tensor(test_data['test_tokens']).permute(0, 2, 1).float()
        y_test = torch.tensor(test_data['test_labels']).view(-1, 1).float()

        test_dataset = TensorDataset(X_test, y_test)
        test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False)

        ensemble_probs = np.zeros((len(y_test), 1))
        for model in trained_models:
            model.eval()
            fold_probs = []
            with torch.no_grad():
                for x, _ in test_loader:
                    x = x.to(CONFIG['device'])
                    fold_probs.extend(model(x).cpu().numpy())
            ensemble_probs += np.array(fold_probs)

        avg_probs = ensemble_probs / 5
        test_met = calculate_metrics(y_test.numpy(), avg_probs)

        print("\n" + "=" * 50)
        print(" Independent Test Set Results")
        print("=" * 50)
        print(
            f" ACC: {test_met[0]:.4f} | Sn: {test_met[1]:.4f} | Sp: {test_met[2]:.4f} | MCC: {test_met[3]:.4f} | AUC: {test_met[4]:.4f}")

    except Exception as e:
        import traceback

        traceback.print_exc()