应用基于STGCN（Spatial-Temporal Graph Convolutional Network）的时间序列预测任务

STGCN-Forecasting——时间序列预测

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/458b7247e29746e49450c6343e26cc0e.png)

关键词:STGCN
数据集:CSV格式
仿真语言:python + pytorch![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9f92323d03f549b5a7ac108129cc343a.png)
基于STGCN的时间序列预测任务，以下是详细的步骤和代码：

### 1. 环境配置

确保安装必要的库：

```bash
pip install torch numpy pandas scikit-learn tqdm pytorch-geometric
```

### 2. 数据准备

假设你的数据结构如下：

```
data/
    ├── train.csv
    ├── val.csv
    └── test.csv
```

每个CSV文件包含时间序列数据，例如：

```csv
timestamp, node1, node2, node3, ...
0, 1.2, 2.3, 3.4, ...
1, 2.3, 3.4, 4.5, ...
...
```

### 3. 文件结构

创建以下文件：

- `args.py`: 参数配置文件。
- `get_data.py`: 数据加载和预处理。
- `main.py`: 主训练脚本。
- `models.py`: 模型定义。
- `pytorchtools.py`: PyTorch工具函数。
- `util.py`: 其他辅助函数。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/75796230b4ce43a792c59c4ca7251fe7.png)

### 4. 实现代码

#### 4.1 `args.py`

```python
import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/', help='data path')
    parser.add_argument('--model', type=str, default='stgcn', help='model name')
    parser.add_argument('--epochs', type=int, default=100, help='number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=64, help='batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    print(args)
```

#### 4.2 `get_data.py`

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

class TimeSeriesDataset(Dataset):
    def __init__(self, data, seq_len, pred_step_size, step_size):
        self.data = data
        self.seq_len = seq_len
        self.pred_step_size = pred_step_size
        self.step_size = step_size
        self.processed_data = self._process_data()

    def _process_data(self):
        dataset = self.data.tolist()
        seq = []
        edge_indices = []
        features = []
        targets = []
        edge_weights = []
        batches = []
        ind = 0
        for i in tqdm(range(0, len(dataset) - self.seq_len - self.pred_step_size, self.step_size)):
            train_seq = []
            for j in range(i, i + self.seq_len):
                x = []
                for c in range(len(dataset[0])):
                    x.append(dataset[j][c])
                train_seq.append(x)
            # 下几个时刻的所有变量
            train_labels = []
            for j in range(len(dataset[0])):
                train_label = []
                for k in range(i + self.seq_len, i + self.seq_len + self.pred_step_size):
                    train_label.append(dataset[k][j])
                train_labels.append(train_label)

            train_seq = torch.FloatTensor(train_seq)
            train_labels = torch.FloatTensor(train_labels)
            seq.append((train_seq, train_labels))
        return seq

    def __len__(self):
        return len(self.processed_data)

    def __getitem__(self, idx):
        return self.processed_data[idx]

def load_data(data_path):
    data = pd.read_csv(data_path)
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data.iloc[:, 1:])
    return data_scaled

def get_data_loader(data_path, batch_size, seq_len, pred_step_size, step_size):
    data = load_data(data_path)
    dataset = TimeSeriesDataset(data, seq_len, pred_step_size, step_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)

if __name__ == '__main__':
    X_train, y_train = get_data_loader('data/train.csv', 64, 24, 1, 1)
    X_val, y_val = get_data_loader('data/val.csv', 64, 24, 1, 1)
    X_test, y_test = get_data_loader('data/test.csv', 64, 24, 1, 1)
    print(X_train.dataset[0][0].shape, X_train.dataset[0][1].shape)
```

#### 4.3 `models.py`

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class STGCN(nn.Module):
    def __init__(self, in_channels, out_channels, K):
        super(STGCN, self).__init__()
        self.conv = GCNConv(in_channels, out_channels)
    
    def forward(self, x, edge_index):
        x = self.conv(x, edge_index)
        x = F.relu(x)
        return x

class STGCNModel(nn.Module):
    def __init__(self, in_channels, out_channels, K, num_nodes):
        super(STGCNModel, self).__init__()
        self.stgcn = STGCN(in_channels, out_channels, K)
        self.fc = nn.Linear(out_channels * num_nodes, num_nodes)
    
    def forward(self, x, edge_index):
        x = self.stgcn(x, edge_index)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

if __name__ == '__main__':
    model = STGCNModel(in_channels=1, out_channels=64, K=3, num_nodes=20)
    print(model)
```

#### 4.4 `main.py`

```python
import torch
import torch.optim as optim
from models import STGCNModel
from get_data import get_data_loader

def train_model(model, train_loader, val_loader, epochs, lr, device):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(epochs):
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data, None)  # Assuming no edge index for simplicity
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
        
        model.eval()
        with torch.no_grad():
            val_loss = 0
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data, None)
                val_loss += criterion(output, target).item()
            val_loss /= len(val_loader)
        
        print(f'Epoch {epoch+1}/{epochs}, Train Loss: {loss.item()}, Val Loss: {val_loss}')

if __name__ == '__main__':
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_loader = get_data_loader(args.data + 'train.csv', args.batch_size, 24, 1, 1)
    val_loader = get_data_loader(args.data + 'val.csv', args.batch_size, 24, 1, 1)
    
    model = STGCNModel(in_channels=1, out_channels=64, K=3, num_nodes=train_loader.dataset[0][0].shape[1]).to(device)
    train_model(model, train_loader, val_loader, args.epochs, args.lr, device)
```

#### 4.5 `pytorchtools.py`

```python
# This file can contain utility functions for PyTorch operations
```

#### 4.6 `util.py`

```python
# This file can contain utility functions for general operations
```

### 5. 运行代码

确保所有文件都在同一目录下，然后运行`main.py`：

```bash
python main.py
```

### 6. 进一步优化

- **数据增强**：可以通过添加噪声、随机裁剪等方式增强数据。
- **超参数调整**：实验不同的学习率、批次大小、训练周期数等，找到最适合您数据集的配置。
- **模型架构调整**：尝试不同的STGCN层、节点数量等。
- **评估指标**：除了MSE损失外，还可以考虑其他评估指标如MAE、RMSE等。

应用基于STGCN的时间序列预测任务。
