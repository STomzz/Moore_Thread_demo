import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ==============================
# 定义 CNN 模型（带卷积层）
# ==============================
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        
        # 卷积层组 1
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)  # 卷积
        self.pool1 = nn.MaxPool2d(2, 2)                         # 池化
        
        # 卷积层组 2
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        # 全连接层
        self.fc1 = nn.Linear(32 * 8 * 8, 64)  # 32通道，8x8尺寸
        self.fc2 = nn.Linear(64, 10)         # 输出10分类

    def forward(self, x):
        # 卷积 + 激活 + 池化
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        
        # 展平
        x = x.view(-1, 32 * 8 * 8)
        
        # 全连接
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ==============================
# 初始化模型
# ==============================
model = SimpleCNN()
model.eval()  # 必须切换评估模式

# ==============================
# 构造输入（图像格式：batch=1, channel=3, height=32, width=32）
# ==============================
dummy_input = torch.randn(1, 3, 32, 32)
dummy_np = dummy_input.detach().numpy()

# 3. 保存为 .npz 文件（指定键名 input，C++ 用这个键读取）
np.savez("dummy_input.npz", input=dummy_np)
# ==============================
# 导出 ONNX
# ==============================
torch.onnx.export(
    model,
    dummy_input,
    "cnn_model.onnx",
    opset_version=11,
    do_constant_folding=True,
    input_names=["image_input"],
    output_names=["class_output"]
)

print("✅ CNN 模型导出成功！文件：cnn_model.onnx")