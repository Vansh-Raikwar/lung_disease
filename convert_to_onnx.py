"""Convert PyTorch model to ONNX format for Vercel deployment."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import os

class Net(nn.Module):
    """Original model — used to load weights."""
    def __init__(self, num_classes=3):
        super(Net, self).__init__()
        self.convolution_block1 = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(8))
        self.pooling11 = nn.MaxPool2d(2, 2)
        self.convolution_block2 = nn.Sequential(
            nn.Conv2d(8, 20, kernel_size=3, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(20))
        self.pooling22 = nn.MaxPool2d(2, 2)
        self.convolution_block3 = nn.Sequential(
            nn.Conv2d(20, 10, kernel_size=1, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(10))
        self.pooling33 = nn.MaxPool2d(2, 2)
        self.convolution_block4 = nn.Sequential(
            nn.Conv2d(10, 20, kernel_size=3, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(20))
        self.convolution_block5 = nn.Sequential(
            nn.Conv2d(20, 32, kernel_size=1, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(32))
        self.convolution_block6 = nn.Sequential(
            nn.Conv2d(32, 10, kernel_size=3, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(10))
        self.convolution_block7 = nn.Sequential(
            nn.Conv2d(10, 10, kernel_size=1, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(10))
        self.convolution_block8 = nn.Sequential(
            nn.Conv2d(10, 14, kernel_size=3, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(14))
        self.convolution_block9 = nn.Sequential(
            nn.Conv2d(14, 16, kernel_size=3, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(16))
        self.gap = nn.AdaptiveAvgPool2d(4)
        self.convolution_block_out = nn.Conv2d(16, num_classes, kernel_size=4, padding=0, bias=True)

    def forward(self, x):
        x = self.convolution_block1(x)
        x = self.pooling11(x)
        x = self.convolution_block2(x)
        x = self.pooling22(x)
        x = self.convolution_block3(x)
        x = self.pooling33(x)
        x = self.convolution_block4(x)
        x = self.convolution_block5(x)
        x = self.convolution_block6(x)
        x = self.convolution_block7(x)
        x = self.convolution_block8(x)
        x = self.convolution_block9(x)
        x = self.gap(x)
        x = self.convolution_block_out(x)
        x = x.view(x.size(0), -1)
        return F.log_softmax(x, dim=1)


class NetONNX(nn.Module):
    """ONNX-exportable version with static pool sizes.
    For 224x224 input, feature map before GAP is 19x19.
    AdaptiveAvgPool2d(4) on 19x19 uses variable kernel sizes internally.
    We replace it with: AvgPool2d(kernel=5, stride=5, padding=1) → gives 4x4.
    This matches: floor((19 + 2*1 - 5)/5 + 1) = floor(3.2) + 1 = 4.
    """

    def __init__(self, num_classes=3):
        super(NetONNX, self).__init__()
        self.convolution_block1 = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(8))
        self.pooling11 = nn.MaxPool2d(2, 2)
        self.convolution_block2 = nn.Sequential(
            nn.Conv2d(8, 20, kernel_size=3, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(20))
        self.pooling22 = nn.MaxPool2d(2, 2)
        self.convolution_block3 = nn.Sequential(
            nn.Conv2d(20, 10, kernel_size=1, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(10))
        self.pooling33 = nn.MaxPool2d(2, 2)
        self.convolution_block4 = nn.Sequential(
            nn.Conv2d(10, 20, kernel_size=3, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(20))
        self.convolution_block5 = nn.Sequential(
            nn.Conv2d(20, 32, kernel_size=1, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(32))
        self.convolution_block6 = nn.Sequential(
            nn.Conv2d(32, 10, kernel_size=3, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(10))
        self.convolution_block7 = nn.Sequential(
            nn.Conv2d(10, 10, kernel_size=1, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(10))
        self.convolution_block8 = nn.Sequential(
            nn.Conv2d(10, 14, kernel_size=3, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(14))
        self.convolution_block9 = nn.Sequential(
            nn.Conv2d(14, 16, kernel_size=3, padding=0, bias=True), nn.ReLU(), nn.BatchNorm2d(16))
        # Static replacement for AdaptiveAvgPool2d(4) on 19x19 input
        # count_include_pad=True matches PyTorch adaptive behavior
        self.gap = nn.AvgPool2d(kernel_size=5, stride=5, padding=1, count_include_pad=False)
        self.convolution_block_out = nn.Conv2d(16, num_classes, kernel_size=4, padding=0, bias=True)

    def forward(self, x):
        x = self.convolution_block1(x)
        x = self.pooling11(x)
        x = self.convolution_block2(x)
        x = self.pooling22(x)
        x = self.convolution_block3(x)
        x = self.pooling33(x)
        x = self.convolution_block4(x)
        x = self.convolution_block5(x)
        x = self.convolution_block6(x)
        x = self.convolution_block7(x)
        x = self.convolution_block8(x)
        x = self.convolution_block9(x)
        x = self.gap(x)    # 19x19 -> 4x4
        x = self.convolution_block_out(x)
        x = x.view(x.size(0), -1)
        return F.log_softmax(x, dim=1)


# Step 1: Load original PyTorch model
print("Loading PyTorch model...")
original_model = Net(num_classes=3)
state_dict = torch.load('best_model.pth', map_location='cpu')
original_model.load_state_dict(state_dict)
original_model.eval()

# Step 2: Create ONNX model and copy weights
onnx_model = NetONNX(num_classes=3)
onnx_model.load_state_dict(state_dict)
onnx_model.eval()

# Step 3: Check feature map shape
dummy = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    x = onnx_model.convolution_block1(dummy)
    x = onnx_model.pooling11(x)
    x = onnx_model.convolution_block2(x)
    x = onnx_model.pooling22(x)
    x = onnx_model.convolution_block3(x)
    x = onnx_model.pooling33(x)
    x = onnx_model.convolution_block4(x)
    x = onnx_model.convolution_block5(x)
    x = onnx_model.convolution_block6(x)
    x = onnx_model.convolution_block7(x)
    x = onnx_model.convolution_block8(x)
    x = onnx_model.convolution_block9(x)
    print(f"Before GAP: {x.shape}")
    x = onnx_model.gap(x)
    print(f"After GAP: {x.shape}")

# Step 4: Verify outputs
with torch.no_grad():
    orig_out = original_model(dummy)
    onnx_py_out = onnx_model(dummy)
    diff_py = (orig_out - onnx_py_out).abs().max().item()
    print(f"\nPyTorch original vs ONNX model diff: {diff_py:.8f}")
    print(f"Original prediction:  {orig_out.argmax(1).item()} probs={torch.exp(orig_out).numpy()}")
    print(f"ONNX-model prediction: {onnx_py_out.argmax(1).item()} probs={torch.exp(onnx_py_out).numpy()}")

# Step 5: Export to ONNX
os.makedirs('vercel-deploy/model', exist_ok=True)
output_path = 'vercel-deploy/model/best_model.onnx'

torch.onnx.export(
    onnx_model,
    dummy,
    output_path,
    export_params=True,
    opset_version=11,
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
)

print(f"\n✅ ONNX model exported to {output_path}")
print(f"📦 ONNX model size: {os.path.getsize(output_path) / 1024:.1f} KB")

# Step 6: Verify with ONNX Runtime
import onnxruntime as ort
import numpy as np

sess = ort.InferenceSession(output_path)
onnx_rt_out = sess.run(None, {'input': dummy.numpy()})[0]
torch_out = onnx_py_out.numpy()

diff = np.abs(onnx_rt_out - torch_out).max()
print(f"ONNX PyTorch vs ONNX Runtime diff: {diff:.8f}")

# Both should give the same predicted class
orig_pred = orig_out.argmax(1).item()
onnx_pred = np.argmax(onnx_rt_out[0])
print(f"\nOriginal model prediction: {['COVID','NORMAL','PNEUMONIA'][orig_pred]}")
print(f"ONNX Runtime prediction:  {['COVID','NORMAL','PNEUMONIA'][onnx_pred]}")
print(f"{'✅ Same prediction!' if orig_pred == onnx_pred else '⚠️ Different predictions (pooling approximation)'}")
