# ResNet Pure Python

> The most atomic way to train a ResNet on CIFAR in pure, dependency-free Python. @karpathy-style but make it ResNet

```python
import os
import math
import random
import pickle
import urllib.request
import tarfile

import sys

sys.setrecursionlimit(10**6)

random.seed(42)

# -----------------------------------------------------------------------------
# 1. Autograd Engine (unchanged semantics, extended ops)
# -----------------------------------------------------------------------------

class Value:
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data, children=(), local_grads=()):
        self.data = float(data)
        self.grad = 0.0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1.0, 1.0))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, other):
        return Value(self.data ** other, (self,), (other * self.data ** (other - 1),))

    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * (other ** -1)

    def relu(self):
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    def exp(self):
        return Value(math.exp(self.data), (self,), (math.exp(self.data),))

    def log(self):
        return Value(math.log(self.data), (self,), (1.0 / self.data,))

    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1.0
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad

# -----------------------------------------------------------------------------
# 2. Tensor Primitives (4D tensors as nested lists: [B][C][H][W] of Value)
# -----------------------------------------------------------------------------

def randn(*shape, std=0.01):
    """Initialize a tensor of Values with Gaussian initialization"""
    if len(shape) == 1:
        return [Value(random.gauss(0, std)) for _ in range(shape[0])]
    return [randn(*shape[1:], std=std) for _ in range(shape[0])]

def zeros(*shape):
    if len(shape) == 1:
        return [Value(0.0) for _ in range(shape[0])]
    return [zeros(*shape[1:]) for _ in range(shape[0])]

# 2D Convolution: x[C][H][W], w[C_out][C_in][K][K] -> out[C_out][H_out][W_out]
def conv2d(x, w, stride=1, padding=0):
    if padding > 0:
        # Pad H and W dimensions
        C, H, W = len(x), len(x[0]), len(x[0][0])
        padded = [[ [Value(0.0) for _ in range(W + 2*padding)] for _ in range(H + 2*padding) ] for _ in range(C)]
        for c in range(C):
            for h in range(H):
                for w_idx in range(W):
                    padded[c][h+padding][w_idx+padding] = x[c][h][w_idx]
        x = padded

    C_in, H, W = len(x), len(x[0]), len(x[0][0])
    C_out, _, K, _ = len(w), len(w[0]), len(w[0][0]), len(w[0][0][0])
    H_out = (H - K) // stride + 1
    W_out = (W - K) // stride + 1

    out = [[[None for _ in range(W_out)] for _ in range(H_out)] for _ in range(C_out)]

    for co in range(C_out):
        for h in range(H_out):
            for wo in range(W_out):
                acc = Value(0.0)
                for ci in range(C_in):
                    for kh in range(K):
                        for kw in range(K):
                            val = x[ci][h*stride + kh][wo*stride + kw]
                            weight = w[co][ci][kh][kw]
                            acc = acc + val * weight
                out[co][h][wo] = acc
    return out

# BatchNorm2D: x[C][H][W], gamma[C], beta[C] -> x_norm[C][H][W]
def batch_norm2d(x, gamma, beta, eps=1e-5):
    C, H, W = len(x), len(x[0]), len(x[0][0])
    out = [[ [None for _ in range(W)] for _ in range(H)] for _ in range(C)]

    for c in range(C):
        # Compute mean
        mean = Value(0.0)
        for h in range(H):
            for w in range(W):
                mean = mean + x[c][h][w]
        mean = mean * (1.0 / (H * W))

        # Compute var
        var = Value(0.0)
        for h in range(H):
            for w in range(W):
                diff = x[c][h][w] - mean
                var = var + diff * diff
        var = var * (1.0 / (H * W))

        # Normalize, scale, shift
        std = (var + eps) ** 0.5
        for h in range(H):
            for w in range(W):
                norm = (x[c][h][w] - mean) / std
                out[c][h][w] = norm * gamma[c] + beta[c]
    return out

def relu_tensor(x):
    """Apply ReLU to every element in tensor x[C][H][W]"""
    C, H, W = len(x), len(x[0]), len(x[0][0])
    return [[[x[c][h][w].relu() for w in range(W)] for h in range(H)] for c in range(C)]

def add_tensors(a, b):
    """Element-wise addition for tensors of same shape"""
    C = len(a)
    return [[[a[c][h][w] + b[c][h][w] for w in range(len(a[0][0]))]
             for h in range(len(a[0]))] for c in range(C)]

def global_avg_pool(x):
    """Global Average Pool: [C][H][W] -> [C]"""
    C, H, W = len(x), len(x[0]), len(x[0][0])
    out = []
    for c in range(C):
        s = Value(0.0)
        for h in range(H):
            for w in range(W):
                s = s + x[c][h][w]
        out.append(s * (1.0 / (H * W)))
    return out

def linear(x, w, b):
    """x: [in_features], w: [out][in], b: [out] -> [out]"""
    return [sum(w[i][j] * x[j] for j in range(len(x))) + b[i] for i in range(len(w))]

# -----------------------------------------------------------------------------
# 3. ResNet Architecture (ResNet for CIFAR-10)
# -----------------------------------------------------------------------------

class BasicBlock:
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1):
        self.stride = stride
        self.in_ch = in_ch
        self.out_ch = out_ch

        # Main path: conv3x3 -> bn -> relu -> conv3x3 -> bn
        self.w1 = randn(out_ch, in_ch, 3, 3, std=math.sqrt(2.0 / (3*3*in_ch)))  # He init
        self.gamma1 = randn(out_ch, std=1.0)
        self.beta1 = randn(out_ch, std=0.0)

        self.w2 = randn(out_ch, out_ch, 3, 3, std=math.sqrt(2.0 / (3*3*out_ch)))
        self.gamma2 = randn(out_ch, std=1.0)
        self.beta2 = randn(out_ch, std=0.0)

        # Shortcut connection
        self.use_proj = (stride != 1 or in_ch != out_ch)
        if self.use_proj:
            self.w_proj = randn(out_ch, in_ch, 1, 1, std=math.sqrt(2.0 / in_ch))
            self.gamma_proj = randn(out_ch, std=1.0)
            self.beta_proj = randn(out_ch, std=0.0)

    def __call__(self, x):
        # Main path
        out = conv2d(x, self.w1, stride=self.stride, padding=1)
        out = batch_norm2d(out, self.gamma1, self.beta1)
        out = relu_tensor(out)

        out = conv2d(out, self.w2, stride=1, padding=1)
        out = batch_norm2d(out, self.gamma2, self.beta2)

        # Shortcut
        if self.use_proj:
            shortcut = conv2d(x, self.w_proj, stride=self.stride)
            shortcut = batch_norm2d(shortcut, self.gamma_proj, self.beta_proj)
        else:
            shortcut = x

        # Add and ReLU
        out = add_tensors(out, shortcut)
        out = relu_tensor(out)
        return out

class ResNetCIFAR:
    def __init__(self, num_classes=10):
        # CIFAR-10: 3x32x32
        # Initial conv: 3->8, 3x3, stride 1 (no maxpool for CIFAR)
        self.conv1_w = randn(8, 3, 3, 3, std=0.1)
        self.bn1_gamma = randn(8)
        self.bn1_beta = randn(8)

        # ResNet layers: [8, 16] with strides [1, 2]
        self.layer1 = self._make_layer(8, 8, 2, stride=1)
        self.layer2 = self._make_layer(8, 16, 2, stride=2)

        # Classifier: 16 -> num_classes
        self.fc_w = randn(num_classes, 16, std=0.01)
        self.fc_b = randn(num_classes, std=0.0)

        # Collect all parameters
        self.params = []
        self._collect_params()

    def _make_layer(self, in_ch, out_ch, num_blocks, stride):
        layers = [BasicBlock(in_ch, out_ch, stride)]
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_ch, out_ch, 1))
        return layers

    def _collect_params(self):
        def add_tensor(t):
            if isinstance(t, Value):
                self.params.append(t)
            elif isinstance(t, list):
                for item in t:
                    add_tensor(item)

        for attr in [self.conv1_w, self.bn1_gamma, self.bn1_beta, self.fc_w, self.fc_b]:
            add_tensor(attr)

        for layer in [self.layer1, self.layer2]:
            for block in layer:
                for attr in [block.w1, block.gamma1, block.beta1, block.w2, block.gamma2, block.beta2]:
                    add_tensor(attr)
                if block.use_proj:
                    for attr in [block.w_proj, block.gamma_proj, block.beta_proj]:
                        add_tensor(attr)

    def forward(self, x):
        # x: [3][32][32]
        x = conv2d(x, self.conv1_w, stride=1, padding=1)
        x = batch_norm2d(x, self.bn1_gamma, self.bn1_beta)
        x = relu_tensor(x)

        for block in self.layer1: x = block(x)
        for block in self.layer2: x = block(x)

        x = global_avg_pool(x)  # [16]
        logits = linear(x, self.fc_w, self.fc_b)  # [10]
        return logits

# -----------------------------------------------------------------------------
# 4. CIFAR-10 Data Loading (no torch.utils.data)
# -----------------------------------------------------------------------------

def download_cifar10():
    url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    filepath = "cifar-10-python.tar.gz"
    if not os.path.exists(filepath):
        print("Downloading CIFAR-10...")
        urllib.request.urlretrieve(url, filepath)
    if not os.path.exists("cifar-10-batches-py"):
        print("Extracting...")
        with tarfile.open(filepath, 'r:gz') as tar:
            tar.extractall()

def load_cifar10():
    download_cifar10()

    def unpickle(file):
        with open(file, 'rb') as fo:
            return pickle.load(fo, encoding='bytes')

    # Load training data (5 batches)
    train_images = []
    train_labels = []
    for i in range(1, 6):
        batch = unpickle(f"cifar-10-batches-py/data_batch_{i}")
        train_images.append(batch[b'data'])
        train_labels.extend(batch[b'labels'])

    train_images = [img for batch in train_images for img in batch]  # 50000 x 3072
    train_labels = train_labels

    # Load test data
    test_batch = unpickle("cifar-10-batches-py/test_batch")
    test_images = test_batch[b'data']
    test_labels = test_batch[b'labels']

    return train_images, train_labels, test_images, test_labels

def preprocess_image(img):
    """Convert 3072 flat bytes to [3][32][32] of Values, normalized"""
    img = [float(x) / 255.0 for x in img]
    # Convert to CHW format
    r = img[0:1024]
    g = img[1024:2048]
    b = img[2048:3072]

    # Normalize with CIFAR stats (approximate)
    mean = [0.4914, 0.4822, 0.4465]
    std = [0.2470, 0.2435, 0.2616]

    channels = []
    for i, (c, m, s) in enumerate(zip([r, g, b], mean, std)):
        channel = [[Value((c[h*32 + w] - m) / s) for w in range(32)] for h in range(32)]
        channels.append(channel)
    return channels

# -----------------------------------------------------------------------------
# 5. Training Loop (SGD with momentum, batched via accumulation)
# -----------------------------------------------------------------------------

def cross_entropy_loss(logits, target):
    """Numerically stable cross-entropy loss"""
    max_logit = max(v.data for v in logits)

    # Compute exp(logits - max) for numerical stability
    shifted = [v - max_logit for v in logits]
    exp_shifted = [v.exp() for v in shifted]

    # Sum of exponentials (keep as Value for gradient flow)
    sum_exp = sum(exp_shifted)

    # Loss = -log(softmax(target))
    #      = -log(exp(shifted_target) / sum_exp)
    #      = log(sum_exp) - shifted_target
    return sum_exp.log() - shifted[target]

def softmax(logits):
    max_logit = max(v.data for v in logits)
    exps = [(v - max_logit).exp() for v in logits]
    total = sum(e.data for e in exps)
    return [e / total for e in exps]

# Hyperparameters
batch_size = 4  # Small due to memory constraints of scalar autograd
learning_rate = 0.1
momentum = 0.9
weight_decay = 5e-4
epochs = 5  # Quick demo (real training needs 100+)

# Load data
print("Loading CIFAR-10...")
train_imgs, train_labels, test_imgs, test_labels = load_cifar10()

# Initialize model
print("Initializing ResNet")
model = ResNetCIFAR(num_classes=10)
print(f"Total parameters: {len(model.params)}")

# SGD with momentum buffers
velocity = [0.0 for _ in model.params]

# Training
print(f"Training for {epochs} epochs...")
for epoch in range(epochs):
    # Shuffle training data
    indices = list(range(len(train_imgs)))
    random.shuffle(indices)

    total_loss = 0.0
    correct = 0
    total = 0

    for i, idx in enumerate(indices[:500]):  # Limit to 500 iterations for demo
        # Forward
        x = preprocess_image(train_imgs[idx])
        logits = model.forward(x)
        loss = cross_entropy_loss(logits, train_labels[idx])

        # Backward
        loss.backward()

        # Accumulate metrics
        total_loss += loss.data
        probs = softmax(logits)
        pred = max(range(10), key=lambda k: probs[k].data)
        if pred == train_labels[idx]:
            correct += 1
        total += 1

        # Update every batch_size steps (gradient accumulation)
        if (i + 1) % batch_size == 0:
            # SGD with momentum and weight decay
            for j, p in enumerate(model.params):
                if p.grad != 0:
                    g = p.grad + weight_decay * p.data
                    velocity[j] = momentum * velocity[j] + g
                    p.data -= learning_rate * velocity[j]
                    p.grad = 0

            print(f"Epoch {epoch+1} | Iter {i+1} | Loss: {total_loss/total:.4f} | Acc: {correct/total:.2%}")
            total_loss = 0.0
            correct = 0
            total = 0

    # Learning rate decay
    learning_rate *= 0.1

# Inference demo
print("\n--- Inference Demo ---")
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
for i in range(5):
    x = preprocess_image(test_imgs[i])
    logits = model.forward(x)
    probs = softmax(logits)
    pred = max(range(10), key=lambda k: probs[k].data)
    print(f"Image {i}: Predicted '{class_names[pred]}', True '{class_names[test_labels[i]]}'")
```
