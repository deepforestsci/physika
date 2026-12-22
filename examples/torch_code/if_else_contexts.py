import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import compute_grad

# === Functions ===
def f(x):
    if x > 0:
        return (x * x)
    else:
        return (-x)

def clamp(x):
    if x > 1:
        y = 1
    else:
        y = x
    if y < (-1):
        y = (-1)
    return y

def classify(x):
    if x > 0.5:
        if x > 1.5:
            return 2
        else:
            return 1
    else:
        if x < (-0.5):
            return (-1)
        else:
            return 0

def compare_values(n, r):
    return torch.where(torch.as_tensor(n > r), n, r)

# === Classes ===
class PiecewiseNet(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = nn.Parameter(torch.as_tensor(threshold))
        self.learnable_params = list(self.parameters())

    def forward(self, x):
        this = self
        x = torch.as_tensor(x, device=DEVICE).float()
        if x > self.threshold:
            y = (x * x)
        else:
            y = (-x)
        return y

    def loss(self, pred, target):
        this = self
        pred = torch.as_tensor(pred, device=DEVICE).float()
        target = torch.as_tensor(target, device=DEVICE).float()
        return ((pred - target) ** 2)

# === Program ===
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor((-1.5), requires_grad=True)
print(f(a))
print(compute_grad(lambda _da: f(_da), a))
print(f(b))
print(compute_grad(lambda _db: f(_db), b))
print(clamp(3))
print(clamp(0.5))
print(clamp((-5)))
print(classify(2))
print(classify(0))
print(classify((-1)))
net = PiecewiseNet(0.0)
a = torch.tensor(2.0, requires_grad=True)
print(net(a))
print(compute_grad(lambda _da: net(_da), a))
b = torch.tensor((-1.5), requires_grad=True)
print(net(b))
print(compute_grad(lambda _db: net(_db), b))
x = 0.3
if x > 0.5:
    y = (3 * ((x - 0.75) ** 2))
else:
    y = ((x ** 2) + 2)
print(y)
n = 1
r = 2.0
print(compare_values(n, r))