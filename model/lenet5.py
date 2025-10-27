import torch
import torch.nn as nn

class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        # Convolutional layers
        self.C1 = nn.Conv2d(1, 6, kernel_size=5, stride=1)
        self.S2 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.C3 = nn.Conv2d(6, 16, kernel_size=5, stride=1)
        self.S4 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.C5 = nn.Conv2d(16, 120, kernel_size=5, stride=1)

        # Fully connected layers
        self.F6 = nn.Linear(120, 84)
        self.F7 = nn.Linear(84, 10)

        # Original LeNet-5 activation
        self.activation = torch.tanh

    def forward(self, x):
        x = self.S2(self.activation(self.C1(x)))
        x = self.S4(self.activation(self.C3(x)))
        x = self.activation(self.C5(x))
        x = x.view(x.size(0), -1)
        x = self.activation(self.F6(x))
        x = self.F7(x)
        return x
