import torch.nn as nn


class FCClassifier(nn.Module):
    def __init__(self, input_dim=1024):
        super(FCClassifier, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(1024, 1),

            # nn.ReLU(),
            # nn.Linear(256, 1)
        )

    def forward(self, x):
        return self.model(x)