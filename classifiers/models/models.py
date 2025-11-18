import torch.nn as nn

class TFIDFClassifier(nn.Module):
    def __init__(self, input_size, num_classes):
        super(TFIDFClassifier, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_size,64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64,32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32,num_classes)
        )
    
    def forward(self,x):
        return self.classifier(x)