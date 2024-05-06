import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
from torch.optim import lr_scheduler
import copy
from torchvision.models import resnet18, ResNet18_Weights


class TransferLearning:
    print("hello")

    def __init__ (self, data_dir = './data/spec_train', batch_size=4, lr=0.001, num_epochs =10, num_workers=0):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.lr = lr
        self.num_epochs = num_epochs
        self.num_workers = num_workers

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        try:
            # Test a simple operation to check if CUDA memory is sufficient
            test_tensor = torch.rand(1, 1, 1).to(self.device)
        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                print("CUDA out of memory: Switching to CPU")
                self.device = torch.device("cpu")
        
        self.dataset, self.dataload = self.data_prepare()
        self.model, self.criterion = self.trained_model()
        self.optimizer = optim.SGD(filter(lambda p: p.requires_grad, self.model.parameters()), lr=self.lr, momentum=0.9)
        self.scheduler = lr_scheduler.StepLR(self.optimizer, step_size=7, gamma=0.1)

        

    # Data preparation by applying specific transformation, loading dataset and splitting into train and validation
    def data_prepare(self):
        data_transforms = transforms.Compose ([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224,0.225])
        ])
        # Loading dataset
        dataset = datasets.ImageFolder(self.data_dir, transform=data_transforms)

        # Spliiting datasets into train and validation 
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

        # Loading the data for training and validation purpose
        data_load = {
            'train': DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers),
            'val': DataLoader(val_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)
        }
        return dataset, data_load
    
    # Loading a pre-trained ResNet Model
    def trained_model(self):
        model_ft = resnet18(weights=ResNet18_Weights.DEFAULT)
        num_ftrs = model_ft.fc.in_features
        model_ft.fc = nn.Linear(num_ftrs, len(self.dataset.classes))
        model_ft = model_ft.to(self.device)

        # freezing all layers expect the final fully connected one
        for param in model_ft.parameters():
            param.requires_grad = False
        for param in model_ft.layer4.parameters():
            param.requires_grad = True

        criterion = nn.CrossEntropyLoss()
        return model_ft, criterion

    # Training the model by iterating using epochs for training and validating phase, computing loss and accuracy and finding best accuracy
    def train_model(self):
        best_model_wts = copy.deepcopy(self.model.state_dict())
        best_acc = 0.0

        for epoch in range(self.num_epochs):
            print(f'Epoch {epoch} / {self.num_epochs -1}')
            print('-' * 10)

            for phase in ['train', 'val']:
                if phase == 'train':
                    self.model.train()
                else:
                    self.model.eval()
                
                running_loss =0.0
                running_corrects = 0

                for inputs, labels in self.dataload[phase]:
                    inputs = inputs.to(self.device)
                    labels = labels.to(self.device)

                    self.optimizer.zero_grad()

                    with torch.set_grad_enabled(phase == 'train'):
                        outputs = self.model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = self.criterion(outputs, labels)

                        if phase == 'train':
                            loss.backward()
                            self.optimizer.step()

                    running_loss +=loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data)

                if phase == 'train':
                    self.scheduler.step()
                
                epoch_loss = running_loss / len(self.dataload[phase].dataset)
                epoch_acc = running_corrects / len(self.dataload[phase].dataset)

                print(f'{phase} Loss : {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

                if phase == 'val' and epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(self.model.state_dict())

            print()

        print(f'Best val Accuracy: {best_acc:4f}')
        self.model.load_state_dict(best_model_wts)

if __name__ == '__main__':
    t1 = TransferLearning()
    t1.train_model()