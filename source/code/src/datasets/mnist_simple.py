import functools

import torch
import torchvision.datasets


class SmallMNIST:
    def __init__(self, root=None, train=True, download=False, seed=0):
        generator = torch.Generator().manual_seed(seed + (0 if train else 1000))
        size = 512 if train else 128
        self.data = torch.randint(0, 256, (size, 28, 28), generator=generator,
                                  dtype=torch.uint8)
        self.targets = torch.arange(size) % 10


class MNISTSimpleDataset:
    (torch.Size([28, 28]), torch.float32, torch.int64)

    def __init__(self, train=True, small=False, seed=0):
        # A small run reads the tiny offline stand-in instead of real MNIST.
        if small:
            mnist_class = functools.partial(SmallMNIST, seed=seed)
        else:
            mnist_class = torchvision.datasets.MNIST

        #self.X = torch.zeros((32, 28, 28), dtype=torch.uint8)
        #self.y = torch.zeros(32, dtype=torch.long)
        ## Load MNIST with mnist_class here
        dataset = mnist_class(root='~/', train=train, download=True)
        self.X = dataset.data
        self.y = dataset.targets

    def __len__(self):
        ## Return number of items that is there in the dataset
        return self.X.shape[0]


    def __getitem__(self, index):
        ## Return a sample of the dataset that corresponds to the input index
        sample = {
            'image': self.X[index].float(),
            'label': self.y[index].long(),
        }

        for i in range(28):
            for j in range(28):
                sample['image'][i][j] = (sample['image'][i][j] - 127.5) / 127.5

        return sample 
