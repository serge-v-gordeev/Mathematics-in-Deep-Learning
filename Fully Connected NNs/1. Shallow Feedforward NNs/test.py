import source
import unittests
import random
import matplotlib.pyplot as plt

src = source.code.src
src.utils.seed.seed_all(0)
MNIST_train = src.datasets.mnist_simple.MNISTSimpleDataset(train=True, small=True, seed=0)
train_sample = MNIST_train[7]
plt.imshow(train_sample['image'])
plt.show()
print(train_sample['label'])