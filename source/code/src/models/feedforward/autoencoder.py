import torch

class Autoencoder(torch.nn.Module):
    def __init__(
            self,
            channels,
            activation=torch.nn.ReLU):
        super().__init__()

        ## YOUR CODE HERE
        def layers(channels_):
            result = [
                torch.nn.Sequential(
                    torch.nn.Linear(channels_[i], channels_[i + 1]),
                    activation()
                ) for i in range(len(channels_) - 2)
            ]
            result.append(torch.nn.Linear(channels_[-2], channels_[-1]))
            return result

        self.encoder = torch.nn.Sequential(*layers(channels))
        channels.reverse()
        self.decoder = torch.nn.Sequential(*layers(channels))

    def __forward_kernel(self, signal):
        input_shape = signal.shape
        ## YOUR CODE HERE
        signal = signal.reshape(input_shape[0], 784)
        res = self.decoder(self.encoder(signal))
        res = res.reshape(input_shape)
        return res

    def forward(self, batch):
        ## YOUR CODE HERE
        signal = batch['data']['image']
        signal = self.__forward_kernel(signal)
        batch['signals'] = {'reconstruction' : signal}
        return batch
