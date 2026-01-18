import torch
import torch.nn as nn
from torchvision.models import vgg19, VGG19_Weights


class Normalization(nn.Module):
    def __init__(self, mean, std):
        super(Normalization, self).__init__()
        self.mean = torch.tensor(mean).view(-1, 1, 1)
        self.std = torch.tensor(std).view(-1, 1, 1)

    def forward(self, img):
        return (img - self.mean) / self.std


class VGG19_modified(nn.Module):
    def __init__(self):
        super(VGG19_modified, self).__init__()
        vgg19_features = vgg19(weights=VGG19_Weights.DEFAULT).features
        self.content_layers = ["conv_4", "conv_10"]
        self.style_layers = ["conv_1", "conv_2", "conv_3", "conv_4", "conv_5"]

        self.model = nn.Sequential()

        normalization = Normalization([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        self.model.add_module("normalization", normalization)

        i = 0
        for layer in vgg19_features:
            if isinstance(layer, nn.Conv2d):
                i += 1
                name = "conv_{}".format(i)

                padding_layer = nn.ReflectionPad2d(layer.padding[0])
                self.model.add_module("pad_{}".format(i), padding_layer)

                layer.padding = (0, 0)
                self.model.add_module(name, layer)

            elif isinstance(layer, nn.ReLU):
                name = "relu_{}".format(i)
                layer.inplace = False
                self.model.add_module(name, layer)

            elif isinstance(layer, nn.MaxPool2d):
                name = "pool_{}".format(i)
                layer = nn.AvgPool2d(
                    kernel_size=layer.kernel_size,
                    stride=layer.stride,
                    padding=layer.padding,
                )
                self.model.add_module(name, layer)
        for param in self.model.parameters():
            param.requires_grad = False

    def forward(self, x):
        content_features = []
        style_features = []

        for name, layer in self.model.named_children():
            x = layer(x)

            if name in self.content_layers:
                content_features.append(x)

            if name in self.style_layers:
                style_features.append(x)

        return content_features, style_features
