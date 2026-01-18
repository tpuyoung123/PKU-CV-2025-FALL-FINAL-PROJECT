import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from datetime import datetime

from PIL import Image
import matplotlib.pyplot as plt

import torchvision.transforms as transforms
from VGG19 import VGG19_modified

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(device)
image_shape = (612, 612)
loader = transforms.Compose([transforms.Resize(image_shape), transforms.ToTensor()])


def img_loader(img_dir):
    img = Image.open(img_dir).convert("RGB")
    img = loader(img).unsqueeze(0)
    return img.to(device, torch.float)


style = Image.open("./img/starry_night.jpg")
content = Image.open("./img/Khalifa_Tower.jpg")
style_img = img_loader("./img/starry_night.jpg")
content_img = img_loader("./img/Khalifa_Tower.jpg")


unloader = transforms.ToPILImage()  # reconvert into PIL image


def imshow(tensor, title=None):
    image = tensor.cpu().clone()  # we clone the tensor to not do changes on it
    image = image.squeeze(0)  # remove the fake batch dimension
    image = unloader(image)
    plt.imshow(image)
    if title is not None:
        plt.title(title)
    plt.pause(0.001)  # pause a bit so that plots are updated
    return image


class ContentLoss(nn.Module):
    def __init__(self, target):
        super(ContentLoss, self).__init__()
        self.target = target.detach()

    def forward(self, input):
        self.loss = F.mse_loss(input, self.target)
        return input


def gram_matrix(input):
    a, b, c, d = input.size()  # a=batch size(=1)
    # b=number of feature maps
    # (c,d)=dimensions of a f. map (N=c*d)

    features = input.view(a * b, c * d)  # resize F_XL into \hat F_XL

    G = torch.mm(features, features.t())  # compute the gram product
    G = G.div(a * b * c * d)

    shift_x, shift_y = 1, 1

    orig = input[:, :, : c - shift_y, : d - shift_x]
    shift = input[:, :, shift_y:, shift_x:]

    new_c, new_d = orig.size(2), orig.size(3)

    f_orig = orig.reshape(a * b, new_c * new_d)
    f_shift = shift.reshape(a * b, new_c * new_d)

    G_shift = torch.mm(f_orig, f_shift.t())
    G_shift = G_shift.div(a * b * new_c * new_d)

    return G + 100 * G_shift


def smooth_mask(content_img):
    content_gray = content_img.mean(dim=1, keepdim=True)
    kernel = (
        torch.tensor([[0, 1, 0], [0, -2, 0], [0, 1, 0]], dtype=torch.float32)
        .reshape(1, 1, 3, 3)
        .to(device)
    )

    edge_map = torch.abs(F.conv2d(content_gray, kernel, padding=1))
    edge_map = (edge_map - edge_map.min()) / (edge_map.max() - edge_map.min() + 1e-8)

    smooth_mask = 1.0 - edge_map
    smooth_mask = torch.pow(smooth_mask, 2)
    return smooth_mask


class StyleLoss(nn.Module):
    def __init__(self, target_feature, mask=None):
        super(StyleLoss, self).__init__()
        self.mask = mask
        if self.mask is not None:
            target_feature = self.apply_mask(target_feature, self.mask)
        self.target = gram_matrix(target_feature).detach()

    def apply_mask(self, x, mask):
        mask_resized = F.interpolate(
            mask, size=(x.size(2), x.size(3)), mode="bilinear", align_corners=False
        )
        return x * mask_resized

    def forward(self, input):
        if self.mask is not None:
            input = self.apply_mask(input, self.mask)
        G = gram_matrix(input)
        self.loss = F.mse_loss(G, self.target)
        return input


class TVLoss(nn.Module):
    def __init__(self, weight=1e-5):
        super(TVLoss, self).__init__()
        self.weight = weight

    def forward(self, x):
        h_diff = torch.pow(x[:, :, :, :-1] - x[:, :, :, 1:], 2)
        v_diff = torch.pow(x[:, :, :-1, :] - x[:, :, 1:, :], 2)

        loss = torch.sum(torch.abs(h_diff)) + torch.sum(torch.abs(v_diff))

        return self.weight * loss


class LaplacianLoss(nn.Module):
    def __init__(self, weight, scales=3):
        super(LaplacianLoss, self).__init__()
        self.weight = weight
        self.scales = scales

        kernel = torch.tensor(
            [[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32
        ).reshape(1, 1, 3, 3)
        self.register_buffer("kernel", kernel.to(device))

    def forward(self, input, target):
        loss = 0
        input_gray = input.mean(dim=1, keepdim=True)
        target_gray = target.mean(dim=1, keepdim=True)

        for i in range(self.scales):
            input_lap = F.conv2d(input_gray, self.kernel, padding=1)
            target_lap = F.conv2d(target_gray, self.kernel, padding=1)

            loss += F.mse_loss(input_lap, target_lap) * (0.5**i)

            if i < self.scales - 1:
                input_gray = F.avg_pool2d(input_gray, kernel_size=2, stride=2)
                target_gray = F.avg_pool2d(target_gray, kernel_size=2, stride=2)
        return loss * self.weight


cnn = VGG19_modified().to(device).eval().model
cnn_normalization_mean = torch.tensor([0.485, 0.456, 0.406])
cnn_normalization_std = torch.tensor([0.229, 0.224, 0.225])


# create a module to normalize input image so we can easily put it in a
# ``nn.Sequential``
class Normalization(nn.Module):
    def __init__(self, mean, std):
        super(Normalization, self).__init__()
        # .view the mean and std to make them [C x 1 x 1] so that they can
        # directly work with image Tensor of shape [B x C x H x W].
        # B is batch size. C is number of channels. H is height and W is width.
        self.register_buffer(
            "mean", torch.as_tensor(mean).view(-1, 1, 1).detach().clone()
        )
        self.register_buffer(
            "std", torch.as_tensor(std).view(-1, 1, 1).detach().clone()
        )

    def forward(self, img):
        # normalize ``img``
        return (img - self.mean) / self.std


# desired depth layers to compute style/content losses :
content_layers_default = ["conv_4", "conv_10"]
style_layers_default = ["conv_1", "conv_2", "conv_3", "conv_4", "conv_5"]


def get_style_model_and_losses(
    cnn,
    normalization_mean,
    normalization_std,
    style_img,
    content_img,
    content_layers=content_layers_default,
    style_layers=style_layers_default,
    smooth_mask=None,
):
    normalization = Normalization(normalization_mean, normalization_std)

    content_losses = []
    style_losses = []

    model = nn.Sequential(normalization)

    i = 0
    for layer in cnn.children():
        if isinstance(layer, nn.Module) and layer.__class__.__name__ == "Normalization":
            continue

        if isinstance(layer, nn.ReflectionPad2d):
            model.add_module("pad_{}".format(i), layer)
            continue

        if isinstance(layer, nn.Conv2d):
            i += 1
            name = "conv_{}".format(i)
        elif isinstance(layer, nn.ReLU):
            name = "relu_{}".format(i)
            layer = nn.ReLU(inplace=False)

        elif isinstance(layer, nn.MaxPool2d) or isinstance(layer, nn.AvgPool2d):
            name = "pool_{}".format(i)

        elif isinstance(layer, nn.BatchNorm2d):
            name = "bn_{}".format(i)
        else:
            raise RuntimeError(
                "Unrecognized layer: {}".format(layer.__class__.__name__)
            )

        model.add_module(name, layer)

        if name in content_layers:
            target = model(content_img).detach()
            content_loss = ContentLoss(target)
            model.add_module("content_loss_{}".format(i), content_loss)
            content_losses.append(content_loss)

        if name in style_layers:
            target_feature = model(style_img).detach()
            style_loss = StyleLoss(target_feature, mask=smooth_mask)
            model.add_module("style_loss_{}".format(i), style_loss)
            style_losses.append(style_loss)

    for i in range(len(model) - 1, -1, -1):
        if isinstance(model[i], ContentLoss) or isinstance(model[i], StyleLoss):
            break

    model = model[: (i + 1)]

    return model, style_losses, content_losses


def get_input_optimizer(input_img):
    # this line to show that input is a parameter that requires a gradient
    optimizer = optim.LBFGS([input_img], lr=0.5, tolerance_grad=-1, tolerance_change=-1)
    return optimizer


def run_style_transfer(
    cnn,
    normalization_mean,
    normalization_std,
    content_img,
    style_img,
    input_img,
    num_steps=500,
    style_weight=1e6,
    content_weight=1,
    tv_weight=1e-5,
    lap_weight=1e2,
):
    """Run the style transfer."""
    print("Building the style transfer model..")
    mask = smooth_mask(content_img)
    model, style_losses, content_losses = get_style_model_and_losses(
        cnn,
        normalization_mean,
        normalization_std,
        style_img,
        content_img,
        content_layers=content_layers_default,
        style_layers=style_layers_default,
        smooth_mask=mask,
    )

    # We want to optimize the input and not the model parameters so we
    # update all the requires_grad fields accordingly
    input_img.requires_grad_(True)
    # We also put the model in evaluation mode, so that specific layers
    # such as dropout or batch normalization layers behave correctly.
    model.eval()
    model.requires_grad_(False)

    optimizer = get_input_optimizer(input_img)

    tv_loss_module = TVLoss(weight=tv_weight)
    lap_loss_module = LaplacianLoss(weight=lap_weight, scales=1)

    print("Optimizing..")
    run = [0]
    while run[0] <= num_steps:

        def closure():
            # correct the values of updated input image
            with torch.no_grad():
                input_img.clamp_(0, 1)

            optimizer.zero_grad()
            model(input_img)
            style_score = 0
            content_score = 0

            for sl in style_losses:
                style_score += sl.loss
            for cl in content_losses:
                content_score += cl.loss
            content_score /= len(content_losses)

            tv_score = tv_loss_module(input_img)
            lap_score = lap_loss_module(input_img, content_img)

            style_score *= style_weight
            content_score *= content_weight

            loss = style_score + content_score + tv_score + lap_score
            loss.backward()

            run[0] += 1
            if run[0] % 50 == 0:
                print("run {}:".format(run))
                print(
                    "Style Loss : {:4f} Content Loss: {:4f} TV Loss: {:4f} Laplacian Loss:{:4f}".format(
                        style_score.item(), content_score.item(), tv_score, lap_score
                    )
                )
                print()

            return style_score + content_score + tv_score + lap_score

        optimizer.step(closure)

    # a last correction...
    with torch.no_grad():
        input_img.clamp_(0, 1)

    return input_img


input_img = content_img.clone()
output = run_style_transfer(
    cnn,
    cnn_normalization_mean,
    cnn_normalization_std,
    content_img,
    style_img,
    input_img,
)


# low_res = (306, 306)
# high_res = (612, 612)


# def run_pyramid_transfer():
#     loader_low = transforms.Compose([transforms.Resize(low_res), transforms.ToTensor()])
#     content_low = loader_low(content).unsqueeze(0).to(device, torch.float)
#     style_low = loader_low(style).unsqueeze(0).to(device, torch.float)

#     input_low = content_low.clone() + torch.randn_like(content_low) * 0.05

#     output_low = run_style_transfer(
#         cnn,
#         cnn_normalization_mean,
#         cnn_normalization_std,
#         content_low,
#         style_low,
#         input_low,
#         num_steps=300,
#     )

#     content_high = content_img
#     style_high = style_img

#     input_high = F.interpolate(
#         output_low, size=high_res, mode="bilinear", align_corners=False
#     )
#     input_high = input_high.detach().clone()
#     input_high.requires_grad_(True)

#     output_final = run_style_transfer(
#         cnn,
#         cnn_normalization_mean,
#         cnn_normalization_std,
#         content_high,
#         style_high,
#         input_high,
#         num_steps=200,
#     )

#     return output_final


# output = run_pyramid_transfer()

# plt.figure()
# imshow(output, title="Output")
# plt.show()


plt.figure()
output_img = imshow(output, title="Output Image")
now = datetime.now()
time_str = now.strftime("%d%H%M")
output_img.save("output_modified" + time_str + ".png")
plt.ioff()


def showimg():
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(content)
    plt.title("content")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(style)
    plt.title("style")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(output_img)
    plt.title("output")
    plt.axis("off")

    plt.show()


showimg()
