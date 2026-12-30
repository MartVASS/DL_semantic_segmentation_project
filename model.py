import numpy as np
import torch
import torch.nn as nn
from torchvision import models

def get_upsampling_weight(in_channels, out_channels, kernel_size):
    """Crée un noyau 2D d'interpolation bilinéaire pour ConvTranspose2d."""
    factor = (kernel_size + 1) // 2
    if kernel_size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = np.ogrid[:kernel_size, :kernel_size]
    filt = (1 - abs(og[0] - center) / factor) * (1 - abs(og[1] - center) / factor)
    weight = np.zeros((in_channels, out_channels, kernel_size, kernel_size), dtype=np.float64)
    weight[range(in_channels), range(out_channels), :, :] = filt
    return torch.from_numpy(weight).float()


class FCNAlexNet(nn.Module):
    """Adaptation FCN-32s d'AlexNet (Long et al., 2015)."""
    def __init__(self, num_classes=21, pretrained=True):
        super().__init__()
        weights = models.AlexNet_Weights.DEFAULT if pretrained else None
        alexnet = models.alexnet(weights=weights)

        # 1. Extraction du backbone convolutionnel
        self.features = alexnet.features
        # Padding=100 sur la toute première conv pour préserver la taille spatiale (fidèle à l'article)
        self.features[0].padding = (100, 100)

        # 2. Remplacement des couches Linear (fc6, fc7, fc8) par des Conv2d
        # fc6: Linear(9216 -> 4096) => Conv2d(256, 4096, kernel_size=6)
        self.fc6 = nn.Conv2d(256, 4096, kernel_size=6)
        self.relu6 = nn.ReLU(inplace=True)
        self.drop6 = nn.Dropout2d()

        # fc7: Linear(4096 -> 4096) => Conv2d(4096, 4096, kernel_size=1)
        self.fc7 = nn.Conv2d(4096, 4096, kernel_size=1)
        self.relu7 = nn.ReLU(inplace=True)
        self.drop7 = nn.Dropout2d()

        # fc8 / score_fr: projette vers le nombre de classes du dataset (21, 40 ou 33)
        self.score_fr = nn.Conv2d(4096, num_classes, kernel_size=1)

        # 3. Upsampling x32 (déconvolution)
        self.upscore = nn.ConvTranspose2d(
            num_classes, num_classes, kernel_size=64, stride=32, bias=False
        )

        # 4. Initialisation des poids
        if pretrained:
            self._copy_fc_weights(alexnet)
        self._init_weights()

    def _copy_fc_weights(self, alexnet):
            """Copie les poids pré-entraînés des Linear fc6 et fc7 dans les Conv2d."""
            # Dans torchvision AlexNet: classifier[1] = fc6, classifier[4] = fc7
            fc6_orig = alexnet.classifier[1]
            fc7_orig = alexnet.classifier[4]

            self.fc6.weight.data.copy_(fc6_orig.weight.data.view(self.fc6.weight.size()))
            self.fc6.bias.data.copy_(fc6_orig.bias.data.view(self.fc6.bias.size()))

            self.fc7.weight.data.copy_(fc7_orig.weight.data.view(self.fc7.weight.size()))
            self.fc7.bias.data.copy_(fc7_orig.bias.data.view(self.fc7.bias.size()))

    def _init_weights(self):
            # score_fr à zéro (comme dans le code Caffe officiel des auteurs)
            nn.init.zeros_(self.score_fr.weight)
            nn.init.zeros_(self.score_fr.bias)

            # Upsampling initialisé en bilinéaire
            weight = get_upsampling_weight(
                self.upscore.in_channels, self.upscore.out_channels, self.upscore.kernel_size[0]
            )
            self.upscore.weight.data.copy_(weight)

    def forward(self, x):
            h_in, w_in = x.shape[2], x.shape[3]

            h = self.features(x)
            h = self.drop6(self.relu6(self.fc6(h)))
            h = self.drop7(self.relu7(self.fc7(h)))
            h = self.score_fr(h)
            h = self.upscore(h)

            # Crop centré pour revenir exactement à (h_in, w_in)
            offset_h = (h.shape[2] - h_in) // 2
            offset_w = (h.shape[3] - w_in) // 2
            h = h[:, :, offset_h : offset_h + h_in, offset_w : offset_w + w_in]

            return h

class FCNVGG16(nn.Module):
    """Adaptation FCN-32s de VGG-16 (Long et al., 2015)."""
    def __init__(self, num_classes=21, pretrained=True):
        super().__init__()
        weights = models.VGG16_Weights.DEFAULT if pretrained else None
        vgg16 = models.vgg16(weights=weights)

        # 1. Backbone convolutionnel (stride total = 32)
        self.features = vgg16.features
        # Padding=100 sur la toute première conv (fidèle à l'article)
        self.features[0].padding = (100, 100)

        # 2. Remplacement des couches Linear (fc6, fc7) par des Conv2d
        # fc6: Linear(512*7*7 -> 4096) => Conv2d(512, 4096, kernel_size=7)
        self.fc6 = nn.Conv2d(512, 4096, kernel_size=7)
        self.relu6 = nn.ReLU(inplace=True)
        self.drop6 = nn.Dropout2d()

        # fc7: Linear(4096 -> 4096) => Conv2d(4096, 4096, kernel_size=1)
        self.fc7 = nn.Conv2d(4096, 4096, kernel_size=1)
        self.relu7 = nn.ReLU(inplace=True)
        self.drop7 = nn.Dropout2d()

        # score_fr: projection vers les classes du dataset
        self.score_fr = nn.Conv2d(4096, num_classes, kernel_size=1)

        # 3. Upsampling x32 (déconvolution)
        self.upscore = nn.ConvTranspose2d(
            num_classes, num_classes, kernel_size=64, stride=32, bias=False
        )

        # 4. Initialisation des poids
        if pretrained:
            self._copy_fc_weights(vgg16)
        self._init_weights()

    def _copy_fc_weights(self, vgg16):
        """Copie les poids pré-entraînés de fc6 (classifier[0]) et fc7 (classifier[3])."""
        fc6_orig = vgg16.classifier[0]
        fc7_orig = vgg16.classifier[3]

        self.fc6.weight.data.copy_(fc6_orig.weight.data.view(self.fc6.weight.size()))
        self.fc6.bias.data.copy_(fc6_orig.bias.data.view(self.fc6.bias.size()))

        self.fc7.weight.data.copy_(fc7_orig.weight.data.view(self.fc7.weight.size()))
        self.fc7.bias.data.copy_(fc7_orig.bias.data.view(self.fc7.bias.size()))

    def _init_weights(self):
        # score_fr initialisé à 0
        nn.init.zeros_(self.score_fr.weight)
        nn.init.zeros_(self.score_fr.bias)

        # Upsampling initialisé en interpolation bilinéaire
        weight = get_upsampling_weight(
            self.upscore.in_channels, self.upscore.out_channels, self.upscore.kernel_size[0]
        )
        self.upscore.weight.data.copy_(weight)

    def forward(self, x):
        h_in, w_in = x.shape[2], x.shape[3]

        h = self.features(x)
        h = self.drop6(self.relu6(self.fc6(h)))
        h = self.drop7(self.relu7(self.fc7(h)))
        h = self.score_fr(h)
        h = self.upscore(h)

        # Crop centré pour revenir exactement à (h_in, w_in)
        offset_h = (h.shape[2] - h_in) // 2
        offset_w = (h.shape[3] - w_in) // 2
        h = h[:, :, offset_h : offset_h + h_in, offset_w : offset_w + w_in]

        return h

class FCNGoogLeNet(nn.Module):
    """Adaptation FCN-32s de GoogLeNet / Inception v1 (Long et al., 2015)."""
    def __init__(self, num_classes=21, pretrained=True):
        super().__init__()
        weights = models.GoogLeNet_Weights.DEFAULT if pretrained else None
        # aux_logits=False pour ne garder que la branche principale en FCN
        googlenet = models.googlenet(
            weights=weights,
            aux_logits=False,
            transform_input=False,
        )

        # 1. Backbone convolutionnel jusqu'à inception5b (stride total = 32, 1024 canaux)
        # On retire avgpool, dropout et fc (les 3 derniers modules de GoogLeNet)
        self.features = nn.Sequential(
            googlenet.conv1,
            googlenet.maxpool1,
            googlenet.conv2,
            googlenet.conv3,
            googlenet.maxpool2,
            googlenet.inception3a,
            googlenet.inception3b,
            googlenet.maxpool3,
            googlenet.inception4a,
            googlenet.inception4b,
            googlenet.inception4c,
            googlenet.inception4d,
            googlenet.inception4e,
            googlenet.maxpool4,
            googlenet.inception5a,
            googlenet.inception5b,
        )

        # 2. Tête de classification 1x1 (remplace le Linear 1024 -> num_classes)
        self.drop = nn.Dropout2d(p=0.5)
        self.score_fr = nn.Conv2d(1024, num_classes, kernel_size=1)

        # 3. Upsampling x32 (déconvolution)
        self.upscore = nn.ConvTranspose2d(
            num_classes, num_classes, kernel_size=64, stride=32, bias=False
        )

        self._init_weights()

    def _init_weights(self):
        # score_fr initialisée à 0 (comme dans l'article)
        nn.init.zeros_(self.score_fr.weight)
        nn.init.zeros_(self.score_fr.bias)

        # Upsampling initialisé en interpolation bilinéaire
        weight = get_upsampling_weight(
            self.upscore.in_channels,
            self.upscore.out_channels,
            self.upscore.kernel_size[0],
        )
        self.upscore.weight.data.copy_(weight)

    def forward(self, x):
        h_in, w_in = x.shape[2], x.shape[3]

        h = self.features(x)
        h = self.drop(h)
        h = self.score_fr(h)
        h = self.upscore(h)

        # Crop centré pour revenir exactement à (h_in, w_in)
        offset_h = (h.shape[2] - h_in) // 2
        offset_w = (h.shape[3] - w_in) // 2
        h = h[:, :, offset_h : offset_h + h_in, offset_w : offset_w + w_in]

        return h