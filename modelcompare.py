import torch
import torch.nn as nn


############################################################
# 1. PatchGAN Discriminator (Pix2Pix / GAN baseline)
############################################################

class PatchGAN_Discriminator(nn.Module):

    def __init__(self, in_nc=1, ndf=64):
        super().__init__()

        def block(in_f, out_f, stride=2, norm=True):

            layers = [nn.Conv2d(in_f, out_f, 4, stride=stride, padding=1)]

            if norm:
                layers.append(nn.BatchNorm2d(out_f))

            layers.append(nn.LeakyReLU(0.2, inplace=True))

            return layers

        self.model = nn.Sequential(

            *block(in_nc * 2, ndf, norm=False),
            *block(ndf, ndf * 2),
            *block(ndf * 2, ndf * 4),
            *block(ndf * 4, ndf * 8, stride=1),

            nn.Conv2d(ndf * 8, 1, 4, padding=1)

        )

    def forward(self, img_A, img_B):

        x = torch.cat((img_A, img_B), 1)

        return self.model(x)


############################################################
# 2. Pix2Pix Generator (U-Net)
############################################################

class UNetDown(nn.Module):

    def __init__(self, in_c, out_c, normalize=True):

        super().__init__()

        layers = [nn.Conv2d(in_c, out_c, 4, 2, 1)]

        if normalize:
            layers.append(nn.BatchNorm2d(out_c))

        layers.append(nn.LeakyReLU(0.2))

        self.model = nn.Sequential(*layers)

    def forward(self, x):

        return self.model(x)


class UNetUp(nn.Module):

    def __init__(self, in_c, out_c, dropout=0):

        super().__init__()

        layers = [

            nn.ConvTranspose2d(in_c, out_c, 4, 2, 1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)

        ]

        if dropout:
            layers.append(nn.Dropout(dropout))

        self.model = nn.Sequential(*layers)

    def forward(self, x, skip):

        x = self.model(x)

        x = torch.cat((x, skip), 1)

        return x


class Pix2PixGenerator(nn.Module):

    def __init__(self, in_nc=1, out_nc=1):

        super().__init__()

        self.down1 = UNetDown(in_nc, 64, normalize=False)
        self.down2 = UNetDown(64, 128)
        self.down3 = UNetDown(128, 256)
        self.down4 = UNetDown(256, 512)

        self.up1 = UNetUp(512, 256)
        self.up2 = UNetUp(512, 128)
        self.up3 = UNetUp(256, 64)

        self.final = nn.Sequential(

            nn.ConvTranspose2d(128, out_nc, 4, 2, 1),
            nn.Tanh()

        )

    def forward(self, x):

        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)

        u1 = self.up1(d4, d3)
        u2 = self.up2(u1, d2)
        u3 = self.up3(u2, d1)

        return self.final(u3)


############################################################
# 3. DnCNN (CNN baseline)
############################################################

class DnCNN(nn.Module):

    def __init__(self, depth=17, channels=64):

        super().__init__()

        layers = []

        layers.append(nn.Conv2d(1, channels, 3, padding=1))
        layers.append(nn.ReLU(inplace=True))

        for _ in range(depth - 2):

            layers.append(nn.Conv2d(channels, channels, 3, padding=1))
            layers.append(nn.BatchNorm2d(channels))
            layers.append(nn.ReLU(inplace=True))

        layers.append(nn.Conv2d(channels, 1, 3, padding=1))

        self.net = nn.Sequential(*layers)

    def forward(self, x):

        noise = self.net(x)

        return x - noise


############################################################
# 4. MD-GAN Generator
############################################################

class MDGAN_Generator(nn.Module):

    def __init__(self, in_nc=1, nf=64):

        super().__init__()

        self.model = nn.Sequential(

            nn.Conv2d(in_nc, nf, 3, padding=1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(nf, nf, 3, padding=1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(nf, nf, 3, padding=1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(nf, nf, 3, padding=1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(nf, 1, 3, padding=1)

        )

    def forward(self, x):

        return torch.tanh(self.model(x) + x)


############################################################
# 5. MDR-GAN Generator (Your model)
############################################################

class CD_RB(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.conv_path = nn.Sequential(

            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(channels, channels, 3, padding=2, dilation=2),
            nn.LeakyReLU(0.2),

            nn.Conv2d(channels, channels, 3, padding=1)

        )

        self.dilated_path = nn.Sequential(

            nn.Conv2d(channels, channels, 3, padding=2, dilation=2),
            nn.LeakyReLU(0.2),

            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(channels, channels, 3, padding=2, dilation=2)

        )

        self.fusion = nn.Conv2d(channels * 2, channels, 1)

    def forward(self, x):

        c = self.conv_path(x) + x

        d = self.dilated_path(x) + x

        out = torch.cat([c, d], dim=1)

        return self.fusion(out)


class MDR_Generator(nn.Module):

    def __init__(self, in_nc=1, nf=64):

        super().__init__()

        self.extract = nn.Sequential(

            nn.Conv2d(in_nc, nf, 3, padding=1),
            nn.LeakyReLU(0.2)

        )

        self.rb1 = CD_RB(nf)
        self.rb2 = CD_RB(nf)
        self.rb3 = CD_RB(nf)

        self.fusion = nn.Conv2d(nf * 3, nf, 1)

        self.recon = nn.Conv2d(nf, 1, 1)

    def forward(self, x):

        feat = self.extract(x)

        r1 = self.rb1(feat)
        r2 = self.rb2(r1)
        r3 = self.rb3(r2)

        out = torch.cat([r1, r2, r3], dim=1)

        out = self.fusion(out)

        out = self.recon(out)

        return torch.tanh(out + x)