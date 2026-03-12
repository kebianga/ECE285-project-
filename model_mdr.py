import torch
import torch.nn as nn

# --- 基础组件：CD-RB (Convolution and Dilated Conv Res-Block) ---
# 对应论文 Fig 3
class CD_RB(nn.Module):
    def __init__(self, channels):
        super(CD_RB, self).__init__()
        
        # 路径1：卷积残差块 (Conv Res-block)
        self.conv_path = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2), # 论文提到中间夹空洞卷积
            nn.BatchNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels)
        )
        
        # 路径2：空洞卷积残差块 (Dilated Conv Res-block)
        self.dilated_path = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2),
            nn.BatchNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1), # 论文提到中间夹普通卷积
            nn.BatchNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2),
            nn.BatchNorm2d(channels)
        )
        
        self.fusion_1x1 = nn.Conv2d(channels * 2, channels, 1)

    def forward(self, x):
        out_c = self.conv_path(x) + x  # Residual connection
        out_d = self.dilated_path(x) + x # Residual connection
        out = torch.cat([out_c, out_d], dim=1)
        return self.fusion_1x1(out)

# --- 生成器：MDR_Generator ---
# 对应论文 Fig 2
class MDR_Generator(nn.Module):
    def __init__(self, in_nc=1, out_nc=1, nf=64):
        super(MDR_Generator, self).__init__()
        
        # Unit 1: Feature Extraction
        self.extraction = nn.Sequential(
            nn.Conv2d(in_nc, nf, 3, padding=1),
            nn.BatchNorm2d(nf),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Unit 2: Feature Mapping (CMSM)
        # 论文描述：三个 CD-RB 级联，最后拼接并由 1x1 卷积整合
        self.rb1 = CD_RB(nf)
        self.rb2 = CD_RB(nf)
        self.rb3 = CD_RB(nf)
        self.cmsm_fusion = nn.Conv2d(nf * 3, nf, 1)
        
        # Unit 3: Feature Reconstruction
        self.reconstruction = nn.Conv2d(nf, out_nc, 1)

    def forward(self, x):
        # x 为输入的噪声图像
        feat_initial = self.extraction(x)
        
        # CMSM 过程
        out1 = self.rb1(feat_initial)
        out2 = self.rb2(out1)
        out3 = self.rb3(out2)
        
        cmsm_out = torch.cat([out1, out2, out3], dim=1)
        mapping_out = self.cmsm_fusion(cmsm_out)
        
        # 重建
        out_recon = self.reconstruction(mapping_out)
        
        # 全局残差连接: Output = Input + Predicted_Noise/Detail
        return torch.tanh(out_recon + x)

# --- 判别器：PatchGAN (70x70) ---
# 对应论文 3.3 节
class PatchGAN_Discriminator(nn.Module):
    def __init__(self, in_nc=1, ndf=64):
        super(PatchGAN_Discriminator, self).__init__()
        
        def block(in_f, out_f, stride=2, norm=True):
            layers = [nn.Conv2d(in_f, out_f, 4, stride=stride, padding=1)]
            if norm: layers.append(nn.BatchNorm2d(out_f))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(in_nc * 2, ndf, norm=False), # 输入是 [noisy, clean] 拼接
            *block(ndf, ndf * 2),
            *block(ndf * 2, ndf * 4),
            *block(ndf * 4, ndf * 8, stride=1),
            nn.Conv2d(ndf * 8, 1, 4, padding=1)
        )

    def forward(self, img_A, img_B):
        # 拼接条件输入和生成的图像
        img_input = torch.cat((img_A, img_B), 1)
        return self.model(img_input)