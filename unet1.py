import torch
from torch import nn
image = torch.randn((1,1,572,572))
def double_convs(in_channels,out_channels,kernel_size=3):
  return nn.Sequential(
      nn.Conv2d(in_channels,out_channels,kernel_size),
      nn.BatchNorm2d(out_channels),
      nn.ReLU(inplace=True),
      nn.Conv2d(out_channels,out_channels,kernel_size),
      nn.BatchNorm2d(out_channels),
      nn.ReLU(inplace=True),
  )
model_instance = double_convs(1,64)
pass_image = model_instance(image)
pass_image.shape

def crop_image(tensor , target_tensor):
    target_size = target_tensor.size()[2]
    tensor_size = tensor.size()[2]
    delta = tensor_size - target_size
    delta = delta // 2
    return tensor [ : , : , delta : tensor_size - delta , delta : tensor_size - delta ]



class UNet(nn.Module):
  def __init__(self):
    super(UNet,self).__init__()

    

    self.max_pool_2x2 = nn.MaxPool2d(kernel_size=2,stride=2)
    self.down_conv_1 = double_convs(1,64)
    self.down_conv_2 = double_convs(64,128)
    self.down_conv_3 = double_convs(128,256)
    self.down_conv_4 = double_convs(256,512)
    self.down_conv_5 = double_convs(512,1024)

    self.up_trans_1 = nn.ConvTranspose2d(in_channels=1024,
                                         out_channels=512,
                                         kernel_size=2,
                                         stride=2)

    self.up_conv_1 = double_convs(1024,512)

    self.up_trans_2 = nn.ConvTranspose2d(in_channels=512,
                                         out_channels=256,
                                         kernel_size=2,
                                         stride=2)

    self.up_conv_2 = double_convs(512,256)

    self.up_trans_3 = nn.ConvTranspose2d(in_channels=256,
                                         out_channels=128,
                                         kernel_size=2,
                                         stride=2)

    self.up_conv_3 = double_convs(256,128)

    self.up_trans_4 = nn.ConvTranspose2d(in_channels=128,
                                         out_channels=64,
                                         kernel_size=2,
                                         stride=2)

    self.up_conv_4 = double_convs(128,64)

    self.out = nn.Conv2d(64,2,kernel_size=1)

  def forward(self, x:torch.Tensor) -> torch.Tensor:
    
    X1 = self.down_conv_1(x) 
    X2 = self.max_pool_2x2(X1) 
    X3 = self.down_conv_2(X2) 
    X4 = self.max_pool_2x2(X3) 
    X5 = self.down_conv_3(X4)  
    X6 = self.max_pool_2x2(X5) 
    X7 = self.down_conv_4(X6) 
    X8 = self.max_pool_2x2(X7) 
    X9 = self.down_conv_5(X8)

    X10 = self.up_trans_1(X9)
    
    y = crop_image(X7,X10) 
  
    X11 = self.up_conv_1(torch.concat((X10,y),1))
  

    X12 = self.up_trans_2(X11)
    X13 = self.up_conv_2(torch.concat((X12,y),1))
  

    X14 = self.up_trans_3(X13)
    y = crop_image(X3,X14) 
    X15 = self.up_conv_3(torch.concat((X14,y),1))
  

    X16 = self.up_trans_4(X15)
    y = crop_image(X1,X16) 
    X17 = self.up_conv_4(torch.concat((X16,y),1))
  
    X18 = self.out(X17)
 
    return X18


model_1 = UNet()
model_1(image)
