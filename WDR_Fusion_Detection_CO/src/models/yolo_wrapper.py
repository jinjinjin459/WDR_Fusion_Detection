import torch
import torch.nn as nn

class YoloWrapper(nn.Module):
    def __init__(self, yolo_model):
        super().__init__()
        
        # 📌 YOLOv7의 fuse()로 인해 발생한 Non-leaf tensor를 Leaf tensor로 변환
        # (이로 인해 두 번째 에폭에서 RuntimeError: Trying to backward through the graph a second time 발생 방지)
        for module in yolo_model.modules():
            if hasattr(module, 'weight') and module.weight is not None and not module.weight.is_leaf:
                module.weight = nn.Parameter(module.weight.detach())
            if hasattr(module, 'bias') and module.bias is not None and not module.bias.is_leaf:
                module.bias = nn.Parameter(module.bias.detach())
                
        self.model = yolo_model
        
    def forward(self, x):
        out = self.model(x)
        # YOLOv7 returns (inference_out, train_out) when in eval mode
        # - Stage1/2 loss 계산: train_out 필요
        # - Evaluation(mAP): inference_out 필요
        if isinstance(out, tuple) and len(out) == 2:
            return out[1] if self.model.training else out[0]
        return out

    def freeze(self):
        """Freeze YOLO weights for Stage 1 Fusion training"""
        self.train() # Set to train mode to prevent YOLOv7 from caching inference grids (which retains computation graphs)
        # Freeze batchnorm stats
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        for param in self.parameters():
            if param.is_leaf:
                param.requires_grad = False
            
    def unfreeze(self):
        """Unfreeze YOLO weights for Stage 2 Finetuning"""
        self.train()
        for param in self.parameters():
            if param.is_leaf:
                param.requires_grad = True
