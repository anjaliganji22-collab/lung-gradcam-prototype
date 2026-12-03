import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models, transforms


class LungGradCAM:
    def __init__(self, num_classes=3, weights_path=None):
        self.num_classes = num_classes
        self.device = torch.device("cpu")
        self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_features = self.model.fc.in_features
        self.model.fc = torch.nn.Linear(in_features, num_classes)

        if weights_path:
            state_dict = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state_dict)

        self.model.to(self.device)
        self.model.eval()

        self.target_layer = self.model.layer4[-1]
        self.activations = None
        self.gradients = None

        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def predict_and_explain(self, pil_img):
        rgb_img = pil_img.convert("RGB")
        resized_rgb = np.array(rgb_img.resize((224, 224)))
        input_tensor = self.transform(rgb_img).unsqueeze(0).to(self.device)

        self.model.zero_grad()
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()
        probs = np.atleast_1d(probs)

        pred_idx = int(np.argmax(probs))
        pred_prob = float(probs[pred_idx])

        score = logits[0, pred_idx]
        score.backward()

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze(0)
        cam = F.relu(cam).cpu().numpy()

        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        heatmap_uint8 = np.uint8(255 * cam)
        heatmap_resized = cv2.resize(heatmap_uint8, (224, 224))
        heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        overlay_rgb = cv2.addWeighted(resized_rgb, 0.6, heatmap_rgb, 0.4, 0)

        return {
            "pred_idx": pred_idx,
            "pred_prob": pred_prob,
            "probs": probs,
            "original": resized_rgb,
            "heatmap": heatmap_rgb,
            "overlay": overlay_rgb,
        }
        
