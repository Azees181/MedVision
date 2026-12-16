"""Neural perception and a symbolic, knowledge-based workflow agent."""
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from threading import RLock
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
import torchxrayvision as xrv
from matplotlib import colormaps
from .reasoning import OPERATING_POINT, run_reasoning

WEIGHTS = 'densenet121-res224-nih'
LABELS = {'Atelectasis','Consolidation','Infiltration','Pneumothorax','Edema','Emphysema','Fibrosis','Effusion','Pneumonia','Pleural_Thickening','Cardiomegaly','Nodule','Mass','Hernia'}
DISCLAIMER = 'Educational research prototype only. Not clinically validated; not a diagnosis. Scores are operating-point-normalized model outputs, not disease probabilities. Do not use for medical decisions.'

@dataclass
class PreparedImage:
    original: Image.Image
    model_view: Image.Image
    tensor: torch.Tensor

class PreprocessingAgent:
    def run(self, data: bytes) -> PreparedImage:
        if not data or len(data) > 20 * 1024 * 1024:
            raise ValueError('Upload a nonempty image no larger than 20 MB.')
        with Image.open(BytesIO(data)) as source:
            if source.format not in {'PNG','JPEG'}:
                raise ValueError('Only JPEG and PNG images are supported.')
            if source.width * source.height > 25_000_000:
                raise ValueError('Image is too large.')
            original = ImageOps.exif_transpose(source).convert('L')
        arr = xrv.datasets.normalize(np.asarray(original), 255)[None, ...]
        arr = xrv.datasets.XRayCenterCrop()(arr)
        arr = xrv.datasets.XRayResizer(224)(arr)
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        tensor = torch.from_numpy(arr).unsqueeze(0)
        if tensor.shape != (1,1,224,224) or not torch.isfinite(tensor).all():
            raise ValueError('Unexpected preprocessed image shape or invalid values.')
        view = Image.fromarray(np.clip((arr[0] + 1024) * 255 / 2048, 0, 255).astype(np.uint8))
        return PreparedImage(original, view, tensor)

class DetectionAgent:
    def __init__(self):
        self.model = xrv.models.DenseNet(weights=WEIGHTS).cpu().eval()
        self.model.requires_grad_(False)
    def run(self, image):
        with torch.inference_mode():
            output = self.model(image.tensor)[0].cpu().numpy()
        scores = {name: float(v) for name,v in zip(self.model.pathologies,output) if name in LABELS and np.isfinite(v)}
        if set(scores) != LABELS or any(not 0 <= v <= 1 for v in scores.values()):
            raise RuntimeError('Expected 14 finite, normalized NIH scores.')
        return sorted(scores.items(), key=lambda item: item[1], reverse=True)

class AnalysisAgent:
    def run(self, image, scores, model):
        return run_reasoning(scores, generate_gradcam=lambda label: self.gradcam(image, model, label))
    @staticmethod
    def gradcam(image, model, target):
        index = list(model.pathologies).index(target)
        # Match DenseNet's final feature tensor + ReLU + global pooling + classifier.
        # Differentiate the raw class logit, not the rescaled score.
        with torch.enable_grad():
            x = image.tensor.detach().clone().requires_grad_(True)
            activation = F.relu(model.features(x), inplace=False)
            logits = model.classifier(F.adaptive_avg_pool2d(activation, 1).flatten(1))
            gradient = torch.autograd.grad(logits[0,index], activation)[0]
            weights = gradient.mean(dim=(2,3), keepdim=True)
            cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=(224,224), mode='bilinear', align_corners=False)[0,0]
            cam = cam.detach().cpu().numpy()
        if not np.isfinite(cam).all() or float(cam.max()-cam.min()) < 1e-12:
            return None
        cam = (cam-cam.min())/(cam.max()-cam.min())
        color = colormaps['jet'](cam)[...,:3] * 255
        base = np.asarray(image.model_view.convert('RGB'), dtype=np.float32)
        alpha = 0.5 * cam[...,None]
        overlay = (1-alpha)*base + alpha*color
        return Image.fromarray(np.clip(overlay,0,255).astype(np.uint8))

class ReportAgent:
    def run(self, filename, scores, reasoning):
        return {'filename': filename,
                'timestamp': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
                'summary': reasoning['conclusion'], 'scores': scores,
                'disclaimer': DISCLAIMER}

class Orchestrator:
    def __init__(self):
        self.preprocess = PreprocessingAgent()
        self.detect = DetectionAgent()
        self.analyse = AnalysisAgent()
        self.report = ReportAgent()
        self.lock = RLock()

    def run(self, data, filename, *, confirmed_xray=False):
        with self.lock:
            image = None
            scores = []
            invalid_reason = ''
            if not confirmed_xray:
                invalid_reason = 'The uploader has not confirmed the image type.'
            else:
                try:
                    image = self.preprocess.run(data)
                except (ValueError, OSError, Image.DecompressionBombError) as error:
                    invalid_reason = f'Image could not be accepted ({type(error).__name__}).'
            if invalid_reason:
                reasoning = run_reasoning(image_invalid=True, invalid_reason=invalid_reason)
            else:
                scores = self.detect.run(image)
                reasoning = self.analyse.run(image, scores, self.detect.model)
            # Keep legacy analysis keys for callers; all decisions come from reasoning.
            heatmaps = reasoning['heatmaps']
            target = next(iter(heatmaps), None)
            analysis = {'heatmaps': heatmaps, 'target': target,
                        'heatmap': heatmaps.get(target),
                        'flagged': [(n, v) for n, v in scores if v >= OPERATING_POINT]}
            report = self.report.run(filename, scores, reasoning)
            return {'image': image, 'analysis': analysis, 'report': report,
                    'reasoning': reasoning, 'trace': reasoning['trace'],
                    'warnings': reasoning['warnings']}
