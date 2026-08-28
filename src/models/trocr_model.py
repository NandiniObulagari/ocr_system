import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


import os as _os
_DEFAULT_TROCR = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "..", "models", "trocr")


class TrOCRModel:

    def __init__(self, model_dir=None):
        if model_dir is None:
            local = _os.path.normpath(_DEFAULT_TROCR)
            # fall back to HuggingFace hub if local copy absent
            model_dir = local if _os.path.isdir(local) else "microsoft/trocr-base-handwritten"

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.processor = TrOCRProcessor.from_pretrained(model_dir)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_dir)

        self.model.to(self.device)
        self.model.eval()

    def predict(self, image):

        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(pixel_values)

        text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        return text