from transformers import TrOCRProcessor, VisionEncoderDecoderModel


print("Downloading TrOCR model...")

processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

processor.save_pretrained("models/trocr")
model.save_pretrained("models/trocr")

print("Model saved in models/trocr")