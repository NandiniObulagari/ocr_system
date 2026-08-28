from PIL import Image
from models.trocr_model import TrOCRModel


ocr = TrOCRModel()


if __name__ == "__main__":

    path = input("Enter image path: ")

    img = Image.open(path).convert("RGB")

    text = ocr.predict(img)

    print("Predicted Text:", text)