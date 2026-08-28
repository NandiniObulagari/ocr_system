import pandas as pd
import numpy as np
import cv2

df = pd.read_csv("emnist.csv")

row = df.iloc[0]

label = row[0]
pixels = row[1:].values

img = pixels.reshape(28,28)

cv2.imwrite("digit.png", img)