import cv2
import numpy as np

text = "hell"

img = np.ones((32, 128), dtype=np.uint8) * 255  # білий фон
cv2.putText(img, text, (2, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,), 2)
cv2.imwrite("custom.png", img)