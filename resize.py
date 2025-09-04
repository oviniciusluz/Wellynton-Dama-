import cv2
import os
import shutil
import numpy as np

if os.path.exists("assets/redimencionamento"):
    shutil.rmtree("assets/redimencionamento")

os.makedirs("assets/redimencionamento", exist_ok=True)

img = cv2.imread("assets/image1.jpg")

escalada_30 = cv2.resize(img, None, fx=0.7, fy=0.7)
cv2.imwrite("assets/redimencionamento/image1_escalada_30.jpg", escalada_30)

row, col = img.shape[:2]
M_translacao = np.float32([[1, 0, -50], [0, 1, -80]])
translacao = cv2.warpAffine(img, M_translacao, (col, row))
cv2.imwrite("assets/redimencionamento/image1_translacao_50esq_80cima.jpg", translacao)

M_rotacao = cv2.getRotationMatrix2D((col/2, row/2), 90, 1)
rotacao_90 = cv2.warpAffine(img, M_rotacao, (col, row))
cv2.imwrite("assets/redimencionamento/image1_rotacao_90.jpg", rotacao_90)