import cv2
import numpy as np

board_size = 400
square_size = board_size // 8

chessboard_image = np.zeros((board_size, board_size, 3), dtype=np.uint8)

for row in range(8):
    for col in range(8):
        if (row + col) % 2 == 0:
            color = (255, 255, 255)
        else:
            color = (0, 0, 0)

        x1 = col * square_size
        y1 = row * square_size
        x2 = (col + 1) * square_size
        y2 = (row + 1) * square_size

        cv2.rectangle(chessboard_image, (x1, y1), (x2, y2), color, -1)
        
        if((row == 0 or row == 2 or row == 6) and col % 2):
          circle_color = (255, 0, 0)
          cv2.circle(chessboard_image, (x1 + square_size // 2, y1 + square_size // 2), square_size // 4, circle_color, -1)

          if(row == 6 and col % 2):
            circle_color = (0, 0, 255)
            cv2.circle(chessboard_image, (x1 + square_size // 2, y1 + square_size // 2), square_size // 4, circle_color, -1)
        
        if((row == 1 or row == 5 or row == 7) and col % 2 == 0):
          circle_color = (0, 0, 255)
          cv2.circle(chessboard_image, (x1 + square_size // 2, y1 + square_size // 2), square_size // 4, circle_color, -1)

          if(row == 1 and col % 2 == 0):
            circle_color = (255, 0, 0)
            cv2.circle(chessboard_image, (x1 + square_size // 2, y1 + square_size // 2), square_size // 4, circle_color, -1)
          
cv2.imshow("Chessboard", chessboard_image)
cv2.waitKey(0)
cv2.destroyAllWindows()