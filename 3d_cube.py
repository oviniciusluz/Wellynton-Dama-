import cv2
import numpy as np
import math

class Cubo3D:
    def __init__(self, width=800, height=600):
        self.width = width
        self.height = height
        self.img = np.zeros((height, width, 3), dtype=np.uint8)
        
        self.focal_length = 800
        self.cx = width // 2
        self.cy = height // 2
        
        self.camera_matrix = np.array([
            [self.focal_length, 0, self.cx],
            [0, self.focal_length, self.cy],
            [0, 0, 1]
        ], dtype=np.float32)
        
        self.dist_coeffs = np.zeros((4, 1), dtype=np.float32)
        
        self.vertices = np.array([
            [-1, -1, -1],
            [ 1, -1, -1],
            [ 1,  1, -1],
            [-1,  1, -1],
            [-1, -1,  1],
            [ 1, -1,  1],
            [ 1,  1,  1],
            [-1,  1,  1]
        ], dtype=np.float32)
        
        self.edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7)
        ]
        
        self.faces = [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [2, 3, 7, 6],
            [0, 3, 7, 4],
            [1, 2, 6, 5]
        ]
        
        self.face_colors = [
            (0, 255, 0),
            (0, 0, 255),
            (255, 0, 0),
            (255, 255, 0),
            (255, 0, 255),
            (0, 255, 255)
        ]
    
    def rotate_cube(self, angle_x, angle_y, angle_z):
        rx = np.array([
            [1, 0, 0],
            [0, math.cos(angle_x), -math.sin(angle_x)],
            [0, math.sin(angle_x), math.cos(angle_x)]
        ])
        
        ry = np.array([
            [math.cos(angle_y), 0, math.sin(angle_y)],
            [0, 1, 0],
            [-math.sin(angle_y), 0, math.cos(angle_y)]
        ])
        
        rz = np.array([
            [math.cos(angle_z), -math.sin(angle_z), 0],
            [math.sin(angle_z), math.cos(angle_z), 0],
            [0, 0, 1]
        ])
        
        rotation_matrix = rx @ ry @ rz
        
        rotated_vertices = []
        for vertex in self.vertices:
            rotated_vertex = rotation_matrix @ vertex
            rotated_vertices.append(rotated_vertex)
        
        return np.array(rotated_vertices, dtype=np.float32)
    
    def project_points(self, vertices, translation=(0, 0, 5)):
        translated_vertices = vertices + np.array(translation)
        
        projected_points, _ = cv2.projectPoints(
            translated_vertices.reshape(-1, 1, 3),
            np.zeros((3, 1), dtype=np.float32),
            np.array(translation, dtype=np.float32),
            self.camera_matrix,
            self.dist_coeffs
        )
        
        return projected_points.reshape(-1, 2)
    
    def draw_wireframe(self, projected_points):
        img = self.img.copy()
        
        for edge in self.edges:
            pt1 = tuple(map(int, projected_points[edge[0]]))
            pt2 = tuple(map(int, projected_points[edge[1]]))
            cv2.line(img, pt1, pt2, (255, 255, 255), 2)
        
        return img
    
    def calculate_face_depth(self, face_vertices, projected_points):
        z_coords = [face_vertices[i][2] for i in range(4)]
        return sum(z_coords) / len(z_coords)
    
    def draw_filled_cube(self, projected_points, vertices_3d):
        img = self.img.copy()
        
        face_depths = []
        for i, face in enumerate(self.faces):
            face_vertices_3d = [vertices_3d[vertex_idx] for vertex_idx in face]
            depth = self.calculate_face_depth(face_vertices_3d, projected_points)
            face_depths.append((i, depth))
        
        face_depths.sort(key=lambda x: x[1], reverse=True)
        
        for face_idx, _ in face_depths:
            face = self.faces[face_idx]
            color = self.face_colors[face_idx]
            
            face_points = np.array([projected_points[vertex_idx] for vertex_idx in face], dtype=np.int32)
            
            cv2.fillConvexPoly(img, face_points, color)
        
        for edge in self.edges:
            pt1 = tuple(map(int, projected_points[edge[0]]))
            pt2 = tuple(map(int, projected_points[edge[1]]))
            cv2.line(img, pt1, pt2, (0, 0, 0), 2)
        
        return img
    
    def create_wireframe_image(self):
        vertices_3d = self.rotate_cube(math.pi/6, math.pi/4, 0)
        projected_points = self.project_points(vertices_3d)
        return self.draw_wireframe(projected_points)
    
    def create_filled_image(self):
        vertices_3d = self.rotate_cube(math.pi/6, math.pi/4, 0)
        projected_points = self.project_points(vertices_3d)
        return self.draw_filled_cube(projected_points, vertices_3d)
    
    def create_animation(self, duration=5, fps=30):
        total_frames = duration * fps
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter('cubo_animacao.mp4', fourcc, fps, (self.width, self.height))
        
        print(f"Criando animação de {duration} segundos a {fps} FPS...")
        
        for frame in range(total_frames):
            angle_x = (frame / total_frames) * 2 * math.pi
            angle_y = (frame / total_frames) * 2 * math.pi * 0.5
            angle_z = (frame / total_frames) * 2 * math.pi * 0.3
            
            vertices_3d = self.rotate_cube(angle_x, angle_y, angle_z)
            projected_points = self.project_points(vertices_3d)
            frame_img = self.draw_filled_cube(projected_points, vertices_3d)
            
            out.write(frame_img)
            
            if frame % 10 == 0:
                progress = (frame / total_frames) * 100
                print(f"Progresso: {progress:.1f}%")
        
        out.release()
        print("Animação salva como 'cubo_animacao.mp4'")

def main():
    cubo = Cubo3D()
    
    print("Gerando imagens do cubo 3D...")
    
    wireframe_img = cubo.create_wireframe_image()
    cv2.imwrite('cubo_wireframe.jpg', wireframe_img)
    print("Imagem wireframe salva como 'cubo_wireframe.jpg'")
    
    filled_img = cubo.create_filled_image()
    cv2.imwrite('cubo_preenchido.jpg', filled_img)
    print("Imagem preenchida salva como 'cubo_preenchido.jpg'")
    
    cubo.create_animation(duration=5, fps=30)
    
    cv2.imshow('Cubo Wireframe', wireframe_img)
    cv2.imshow('Cubo Preenchido', filled_img)
    
    print("\nPressione qualquer tecla para fechar as janelas...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()