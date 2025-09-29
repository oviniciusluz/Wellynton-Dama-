import cv2
import numpy as np
import math
from typing import Tuple, List

class Cubo3D:
    def __init__(
        self,
        width: int = 800,
        height: int = 600,
        focal_length: float = 800.0,
        cube_scale: float = 1.0,
        background_color: Tuple[int, int, int] = (0, 0, 0),
        wire_color: Tuple[int, int, int] = (255, 255, 255),
        edge_color_on_filled: Tuple[int, int, int] = (0, 0, 0),
        edge_thickness: int = 2,
        translation_default: Tuple[float, float, float] = (0.0, 0.0, 5.0),
    ) -> None:
        """Inicializa a cena e os parâmetros intrínsecos/geométricos.

        - A câmera olha para +Z, com origem no centro da imagem.
        - O cubo unitário em torno da origem pode ser escalado por `cube_scale`.
        """
        self.width = width
        self.height = height
        self.img = np.full((height, width, 3), background_color, dtype=np.uint8)

        self.focal_length = float(focal_length)
        self.cx = float(width // 2)
        self.cy = float(height // 2)

        self.camera_matrix = np.array(
            [
                [self.focal_length, 0.0, self.cx],
                [0.0, self.focal_length, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

        self.dist_coeffs = np.zeros((4, 1), dtype=np.float32)

        base_vertices = np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ],
            dtype=np.float32,
        )
        self.vertices = (base_vertices * float(cube_scale)).astype(np.float32)

        self.edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]

        self.faces = [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [2, 3, 7, 6],
            [0, 3, 7, 4],
            [1, 2, 6, 5],
        ]

        self.face_colors: List[Tuple[int, int, int]] = [
            (0, 255, 0),
            (0, 0, 255),
            (255, 0, 0),
            (255, 255, 0),
            (255, 0, 255),
            (0, 255, 255),
        ]

        self.wire_color = wire_color
        self.edge_color_on_filled = edge_color_on_filled
        self.edge_thickness = int(edge_thickness)
        self.translation_default = tuple(map(float, translation_default))
    
    def rotate_cube(self, angle_x: float, angle_y: float, angle_z: float) -> np.ndarray:
        """Aplica rotação 3D aos vértices do cubo (vetorizado).

        Mantém a ordem Rx @ Ry @ Rz para preservar o comportamento original.
        Retorna vértices no espaço do objeto (rotacionados em torno da origem).
        """
        cosx, sinx = math.cos(angle_x), math.sin(angle_x)
        cosy, siny = math.cos(angle_y), math.sin(angle_y)
        cosz, sinz = math.cos(angle_z), math.sin(angle_z)

        rx = np.array([[1, 0, 0], [0, cosx, -sinx], [0, sinx, cosx]], dtype=np.float32)
        ry = np.array([[cosy, 0, siny], [0, 1, 0], [-siny, 0, cosy]], dtype=np.float32)
        rz = np.array([[cosz, -sinz, 0], [sinz, cosz, 0], [0, 0, 1]], dtype=np.float32)

        rotation_matrix = rx @ ry @ rz
        # (N,3) x (3,3)^T -> (N,3)
        rotated_vertices = self.vertices @ rotation_matrix.T
        return rotated_vertices.astype(np.float32)
    
    def project_points(self, vertices: np.ndarray, translation: Tuple[float, float, float] | None = None) -> Tuple[np.ndarray, np.ndarray]:
        """Projeta pontos 3D para 2D usando modelo pinhole.

        Recebe vértices no espaço do objeto e aplica `translation` para obter
        coordenadas no espaço da câmera. Retorna:
          - pontos projetados 2D (Nx2)
          - vértices no espaço da câmera (Nx3), úteis para profundidade
        """
        if translation is None:
            translation = self.translation_default

        t = np.array(translation, dtype=np.float32)
        camera_vertices = vertices + t  # (N,3) no espaço da câmera

        x = camera_vertices[:, 0]
        y = camera_vertices[:, 1]
        z = camera_vertices[:, 2]

        # Evita divisão por zero em Z
        z_safe = np.where(z == 0, 1e-6, z)

        u = (self.focal_length * (x / z_safe)) + self.cx
        v = (self.focal_length * (y / z_safe)) + self.cy

        projected_points = np.stack([u, v], axis=1).astype(np.float32)
        return projected_points, camera_vertices
    
    def draw_wireframe(self, projected_points: np.ndarray) -> np.ndarray:
        img = self.img.copy()
        for edge in self.edges:
            pt1 = tuple(map(int, projected_points[edge[0]]))
            pt2 = tuple(map(int, projected_points[edge[1]]))
            cv2.line(img, pt1, pt2, self.wire_color, self.edge_thickness)
        return img
    
    def calculate_face_depth(self, face_vertices_camera: np.ndarray) -> float:
        """Calcula profundidade média de uma face no espaço da câmera (maior Z = mais longe)."""
        return float(np.mean(face_vertices_camera[:, 2]))
    
    def draw_filled_cube(self, projected_points: np.ndarray, camera_vertices: np.ndarray) -> np.ndarray:
        img = self.img.copy()

        face_depths = []
        for i, face in enumerate(self.faces):
            face_vertices_cam = camera_vertices[np.array(face)]
            depth = self.calculate_face_depth(face_vertices_cam)
            face_depths.append((i, depth))

        # Desenha do mais distante para o mais próximo (Painter's Algorithm)
        face_depths.sort(key=lambda x: x[1], reverse=True)

        for face_idx, _ in face_depths:
            face = self.faces[face_idx]
            color = self.face_colors[face_idx]
            face_points = np.array([projected_points[v] for v in face], dtype=np.int32)
            cv2.fillConvexPoly(img, face_points, color)

        # contornos por cima
        for edge in self.edges:
            pt1 = tuple(map(int, projected_points[edge[0]]))
            pt2 = tuple(map(int, projected_points[edge[1]]))
            cv2.line(img, pt1, pt2, self.edge_color_on_filled, self.edge_thickness)

        return img
    
    def create_wireframe_image(self) -> np.ndarray:
        vertices_3d = self.rotate_cube(math.pi / 6, math.pi / 4, 0.0)
        projected_points, _ = self.project_points(vertices_3d)
        return self.draw_wireframe(projected_points)
    
    def create_filled_image(self) -> np.ndarray:
        vertices_3d = self.rotate_cube(math.pi / 6, math.pi / 4, 0.0)
        projected_points, camera_vertices = self.project_points(vertices_3d)
        return self.draw_filled_cube(projected_points, camera_vertices)
    
    def create_animation(self, duration: int = 5, fps: int = 30, output_path: str = 'cubo_animacao.mp4') -> None:
        total_frames = int(duration * fps)

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, float(fps), (self.width, self.height))

        if not out.isOpened():
            raise RuntimeError("Falha ao abrir o VideoWriter. Verifique codecs e permissões.")

        print(f"Criando animação de {duration} segundos a {fps} FPS...")

        try:
            for frame in range(total_frames):
                phase = frame / max(1, total_frames)
                angle_x = phase * 2 * math.pi
                angle_y = phase * 2 * math.pi * 0.5
                angle_z = phase * 2 * math.pi * 0.3

                vertices_3d = self.rotate_cube(angle_x, angle_y, angle_z)
                projected_points, camera_vertices = self.project_points(vertices_3d)
                frame_img = self.draw_filled_cube(projected_points, camera_vertices)

                out.write(frame_img)

                if frame % 10 == 0:
                    progress = (frame / max(1, total_frames)) * 100
                    print(f"Progresso: {progress:.1f}%")
        finally:
            out.release()
            print(f"Animação salva como '{output_path}'")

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