import torch.nn as nn
import torch.nn.functional as F
import torch

class SurfaceNormal(nn.Module):
    """Layer to estimate surface normal vector with camera points
    """
    def __init__(self, height, width):
        super(SurfaceNormal, self).__init__()
        self.height = height
        self.width = width

    # derived from https://github.com/zhenheny/LEGO
    def get_surface_normal(self, cam_points, nei=1):
        cam_points_ctr  = cam_points[:, :-1, nei:-nei, nei:-nei]
        cam_points_x0   = cam_points[:, :-1, nei:-nei, 0:-(2*nei)]
        cam_points_y0   = cam_points[:, :-1, 0:-(2*nei), nei:-nei]
        cam_points_x1   = cam_points[:, :-1, nei:-nei, 2*nei:]
        cam_points_y1   = cam_points[:, :-1, 2*nei:, nei:-nei]
        cam_points_x0y0 = cam_points[:, :-1, 0:-(2*nei), 0:-(2*nei)]
        cam_points_x0y1 = cam_points[:, :-1, 2*nei:, 0:-(2*nei)]
        cam_points_x1y0 = cam_points[:, :-1, 0:-(2*nei), 2*nei:]
        cam_points_x1y1 = cam_points[:, :-1, 2*nei:, 2*nei:]

        vector_x0   = cam_points_x0   - cam_points_ctr
        vector_y0   = cam_points_y0   - cam_points_ctr
        vector_x1   = cam_points_x1   - cam_points_ctr
        vector_y1   = cam_points_y1   - cam_points_ctr
        vector_x0y0 = cam_points_x0y0 - cam_points_ctr
        vector_x0y1 = cam_points_x0y1 - cam_points_ctr
        vector_x1y0 = cam_points_x1y0 - cam_points_ctr
        vector_x1y1 = cam_points_x1y1 - cam_points_ctr

        normal_0 = F.normalize(torch.cross(vector_x0,   vector_y0,   dim=1), dim=1)
        normal_1 = F.normalize(torch.cross(vector_x1,   vector_y1,   dim=1), dim=1)
        normal_2 = F.normalize(torch.cross(vector_x0y0, vector_x0y1, dim=1), dim=1)
        normal_3 = F.normalize(torch.cross(vector_x1y0, vector_x1y1, dim=1), dim=1)

        # Align the sign of four calculated norm vectors
        ref = normal_0
        aligned = []
        for n in [normal_0, normal_1, normal_2, normal_3]:
            sign = torch.sign(torch.sum(n * ref, dim=1, keepdim=True))
            aligned.append(n * sign)

        normals = torch.stack(aligned).mean(0)
        normals = F.normalize(normals, dim=1)
        
        refl = nn.ReflectionPad2d(nei)
        normals = refl(normals)

        return normals

    def forward(self, cam_points):
        bs, num_cams, _, _ = cam_points.shape
        cam_points = cam_points.reshape(bs*num_cams, 4, self.height, self.width)
        surface_normal = self.get_surface_normal(cam_points)
        return surface_normal.reshape(bs, num_cams, 3, self.height, self.width)