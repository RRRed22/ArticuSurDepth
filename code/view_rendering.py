import torch
import torch.nn as nn
import torch.nn.functional as F
from geometry_util import Projection
import math
import numpy as np
import PIL.Image as pil
import os

class ViewRendering(nn.Module):
    """
    Class for rendering images from given camera parameters and pixel wise depth information
    """
    def __init__(self, cfg, rank):
        super().__init__()
        self.read_config(cfg)
        self.rank = rank
        self.project = self.init_project_imgs(rank)
        self.num_cams = len(cfg['data']['cameras'])
        
        self.homo = torch.ones([self.batch_size, self.num_cams, 1, self.width * self.height]).to(self.rank)
        
        from .surface_norm import SurfaceNormal
        self.surface_norm = SurfaceNormal(self.height, self.width)
        
    def read_config(self, cfg):    
        for attr in cfg.keys(): 
            for k, v in cfg[attr].items():
                setattr(self, k, v)
        

    def to_depth(self, disp_in, K_in):
        """
        This function transforms disparity value into depth map while multiplying the value with the focal length.
        """
        min_disp = 1 / self.max_depth
        max_disp = 1 / self.min_depth
        disp_range = max_disp - min_disp

        disp_in = F.interpolate(disp_in, [self.height, self.width], mode='bilinear', align_corners=False)
        disp = min_disp + disp_range * disp_in
        depth = 1 / disp

        if hasattr(self, 'focal_length_scale'):
            return depth * torch.abs(K_in[:, 0:1, 0:1]).unsqueeze(2) / self.focal_length_scale
        else:
            return depth
                
    def init_project_imgs(self, rank):
        project_imgs = {}
        project_imgs = Projection(self.batch_size, self.height, self.width, self.num_cams, rank)
        
        return project_imgs
    
    def get_mean_std_multi_cam(self, feature, mask):
        """
        This function returns mean and standard deviation of the overlapped features.
        """
        sum_dim = list(range(len(mask.shape) - 3, len(mask.shape)))
        mask_num = mask.sum(dim=sum_dim, keepdim=True)
        mean = (feature * mask).sum(dim=sum_dim, keepdim=True) / (mask_num + 1e-8)
        var = (((feature - mean) * mask) ** 2).sum(dim=sum_dim, keepdim=True) / (mask_num + 1e-8)
        return mean, torch.sqrt(var + 1e-16)

    def get_mean_std(self, feature, mask):
        """
        This function returns mean and standard deviation of the overlapped features. 
        """
        _, c, h, w = mask.size()
        mask_num = mask.sum(dim=(1, 2, 3), keepdim=True)
        mean = (feature * mask).sum(dim=(1, 2, 3), keepdim=True) / (mask_num + 1e-8)
        var = (((feature - mean) * mask) ** 2).sum(dim=(1, 2, 3), keepdim=True) / (mask_num + 1e-8)
        return mean, torch.sqrt(var + 1e-16)
    
    def get_norm_image_multi_cam(self, src_img, src_mask, warp_img, warp_mask):
        """
        obtain normalized warped images using the mean and the variance from the overlapped regions of the target frame.
        """
        warp_mask = warp_mask.detach()

        with torch.no_grad():
            mask = (src_mask * warp_mask).bool()

            s_mean, s_std = self.get_mean_std_multi_cam(src_img, mask)
            w_mean, w_std = self.get_mean_std_multi_cam(warp_img, mask)

        norm_warp = (warp_img - w_mean) / w_std * s_std + s_mean
        return norm_warp * warp_mask.float()


    def get_virtual_image_multi_cam(self, color, mask, depth, invK, K, cam_T_cam, img_warp_pad_mode='zeros', cam_points=None):
        """
        This function warps source image to target image using backprojection and reprojection process.
        """
        # do reconstruction for target from source
        if cam_points is None:
            pix_coords = self.project.forward_multi_cam(depth, cam_T_cam, invK, K)
        else:
            pix_coords = self.project.reproject_multi_cam(K, cam_points, cam_T_cam)
        pix_coords = pix_coords.view(-1, *pix_coords.shape[-3:])
        B, D, C, H, W = color.shape
        color = color.view(-1, *color.shape[-3:])
        mask = mask.view(-1, *mask.shape[-3:])
        img_warped = F.grid_sample(color, pix_coords, mode='bilinear', padding_mode=img_warp_pad_mode, align_corners=True)
        mask_warped = F.grid_sample(mask, pix_coords, mode='nearest', padding_mode='zeros', align_corners=True)

        # nan handling
        inf_img_regions = torch.isnan(img_warped)
        img_warped[inf_img_regions] = 2.0
        inf_mask_regions = torch.isnan(mask_warped)
        mask_warped[inf_mask_regions] = 0

        pix_coords_dims = len(pix_coords.shape)
        pix_coords = pix_coords.permute(*range(pix_coords_dims - 3), pix_coords_dims - 1, pix_coords_dims - 3,
                                        pix_coords_dims - 2)    # bs*num_cams, 2, h, w
                
        invalid_mask = torch.logical_or(pix_coords > 1, pix_coords < -1).sum(dim=1, keepdim=True) > 0   # bs*num_cams, 1, h, w
        mask_warped = ((~invalid_mask).float() * mask_warped)

        return img_warped.view(B, D, C, H, W), mask_warped.view(B, D, 1, H, W)


    def get_gt_depth_DA(self, inputs):
        for scale in self.scales:
            for frame_idx in self.frame_ids:
                target_disp = inputs[('disp_DA', frame_idx, scale)]
                target_disp = target_disp.reshape(self.batch_size, self.num_cams, 1, target_disp.shape[-2], target_disp.shape[-1])        
                target_depths = []
                for cam in range(self.num_cams):
                    ref_K = inputs[('K', 0)][:, cam, ...]
                    disp = target_disp[:, cam, ...]
                    target_depths.append(self.to_depth(disp, ref_K).unsqueeze(1))    # Depth has been interploated to input resolution.
                inputs[('depth_multi_cam_DA', frame_idx, scale)] = torch.concat(target_depths, dim=1) # bs,6,1,384,640


    def cal_ground_mask(self, cam_points, normal_map, self_mask, threshold=3, h_threshold=0):
        
        b, num_cams, _, h, w = normal_map.shape

        cam_points = cam_points.reshape(b*num_cams, 4, h, w)
        normal_map = normal_map.reshape(b*num_cams, 3, h, w)

        cos = nn.CosineSimilarity(dim=1, eps=1e-6)

        threshold = math.cos(math.radians(threshold))
        ones, zeros = torch.ones(b*num_cams, 1, h, w).cuda(), torch.zeros(b*num_cams, 1, h, w).cuda()
        vertical = torch.cat((zeros, ones, zeros), dim=1)

        cosine_sim = cos(normal_map, vertical).unsqueeze(1)
        vertical_mask = (cosine_sim > threshold) | (cosine_sim < -threshold)

        y = cam_points[:, 1, ...].unsqueeze(1)
        ground_mask = vertical_mask.masked_fill(y <= h_threshold, False)

        # --- construct lower-half mask ----
        H, W = self.height, self.width
        row_idx = torch.arange(H, device=cam_points.device).view(H, 1)
        region_mask_2d = (row_idx >= H // 2).float()  # lower half = 1, upper half = 0
        region_mask = region_mask_2d.view(1, 1, H, 1).expand(b * num_cams, 1, H, W).bool()
        # ----------------------------------
        ground_mask = ground_mask * region_mask * self_mask.reshape(b*num_cams,1,h,w) # bs * num_cams, 1, H, W
        
        return ground_mask.reshape(b, num_cams, 1, h, w)


    def cal_cam_height(self, cam_points, normal_map):
        b, num_cams, _, h, w = normal_map.shape
        cam_points = cam_points[..., :-1, :].reshape(b*num_cams, 3, h, w)
        normal_map = normal_map.reshape(b*num_cams, 3, h, w)
        cam_heights = (cam_points * normal_map).sum(1).abs().unsqueeze(1)  # bs * num_cams, 1, H, W
        
        return cam_heights.reshape(b, num_cams, 1, h, w)
        
    def compute_spatial_warp_norm(self, frame_id, scale, inputs, outputs, spt_rel_poses, src_norm):
        source_scale = 0
        overlap_norm = torch.zeros_like(inputs[('color', frame_id, source_scale)])    
        ref_depth = torch.concat([outputs[('cam', i)][('depth', scale)].unsqueeze(1) for i in range(self.num_cams)], dim=1)  # bs,6,1,384,640
        cam_points = self.project.backproject_multi_cam(inputs[('inv_K', source_scale)], ref_depth)
                
        for direction in ['left', 'right']:
            if frame_id == 0:
                spt_rel_pose = spt_rel_poses[('spatio', direction)] # spatio_add_0 / spatio_add_1 / spatio_add_2
            else:
                spt_rel_pose = spt_rel_poses[('spatio_temporal', direction, frame_id)] # spatio_temporal_add_0 / spatio_temporal_add_1 / spatio_temporal_add_2
        
            order = self.spatio_left_order if direction == 'left' else self.spatio_right_order
            
            warp_norm, _ = self.get_virtual_image_multi_cam(
                src_norm, 
                inputs['mask'][:, order, ...], 
                ref_depth, 
                inputs[('inv_K', source_scale)],
                inputs[('K', source_scale)][:, order, ...],
                spt_rel_pose, 
                cam_points=cam_points
            )
                
            overlap_norm += warp_norm

        return overlap_norm
    

    def forward_depth(self, inputs, outputs, spt_rel_poses, depth_type='depth'):
        
        suffix = '' if depth_type == 'depth' else '_s'
        
        source_scale = 0
        
        for scale in self.scales:
            
            if depth_type == 'depth':
                ref_depth = torch.concat([outputs[('cam', i)][('depth', scale)].unsqueeze(1) for i in range(self.num_cams)], dim=1)  # bs,6,1,384,640
                outputs[('depth_multi_cam', scale)] = ref_depth # This should be 'scale'
                ref_mask = inputs['mask']
            
            elif depth_type == 'depth_spatial':
                ref_depth = outputs[('overlap_depth', 0, scale)]
                ref_mask = inputs['mask'] * outputs[('overlap_mask', 0, scale)]
            
            ref_invK = inputs[('inv_K', source_scale)]  # bs,6,4,4
            ref_K = inputs[('K', source_scale)]

            cam_points = self.project.backproject_multi_cam(ref_invK, ref_depth)
            
            
            if depth_type == 'depth' and hasattr(self, 'norm_consistency'):
                # Target view surface norm (depth estimaton) can only calculate on frame_id=0, since depth estimation on frame_id=0
                outputs[(f'surface_norm_vec{suffix}', 0, scale)] = self.surface_norm(cam_points)

                # Target view surface norm (pseudo depth of DA)
                for frame_id in self.frame_ids:
                    ref_depth_DA = inputs[('depth_multi_cam_DA', frame_id, scale)]    # bs,6,1,384,640
                    cam_points_DA = self.project.backproject_multi_cam(ref_invK, ref_depth_DA)
                    outputs[(f'surface_norm_vec_DA{suffix}', frame_id, scale)] = self.surface_norm(cam_points_DA)
            
            # Spatial surface norm consistency
            if depth_type == 'depth_spatial' and hasattr(self, 'sp_norm_consistency'):                        
                # Can only be implemented on frame_id = 0
                if self.sp_norm_consis_warp == 'sample':
                    for frame_id in [0]:
                        src_norm = outputs[('surface_norm_vec', 0, scale)]  # target view surface norm
                        outputs[(f'surface_norm_vec{suffix}', frame_id, scale)] = self.compute_spatial_warp_norm(
                            frame_id, scale, inputs, outputs, spt_rel_poses, src_norm)
            
            
            if hasattr(self, 'cam_height_coeff') and suffix == '':
                outputs[('ground', scale)] = self.cal_ground_mask(cam_points, outputs[('surface_norm_vec', scale)], inputs['mask'])
                outputs[('cam_height', scale)] = self.cal_cam_height(cam_points, outputs[('surface_norm_vec', scale)])
                outputs[('ground_DA', scale)] = self.cal_ground_mask(cam_points_DA, outputs[('surface_norm_vec_DA', 0, scale)], inputs['mask'])

            # 1. temporal
            for frame_id in self.frame_ids[1:]:
                spt_rel_pose = spt_rel_poses[('temporal', frame_id)]
                warped_img, warped_mask = self.get_virtual_image_multi_cam(
                    inputs[('color', frame_id, source_scale)], 
                    ref_mask,
                    ref_depth, 
                    ref_invK, 
                    inputs[('K', source_scale)],
                    spt_rel_pose,
                    img_warp_pad_mode='border',
                    cam_points=cam_points
                )
                self.build_cam_outputs(outputs, warped_img, warped_mask, f'color{suffix}', frame_id, scale)


            # 2. spatio [0] and spatio-temporal [-1, 1]
            if self.spatio and not self.spatio_temporal:
                frame_ids_use = [0]
            elif not self.spatio and self.spatio_temporal:
                frame_ids_use = [-1,1]
            elif self.spatio and self.spatio_temporal:
                frame_ids_use = self.frame_ids
            else:
                frame_ids_use = []
            
            for frame_id in frame_ids_use:
                overlap_img = torch.zeros_like(inputs[('color', frame_id, source_scale)])
                overlap_mask = torch.zeros_like(ref_mask)
                
                use_depth_consistency = hasattr(self, 'spatio_depth_consis') and frame_id == 0 and suffix != '_s'
                overlap_depth = torch.zeros_like(ref_depth) if use_depth_consistency else None
                
                overlap_depth_DA = torch.zeros_like(ref_depth) if use_depth_consistency and hasattr(self, 'sp_norm_consistency') else None
                overlap_mask_DA = torch.zeros_like(ref_mask) if use_depth_consistency and hasattr(self, 'sp_norm_consistency') else None
                
                for direction in ['left', 'right']:
                    
                    if frame_id == 0:
                        spt_rel_pose = spt_rel_poses[('spatio', direction)] # spatio_add_0 / spatio_add_1 / spatio_add_2
                    else:
                        spt_rel_pose = spt_rel_poses[('spatio_temporal', direction, frame_id)] # spatio_temporal_add_0 / spatio_temporal_add_1 / spatio_temporal_add_2
                
                    order = self.spatio_left_order if direction == 'left' else self.spatio_right_order
                    src_color = inputs[('color', frame_id, source_scale)][:, order, ...] # This should be 'source scale'
                    src_mask = ref_mask[:, order, ...]
                    src_K = ref_K[:, order, ...]
                    warped_img, warped_mask = self.get_virtual_image_multi_cam(
                        src_color, 
                        src_mask, 
                        ref_depth, 
                        ref_invK,
                        src_K,
                        spt_rel_pose, 
                        cam_points=cam_points
                    )
                        
                    overlap_img += warped_img
                    overlap_mask += warped_mask

                    # 3. Depth consistency
                    if use_depth_consistency and frame_id == 0 and suffix != '_s':
                        src_depth = ref_depth[:, order, ...]
                        src_invK = ref_invK[:, order, ...]
                        src_depth_tar_view = self.project.transform_depth_multi_cam(
                            src_depth,
                            torch.linalg.inv(spt_rel_pose),
                            src_invK,
                            ref_K
                        )[:, :, 2:]
                        warped_depth, warped_mask = self.get_virtual_image_multi_cam(
                            src_depth_tar_view, 
                            src_mask, 
                            ref_depth,
                            ref_invK, 
                            src_K, 
                            spt_rel_pose, 
                        )
                        overlap_depth = overlap_depth + warped_depth
                    
                    
                    if use_depth_consistency and frame_id == 0 and suffix != '_s' and hasattr(self, 'sp_norm_consistency'):
                        src_depth_DA = ref_depth_DA[:, order, ...]
                        src_invK = ref_invK[:, order, ...]
                        src_depth_tar_view_DA = self.project.transform_depth_multi_cam(
                            src_depth_DA,
                            torch.linalg.inv(spt_rel_pose),
                            src_invK,
                            ref_K
                        )[:, :, 2:]
                        warped_depth_DA, warped_mask_DA = self.get_virtual_image_multi_cam(
                            src_depth_tar_view_DA, 
                            src_mask, 
                            ref_depth,
                            ref_invK, 
                            src_K, 
                            spt_rel_pose, 
                        )
                        overlap_depth_DA = overlap_depth_DA + warped_depth_DA
                        overlap_mask_DA = overlap_mask_DA + warped_mask_DA

                self.build_cam_outputs(outputs, overlap_img, overlap_mask, f'overlap{suffix}', frame_id, scale, overlap_depth=overlap_depth)
                
                if hasattr(self, 'sp_norm_consistency'):
                    self.build_cam_outputs_DA(outputs, overlap_mask_DA, f'overlap_DA{suffix}', frame_id, scale, overlap_depth=overlap_depth_DA)


    def build_cam_outputs(self, outputs, warped_img, warped_mask, warp_mode, frame_id, scale, overlap_depth=None):
        outputs[(warp_mode, frame_id, scale)] = warped_img
        outputs[(warp_mode + '_mask', frame_id, scale)] = warped_mask
        if overlap_depth is not None:
            outputs[(warp_mode + '_depth', frame_id, scale)] = overlap_depth

    def build_cam_outputs_DA(self, outputs, warped_mask, warp_mode, frame_id, scale, overlap_depth=None):
        outputs[(warp_mode + '_mask', frame_id, scale)] = warped_mask
        if overlap_depth is not None:
            outputs[(warp_mode + '_depth', frame_id, scale)] = overlap_depth


    def surface_norm_like_photo(self, inputs, outputs, spt_rel_poses):
        source_scale = 0
        inv_K = inputs[('inv_K', source_scale)]  # bs,6,4,4
        K = inputs[('K', source_scale)]
        mask = inputs['mask']
        ref_depth = torch.concat([outputs[('cam', i)][('depth', source_scale)].unsqueeze(1) for i in range(self.num_cams)], dim=1)  # bs,6,1,384,640
        cam_points = self.project.backproject_multi_cam(inv_K, ref_depth)
        
        # All deal with surface normal of pseudo depth of DA, only implemented on scale=0
        # 1. temporal
        for frame_id in self.frame_ids[1:]:
            if self.norm_like_photo_warp == 'warp_DA_sample':
                warp_norm, _ = self.get_virtual_image_multi_cam(
                    outputs[('surface_norm_vec_DA', frame_id, source_scale)], 
                    mask,
                    ref_depth, 
                    inv_K, 
                    K,
                    spt_rel_poses[('temporal', frame_id)],
                    img_warp_pad_mode='border',
                    cam_points=cam_points
                )
                rotation = spt_rel_poses[('temporal', frame_id)][..., :3, :3]
                bs, num_cams, _, h, w = warp_norm.shape
                warp_norm = rotation.transpose(2,3) @ warp_norm.reshape(bs, num_cams, 3, -1)
                warp_norm = warp_norm.reshape(bs, num_cams, 3, h, w)
            
            outputs[('surface_norm_vec_DA_sample', frame_id, 0)] = warp_norm    # bs,num_cams,3,h,w
            

            
        # 2. spatial
        if 'sp' in self.norm_like_photo_context:
            frame_ids_use = [0] if 'sp_tp' not in self.norm_like_photo_context else self.frame_ids

            for frame_id in frame_ids_use:
                overlap_norm = torch.zeros_like(inputs[('color', frame_id, source_scale)])

                for direction in ['left', 'right']:
                    if frame_id == 0:
                        spt_rel_pose = spt_rel_poses[('spatio', direction)] # spatio_add_0 / spatio_add_1 / spatio_add_2
                    else:
                        spt_rel_pose = spt_rel_poses[('spatio_temporal', direction, frame_id)] # spatio_temporal_add_0 / spatio_temporal_add_1 / spatio_temporal_add_2
                    order = self.spatio_left_order if direction == 'left' else self.spatio_right_order

                    if self.norm_like_photo_warp == 'warp_DA_sample':
                        src_norm = outputs[('surface_norm_vec_DA', frame_id, source_scale)][:, order, ...]
                        warp_norm, _ = self.get_virtual_image_multi_cam(
                            src_norm,
                            mask[:, order, ...], 
                            ref_depth, 
                            inv_K,
                            K[:, order, ...],
                            spt_rel_pose, 
                            cam_points=cam_points
                        )
                        rotation = spt_rel_pose[..., :3, :3]
                        bs, num_cams, _, h, w = warp_norm.shape
                        warp_norm = rotation.transpose(2,3) @ warp_norm.reshape(bs, num_cams, 3, -1)
                        warp_norm = warp_norm.reshape(bs, num_cams, 3, h, w)
                    
                    overlap_norm += warp_norm
                    
                outputs[('surface_norm_vec_DA_overlap_sample', frame_id, 0)] = overlap_norm

    def forward(self, inputs, outputs, spt_rel_poses):        
        if hasattr(self, 'smooth_consistency') or hasattr(self, 'norm_consistency') or hasattr(self, 'sp_norm_consistency'):
            self.get_gt_depth_DA(inputs)
        
        self.forward_depth(inputs, outputs, spt_rel_poses, depth_type='depth')
        
        if hasattr(self, 'sp_depth_recon_con') or hasattr(self, 'sp_norm_consistency'):
            self.forward_depth(inputs, outputs, spt_rel_poses, depth_type='depth_spatial')
        
        if hasattr(self, 'norm_like_photo'):
            self.surface_norm_like_photo(inputs, outputs, spt_rel_poses)