import torch.nn as nn
import torch
import torch.nn.functional as F
from .loss_util import (compute_photometric_loss_multi_cam, compute_auto_masks_multi_cam,
                        compute_edg_smooth_loss_multi_cam, compute_edg_smooth_loss_masked_multi_cam,
                        compute_masked_loss_multi_cam, compute_masked_edg_smooth_loss)
from pytorch3d.transforms import matrix_to_euler_angles
_EPSILON = 0.00001


class BaseLoss(nn.Module):
    def __init__(self, cfg, rank):
        super().__init__()
        self.rank = rank
        self.init_weights(cfg)
        self.init_attrib(cfg)
        self.cfg = cfg
        self.num_cams = len(self.cfg['data']['cameras'])
        
    def init_weights(self, cfg):
        for attr in cfg.keys(): 
            if attr == 'loss':
                for k, v in cfg[attr].items():
                    setattr(self, k, v)
                    
    def init_attrib(self, cfg):
        for attr in cfg.keys():
            for k, v in cfg[attr].items():
                setattr(self, k, v)
                

    def compute_reproj_loss_multi_cam(self, inputs, outputs, scale, suffix=''):
        """
        This function computes reprojection loss using auto mask.
        """
        reprojection_losses = []
        for frame_id in self.frame_ids[1:]:
            reproj_loss_args = {
                'pred': outputs[(f"color{suffix}", frame_id, scale)],
                'target': inputs[('color', 0, 0)]
            }
            reprojection_losses.append(compute_photometric_loss_multi_cam(**reproj_loss_args))

        reprojection_losses = torch.cat(reprojection_losses, 2)
        reprojection_loss, _ = torch.min(reprojection_losses, dim=2, keepdim=True)

        identity_reprojection_losses = []
        for frame_id in self.frame_ids[1:]:
            identity_reproj_loss_args = {
                'pred': inputs[('color', frame_id, 0)],
                'target': inputs[('color', 0, 0)]
            }
            identity_reprojection_losses.append(compute_photometric_loss_multi_cam(**identity_reproj_loss_args))

        identity_reprojection_losses = torch.cat(identity_reprojection_losses, 2)
        identity_reprojection_loss, _ = torch.min(identity_reprojection_losses, dim=2, keepdim=True)

        # find minimum losses
        reprojection_auto_mask = compute_auto_masks_multi_cam(reprojection_loss, identity_reprojection_loss)
        
        if suffix != '_s':
            reprojection_auto_mask = reprojection_auto_mask * inputs['mask']
        else:
            reprojection_auto_mask = reprojection_auto_mask * (inputs['mask'] * outputs[('overlap_mask', 0, scale)] * outputs[('overlap_s_mask', 0, scale)])

        outputs[(f"reproj{suffix}_mask", scale)] = reprojection_auto_mask

        return compute_masked_loss_multi_cam(reprojection_loss, reprojection_auto_mask)

    
    def compute_smooth_loss_multi_cam(self, inputs, outputs, scale):
        """
        This function computes edge-aware smoothness loss for the disparity map.
        """
        color = inputs[('color', 0, scale)]  # bs,6,3,384,640
        disp = torch.concat([outputs[('cam', i)][('disp', scale)].unsqueeze(1) for i in range(self.num_cams)], dim=1)  # bs,6,1,384,640
        mean_disp = disp.mean(-2, True).mean(-1, True)  # bs,6,1,1,1
        norm_disp = disp / (mean_disp + 1e-8)  # bs,6,1,384,640
        return compute_edg_smooth_loss_multi_cam(color, norm_disp)


    def compute_spatio_loss_multi_cam(self, inputs, outputs, scale, suffix=''):
        """
        This function computes spatial loss.
        """
        # self occlusion mask * overlap region mask
        spatio_mask = inputs['mask'] * outputs[('overlap_mask', 0, scale)]  # bs,6,1,384,640
        if suffix == '_s':
            spatio_mask = spatio_mask * outputs[('overlap_s_mask', 0, scale)]
            
        loss_args = {
            'pred': outputs[(f"overlap{suffix}", 0, scale)],
            'target': inputs[('color', 0, 0)]
        }
        spatio_loss = compute_photometric_loss_multi_cam(**loss_args)  # bs,6,1,384,640
        outputs[(f"overlap{suffix}_mask", 0, scale)] = spatio_mask
        return compute_masked_loss_multi_cam(spatio_loss, spatio_mask)


    def compute_spatio_tempo_loss_multi_cam(self, inputs, outputs, scale, suffix='') :
        """
        This function computes spatio-temporal loss.
        """
        spatio_tempo_losses = []
        spatio_tempo_masks = []
        
        for frame_id in self.frame_ids[1:]:
            pred_mask = inputs['mask'] * outputs[('overlap_mask', frame_id, scale)]  # bs,6,1,384,640
            pred_mask = pred_mask * outputs[('reproj_mask', scale)]  # bs,6,1,384,640
            
            if suffix == '_s':
                pred_mask = pred_mask * outputs[('overlap_s_mask', frame_id, scale)]
                pred_mask = pred_mask * outputs[('reproj_s_mask', scale)]
            
            loss_args = {
                'pred': outputs[(f"overlap{suffix}", frame_id, scale)],
                'target': inputs[('color', 0, 0)]
            }
            spatio_tempo_losses.append(compute_photometric_loss_multi_cam(**loss_args))
            spatio_tempo_masks.append(pred_mask)

        # concatenate losses and masks
        spatio_tempo_losses = torch.cat(spatio_tempo_losses, 2)  # bs,6,2,384,640
        spatio_tempo_masks = torch.cat(spatio_tempo_masks, 2)  # bs,6,2,384,640

        # for the loss, take minimum value between reprojection loss and identity loss(moving object)
        # for the mask, take maximum value between reprojection mask and overlap mask to apply losses on all the True values of masks.
        spatio_tempo_loss, reprojection_loss_min_index = torch.min(spatio_tempo_losses, dim=2, keepdim=True)  # bs,6,1,384,640
        spatio_tempo_mask, _ = torch.max(spatio_tempo_masks.float(), dim=2, keepdim=True)  # bs,6,1,384,640
        return compute_masked_loss_multi_cam(spatio_tempo_loss, spatio_tempo_mask)
    
    
    def compute_sp_tp_recon_con_loss_multi_cam(self, inputs, outputs, scale, suffix=''):
        sp_tp_recon_con_losses = []
        sp_tp_recon_con_masks = []

        for frame_id in self.frame_ids[1:]:
            pred_mask = inputs['mask']   # bs,6,1,384,640
            pred_mask = pred_mask * outputs[('reproj_mask', scale)]
            pred_mask = pred_mask * outputs[('overlap_mask', 0, scale)] * outputs[('overlap_mask', frame_id, scale)]
            
            if suffix == '_s':
                pred_mask = pred_mask * outputs[('reproj_s_mask', scale)]
                pred_mask = pred_mask * outputs[('overlap_s_mask', 0, scale)]

            loss_args = {
                'pred': outputs[(f"overlap{suffix}", frame_id, scale)],  # Obtained through sp_tp
                'target': outputs[(f"overlap{suffix}", 0, scale)],       # Obtained through sp only
            }
            sp_tp_recon_con_losses.append(compute_photometric_loss_multi_cam(**loss_args))
            sp_tp_recon_con_masks.append(pred_mask)

        # concatenate losses and masks
        sp_tp_recon_con_losses = torch.cat(sp_tp_recon_con_losses, 2)  # bs,6,2,384,640
        sp_tp_recon_con_masks = torch.cat(sp_tp_recon_con_masks, 2)  # bs,6,2,384,640

        # for the loss, take minimum value between reprojection loss and identity loss(moving object)
        # for the mask, take maximum value between reprojection mask and overlap mask to apply losses on all the True values of masks.
        sp_tp_recon_con_losses, reprojection_loss_min_index = torch.min(sp_tp_recon_con_losses, dim=2, keepdim=True)  # bs,6,1,384,640
        sp_tp_recon_con_masks, _ = torch.max(sp_tp_recon_con_masks.float(), dim=2, keepdim=True)  # bs,6,1,384,640
        return compute_masked_loss_multi_cam(sp_tp_recon_con_losses, sp_tp_recon_con_masks)

    
    def compute_spatial_depth_consistency_loss_multi_cam(self, inputs, outputs, scale):
        spatio_mask = inputs['mask'] * outputs[('overlap_mask', 0, scale)]  # bs,6,1,384,640
        loss_args = {
            'pred': outputs[('overlap_depth', 0, scale)],
            'target': outputs[('depth_multi_cam', scale)]   # Defined in view_rendering
        }
        spatio_depth_consistency_loss = torch.abs(loss_args['pred']-loss_args['target'])  # bs,6,1,384,640
        depth_con_mask = spatio_mask * (loss_args['pred'] > 0)  # bs,6,1,384,640
        return compute_masked_loss_multi_cam(spatio_depth_consistency_loss, depth_con_mask)



    def compute_smooth_consistency(self, inputs, outputs, scale):
        """
        This function computes edge-aware smoothness loss for the disparity map of prediction and DA.
        """
        
        def cal_grad(disp_map):
            grad_disp_x = (disp_map[..., :-1] - disp_map[..., 1:]) # .abs()  # bs,6,1,h,w-1
            grad_disp_y = (disp_map[..., :-1, :] - disp_map[..., 1:, :]) # .abs()  # bs,6,1,h-1,w       
            return grad_disp_x, grad_disp_y     

        bs, num_cams, _, H, W = inputs['mask'].shape
        mask = inputs['mask'].clone().reshape(bs*num_cams,1,H,W)
        h, w = self.height//(2**scale), self.width//(2**scale)
        mask_resized = F.interpolate(mask, (h,w), mode="bilinear", align_corners=True)
        mask_resized = mask_resized.reshape(bs, num_cams, 1, h, w)

        # ---------------- mean version ----------------
        disp = torch.concat([outputs[('cam', i)][('disp', scale)].unsqueeze(1) for i in range(self.num_cams)], dim=1)  # bs,6,1,h,w
        disp = disp * mask_resized
        mean_disp = disp.sum(dim=[-1,-2], keepdim=True)/mask_resized.sum(dim=[-1,-2], keepdim=True) # bs,6,1,1,1
        norm_disp = disp / (mean_disp + 1e-8)  # bs,6,1,384,640
        grad_disp_x, grad_disp_y = cal_grad(norm_disp)
        
        disp_DA = inputs[('disp_DA', 0, scale)] # bs,6,1,384,640
        disp_DA = disp_DA * mask_resized
        mean_disp_DA = disp_DA.sum(dim=[-1,-2], keepdim=True)/mask_resized.sum(dim=[-1,-2], keepdim=True) # bs,6,1,1,1
        norm_disp_DA = disp_DA / (mean_disp_DA + 1e-8)  # bs,6,1,384,640
        grad_disp_DA_x, grad_disp_DA_y = cal_grad(norm_disp_DA)        
        
        smooth_diff_x = torch.abs(grad_disp_x - grad_disp_DA_x) # bs,6,1,h,w-1
        smooth_diff_y = torch.abs(grad_disp_y - grad_disp_DA_y) # bs,6,1,h-1,w

        loss_x = compute_masked_loss_multi_cam(smooth_diff_x, mask_resized[..., :-1])
        loss_y = compute_masked_loss_multi_cam(smooth_diff_y, mask_resized[..., 1:, :])
        return loss_x + loss_y
    
    
    def norm_consis(self, loss_dict):
        inner_product = torch.sum(loss_dict['target'] * loss_dict['pred'], dim=2, keepdim=True)  # (bs,num_cam,1,h,w)    
        loss = 1.0 - torch.abs(inner_product)   # (bs,num_cam,1,h,w)
        return loss
    
    # Only compute this in target time
    def compute_norm_consistency(self, inputs, outputs, scale):
        loss_dict = {
            'target': outputs[('surface_norm_vec_DA', 0, 0)], # bs,num_cams, 3, h ,w,
            'pred': outputs[('surface_norm_vec', 0, scale)] # bs,num_cams, 3,h,w
        }
        loss = self.norm_consis(loss_dict)
        mask = inputs['mask']
        return compute_masked_loss_multi_cam(loss, mask)

    
    def compute_norm_consistency_sp(self, inputs, outputs, scale):
        loss_dict = {
            'target': outputs[('surface_norm_vec', 0, scale)], # bs,num_cams, 3, h ,w
            'pred': outputs[('surface_norm_vec_s', 0, scale)] # bs,num_cams, 3,h,w,
        }
        loss = self.norm_consis(loss_dict)
        mask = inputs['mask']
        mask = mask * outputs[('overlap_mask', 0, scale)]
        return compute_masked_loss_multi_cam(loss, mask)
    
    
    def compute_norm_consis_like_photo(self, inputs, outputs, scale):
        if self.norm_like_photo_target == 'estimation':
            loss_dict = {'target': outputs[('surface_norm_vec', 0, scale)]}
        elif self.norm_like_photo_target == 'DA':
            loss_dict = {'target': outputs[('surface_norm_vec_DA', 0, 0)]}
        
        all_loss = []
        
        for key in self.norm_like_photo_context:
            if key == 'tp':
                losses, masks = [], []
                for frame_idx in self.frame_ids[1:]:
                    loss_dict['pred'] = outputs[('surface_norm_vec_DA_sample', frame_idx, 0)]
                    loss = self.norm_consis(loss_dict)
                    mask = inputs['mask'] * outputs[('reproj_mask', scale)]
                    losses.append(loss)
                    masks.append(mask)
                losses = torch.cat(losses, 2) # (bs,num_cam,2,h,w)
                masks = torch.cat(masks, 2) # (bs,num_cam,2,h,w)
                loss_min, _ = torch.min(losses, dim=2, keepdim=True)  # bs,6,1,384,640
                mask_max, _ = torch.max(masks.float(), dim=2, keepdim=True)  # bs,6,1,384,640
                tp_loss = compute_masked_loss_multi_cam(loss_min, mask_max)
                all_loss.append(tp_loss)
        
            elif key == 'sp':
                loss_dict['pred'] = outputs[('surface_norm_vec_DA_overlap_sample', 0, 0)]
                loss = self.norm_consis(loss_dict)
                spatio_mask = inputs['mask'] * outputs[('overlap_mask', 0, scale)]  # bs,6,1,384,640
                sp_loss = compute_masked_loss_multi_cam(loss, spatio_mask)
                all_loss.append(sp_loss)
        
            elif key == 'sp_tp' or key == 'mvrc':
                losses, masks = [], []
                
                if key == 'mvrc':
                    loss_dict['target'] = outputs[('surface_norm_vec_DA_overlap_sample', 0, 0)]
                
                for frame_idx in self.frame_ids[1:]:
                    loss_dict['pred'] = outputs[('surface_norm_vec_DA_overlap_sample', frame_idx, 0)]
                    loss = self.norm_consis(loss_dict)
                    mask = inputs['mask'] * outputs[('reproj_mask', scale)] * outputs[('overlap_mask', frame_idx, scale)]
                    losses.append(loss)
                    masks.append(mask)
                losses = torch.cat(losses, 2) # (bs,num_cam,2,h,w)
                masks = torch.cat(masks, 2) # (bs,num_cam,2,h,w)
                loss_min, _ = torch.min(losses, dim=2, keepdim=True)  # bs,6,1,384,640
                mask_max, _ = torch.max(masks.float(), dim=2, keepdim=True)  # bs,6,1,384,640
                sp_tp_loss = compute_masked_loss_multi_cam(loss_min, mask_max)
                all_loss.append(sp_tp_loss)
            
        return all_loss
        

    def cam_height_loss(self, inputs, outputs, scale):
        cam_height_pred = outputs[('cam_height', scale)]
        mask = inputs['mask'] * outputs[('ground_DA', scale)]
        cam_height_diff = torch.abs(cam_height_pred - self.cam_height)
        cam_height_loss = compute_masked_loss_multi_cam(cam_height_diff, mask)
        return cam_height_loss

    def cross_vehicle_pose_consistency(self, inputs, outputs):
        rotation_loss = 0
        translation_loss = 0
        
        # T(L1->L1') T(L2->L1) = T(L2'->L1') T(L2->L2')
        for frame_id in self.cfg['training']['frame_ids'][1:]:
            left_part = outputs[('lidar_T_front', 0, frame_id)] @ inputs[('T_L2_L1', 0)]
            right_part = inputs[('T_L2_L1', frame_id)] @ outputs[('lidar_T_rear', 0, frame_id)]
            
            # Inverse version
            T_diff = torch.linalg.inv(left_part) @ right_part
            R_diff = T_diff[:, :3, :3] - torch.eye(3, device=left_part.device).unsqueeze(0)
            rotation_loss += torch.norm(R_diff, p='fro', dim=(1, 2)).mean()
            translation_loss += torch.norm(T_diff[:, :3, 3], p=2, dim=1).mean()
            
        total_loss = rotation_loss/2 * 10 + translation_loss/2
        
        return total_loss


    def forward(self, *args, **kwargs):
        raise NotImplementedError('Not implemented for BaseLoss')   