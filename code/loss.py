from .base_loss import BaseLoss
import torch

class MultiCamLoss(BaseLoss):
    def __init__(self, cfg, rank):
        super(MultiCamLoss, self).__init__(cfg, rank)

    def forward(self, inputs, outputs):
        loss_dict = {}
        cam_loss = 0.
        
        torch.autograd.set_detect_anomaly(True)

        for scale in self.scales:
            
            if hasattr(self, 'smooth_consistency'):
                smooth_consistency_loss = self.compute_smooth_consistency(inputs, outputs, scale)
                cam_loss = cam_loss + self.smooth_consistency * smooth_consistency_loss
            
            if hasattr(self, 'norm_consistency'):
                surface_norm_consistency_loss = self.compute_norm_consistency(inputs, outputs, scale)
                cam_loss = cam_loss + self.norm_consistency * surface_norm_consistency_loss
            
            if hasattr(self, 'cam_height_coeff'):
                cam_height_loss = self.cam_height_loss(inputs, outputs, scale)
                cam_loss = cam_loss + self.cam_height_coeff * cam_height_loss

            reprojection_loss = self.compute_reproj_loss_multi_cam(inputs, outputs, scale)
            cam_loss = cam_loss + reprojection_loss
            smooth_loss = self.compute_smooth_loss_multi_cam(inputs, outputs, scale)
            cam_loss = cam_loss + self.disparity_smoothness * smooth_loss / (2 ** scale)
            
            if self.spatio:
                spatio_loss = self.compute_spatio_loss_multi_cam(inputs, outputs, scale)
                cam_loss = cam_loss + self.spatio_coeff * spatio_loss
            
            if self.spatio_temporal:
                spatio_tempo_loss = self.compute_spatio_tempo_loss_multi_cam(inputs, outputs, scale)
                cam_loss = cam_loss + self.spatio_tempo_coeff * spatio_tempo_loss
                
            if self.sp_tp_recon_con:
                sp_tp_recon_con_loss = self.compute_sp_tp_recon_con_loss_multi_cam(inputs, outputs, scale)
                cam_loss = cam_loss + self.sp_tp_recon_con_loss_coeff * sp_tp_recon_con_loss
            
            if self.spatio_depth_consis:
                spatial_depth_consistency_loss = self.compute_spatial_depth_consistency_loss_multi_cam(inputs, outputs, scale)
                cam_loss = cam_loss + self.spatial_depth_consistency_loss_coeff * spatial_depth_consistency_loss

            if hasattr(self, 'sp_norm_consistency'):
                sp_surface_norm_consistency_loss = self.compute_norm_consistency_sp(inputs, outputs, scale)
                cam_loss = cam_loss + self.sp_norm_consistency * sp_surface_norm_consistency_loss
            
            if hasattr(self, 'norm_like_photo'):
                norm_like_photo_losses = self.compute_norm_consis_like_photo(inputs, outputs, scale)
                norm_like_photo_loss = sum(w * l for w, l in zip(self.norm_like_photo, norm_like_photo_losses))
                cam_loss = cam_loss + norm_like_photo_loss
            
            # --------------------  Use spatial depth to construct losses --------------------
            if self.sp_depth_recon_con:
                sp_reprojection_loss = self.compute_reproj_loss_multi_cam(inputs, outputs, scale, '_s')
                cam_loss = cam_loss + self.sp_depth_recon_con_loss_coeff * sp_reprojection_loss
                
                if self.spatio:
                    sp_spatio_loss = self.compute_spatio_loss_multi_cam(inputs, outputs, scale, '_s')
                    cam_loss = cam_loss + self.sp_depth_recon_con_loss_coeff * self.spatio_coeff * sp_spatio_loss
                
                if self.spatio_temporal:
                    sp_spatio_tempo_loss = self.compute_spatio_tempo_loss_multi_cam(inputs, outputs, scale, '_s')
                    cam_loss = cam_loss + self.sp_depth_recon_con_loss_coeff * self.spatio_tempo_coeff * sp_spatio_tempo_loss
                    
                if self.sp_tp_recon_con:
                    sp_sp_tp_recon_con_loss = self.compute_sp_tp_recon_con_loss_multi_cam(inputs, outputs, scale, '_s')
                    cam_loss = cam_loss + self.sp_depth_recon_con_loss_coeff * self.sp_tp_recon_con_loss_coeff * sp_sp_tp_recon_con_loss   
    
            # -------------------------------------------------------------------------------             
            
            if scale == 0:  # Only record loss at scale=0.
                loss_dict['loss/reproj_loss'] = reprojection_loss.item()
                loss_dict['loss/smooth'] = smooth_loss.item()
                
                if hasattr(self, 'smooth_consistency'):
                    loss_dict['loss/smooth_consis'] = smooth_consistency_loss.item()
                if hasattr(self, 'norm_consistency'):
                    loss_dict['loss/norm_consis'] = surface_norm_consistency_loss.item()
                if hasattr(self, 'cam_height_coeff'):
                    loss_dict['loss/cam_height'] = cam_height_loss.item()

                if hasattr(self, 'sp_norm_consistency'):
                    loss_dict['loss_s/sp_norm_consis'] = sp_surface_norm_consistency_loss.item()
                    
                if hasattr(self, 'norm_like_photo'):  
                    loss_dict['loss/norm_like_photo'] = norm_like_photo_loss.item()
                    loss_dict['loss_norm_like_photo/tp'] = norm_like_photo_losses[0].item()
                    loss_dict['loss_norm_like_photo/sp'] = norm_like_photo_losses[1].item()
                    loss_dict['loss_norm_like_photo/sp_tp'] = norm_like_photo_losses[2].item()
                    loss_dict['loss_norm_like_photo/mvrc'] = norm_like_photo_losses[3].item()
                    
                
                if self.spatio:
                    loss_dict['loss/spatio_loss'] = spatio_loss.item()
                if self.spatio_temporal:
                    loss_dict['loss/spatio_tempo_loss'] = spatio_tempo_loss.item()
                if self.sp_tp_recon_con:
                    loss_dict['loss/sp_tp_recon_con_loss'] = sp_tp_recon_con_loss.item()
                if self.spatio_depth_consis:
                    loss_dict['loss/spatial_depth_consistency_loss'] = spatial_depth_consistency_loss.item()
                

                # --------------------  Use spatial depth to construct losses --------------------
                if self.sp_depth_recon_con:
                    loss_dict['loss_s/reproj_loss'] = sp_reprojection_loss.item()
                    if self.spatio:
                        loss_dict['loss_s/spatio_loss'] = sp_spatio_loss.item()
                    if self.spatio_temporal:
                        loss_dict['loss_s/spatio_tempo_loss'] = sp_spatio_tempo_loss.item()
                    if self.sp_tp_recon_con:
                        loss_dict['loss_s/sp_tp_recon_con_loss'] = sp_sp_tp_recon_con_loss.item()
                # -------------------------------------------------------------------------------

        cam_loss = cam_loss / len(self.scales)

        if self.vehicle_pose_consis:
            vehicle_pose_consis_loss = self.cross_vehicle_pose_consistency(inputs, outputs)
            cam_loss += self.vehicle_pose_consis_coeff * vehicle_pose_consis_loss
            loss_dict['loss/vehicle_consis_loss'] = vehicle_pose_consis_loss.item()
        
        return cam_loss, loss_dict