import torch
from .geometry_util import vec_to_matrix, vec_to_matrix_R

class Pose:
    def __init__(self, cfg):
        self.read_config(cfg)
        self.num_cams = len(self.cameras)
        self.spatio_order = ['front' for _ in range(5)] + ['rear' for _ in range(5)]
        
    def read_config(self, cfg):    
        for attr in cfg.keys(): 
            for k, v in cfg[attr].items():
                setattr(self, k, v)


    def compute_pose(self, net, inputs):
        pose_model_master, pose_model_slave = self.pose_model[0], self.pose_model[1]
        # ['joint', 'joint'] / ['joint_camera_6', 'joint_camera_4'] / ['camera_6', 'camera_4']
        if (pose_model_master in self.cameras and pose_model_slave in self.cameras) or ('joint' in pose_model_master and 'joint' in pose_model_slave):
            pose = {}
            pose_master = self.get_single_pose(net, inputs, pose_model_master, 'master')
            pose_master = self.distribute_pose(pose_master, inputs['extrinsics'], inputs['extrinsics_inv'], pose_model_master, 'master')
            pose.update(pose_master)
            
            pose_slave = self.get_single_pose(net, inputs, pose_model_slave, 'slave')
            pose_slave = self.distribute_pose(pose_slave, inputs['extrinsics'], inputs['extrinsics_inv'], pose_model_slave, 'slave')
            pose.update(pose_slave)
            
        return pose

    def cal_extrinsics(self, inputs, pose):
        
        for f_i in self.frame_ids[1:]:
            lidar_front_pose, lidar_rear_pose = [], []
        
            for cam_idx in range(len(self.cameras)):
                cam_pose = pose[('cam', cam_idx)]['cam_T_cam', 0, f_i].float()
                ext = inputs['extrinsics'][:, cam_idx, ...]
                ext_inv = inputs['extrinsics_inv'][:, cam_idx, ...]
                lidar_T = ext @ cam_pose @ ext_inv
                
                if cam_idx < 5:
                    lidar_front_pose.append(lidar_T)
                else:
                    lidar_rear_pose.append(lidar_T)
            
            pose[('lidar_T_front', 0, f_i)] = torch.cat(lidar_front_pose, dim=1).mean(1)
            pose[('lidar_T_rear', 0, f_i)] = torch.cat(lidar_rear_pose, dim=1).mean(1)
        
        return pose
                
                
    def get_single_pose(self, net, inputs, cam, vehicle_name=None):
        """
        This function computes pose for a single camera.
        """
        output = {}
        for f_i in self.frame_ids[1:]:
            # To maintain ordering we always pass frames in temporal order
            frame_ids = [-1, 0] if f_i < 0 else [0, 1]
            axisangle, translation = net(inputs, frame_ids, cam, vehicle_name)
            output[('cam_T_cam', 0, f_i)] = vec_to_matrix(axisangle[:, 0], translation[:, 0], invert=(f_i < 0))
        return output
        
    
    def distribute_pose(self, poses, exts, exts_inv, pose_model, vehicle_name=None):
        if vehicle_name == "master":
            cameras_list = self.cameras[:5]
            exts_use = exts[:, :5, ...]
            exts_inv_use = exts_inv[:, :5, ...]
        elif vehicle_name == "slave":
            cameras_list = self.cameras[5:]
            exts_use = exts[:, 5:, ...]
            exts_inv_use = exts_inv[:, 5:, ...]
        
        outputs = {}
        
        for cam in range(len(cameras_list)):
            outputs[('cam', cam)] = {}
                
        # camera_5
        if 'joint' not in pose_model:
            cam_idx = cameras_list.index(pose_model)
            
        # joint/joint_camera_5
        else:
            pose_model_split = pose_model.split('_')
            if len(pose_model_split) == 1:
                cam_idx = None
            else:
                cam_idx = cameras_list.index(pose_model.split('joint_')[-1])

        # camera_5 / joint_camera_5
        if cam_idx != None:
            ref_ext = exts_use[:, cam_idx, ...]
            ref_ext_inv = exts_inv_use[:, cam_idx, ...]
            
            for f_i in self.frame_ids[1:]:
                ref_T = poses['cam_T_cam', 0, f_i].float()
                lidar_T = ref_ext @ ref_T @ ref_ext_inv
                
                if vehicle_name != None:
                    if vehicle_name == 'master':
                        outputs[('lidar_T_front', 0, f_i)] = lidar_T
                    elif vehicle_name == 'slave':
                        outputs[('lidar_T_rear', 0, f_i)] = lidar_T
                
                for cam in range(len(cameras_list)):
                    cur_ext = exts_use[:, cam, ...]
                    cur_ext_inv = exts_inv_use[:, cam, ...]
                    cur_T = cur_ext_inv @ lidar_T @ cur_ext
                    outputs[('cam', cam)][('cam_T_cam', 0, f_i)] = cur_T
        
        # joint
        else:
            for f_i in self.frame_ids[1:]:
                lidar_T = poses['cam_T_cam', 0, f_i].float()
                
                if vehicle_name != None:
                    if vehicle_name == 'master':
                        outputs[('lidar_T_front', 0, f_i)] = lidar_T
                    elif vehicle_name == 'slave':
                        outputs[('lidar_T_rear', 0, f_i)] = lidar_T
                
                for cam in range(len(cameras_list)):
                    cur_ext = exts_use[:, cam, ...]
                    cur_ext_inv = exts_inv_use[:, cam, ...]                
                    cur_T = cur_ext_inv @ lidar_T @ cur_ext
                    outputs[('cam', cam)][('cam_T_cam', 0, f_i)] = cur_T      
        
        if vehicle_name == 'slave':
            _outputs = {}
            for key, value in outputs.items():
                if 'cam' in key:
                    _outputs[('cam', key[1] + 5)] = value
                else:
                    _outputs[key] = value
            return _outputs
        else:    
            return outputs    

    
    def check_front_rear(self, order):
        result = ['front' if x < 5 else 'rear' for x in order]
        return result


    def compute_pose_s_st(self, order, frame_id, inputs, outputs, dual=False):
        cur_ext_inv = inputs['extrinsics_inv'][:, order, ...].clone()
        ref_ext = inputs['extrinsics'].clone()
        
        # When using dual vehicle
        if dual:
            order_check_list = self.check_front_rear(order)
            assert len(order_check_list) == len(self.spatio_order), "Should have same length."
            index_not_same = [i for i in range(len(order_check_list)) if order_check_list[i] != self.spatio_order[i]]
            
            if index_not_same:
                for idx_diff in index_not_same:
                    
                    # target at front (L1), source at rear (L2)
                    # project 3D point from target to rear, use transformation inv(T_L2_L1)
                    if self.spatio_order[idx_diff] == 'front' and order_check_list[idx_diff] == 'rear':     
                        T_transform = torch.linalg.inv(inputs[('T_L2_L1', 0)])
                    
                    # target at rear (L2), source at rear (L1)
                    # project 3D point from rear to front, use transformation T_L2_L1              
                    elif self.spatio_order[idx_diff] == 'rear' and order_check_list[idx_diff] == 'front':
                        T_transform = inputs[('T_L2_L1', 0)]
                            
                    ref_ext_idx = ref_ext[:, idx_diff, ...].clone() # Avoid inplace operation with this
                    ref_ext[:, idx_diff, ...] = T_transform @ ref_ext_idx
        
        if frame_id == 0:
            return cur_ext_inv @ ref_ext
        else:
            cam_T_cam = torch.stack([outputs[('cam', i)][('cam_T_cam', 0, frame_id)] for i in range(self.num_cams)], dim=1)
            cam_T_cam = cam_T_cam[:, order, ...]
            return cam_T_cam @ cur_ext_inv @ ref_ext


    def compute_each_relative_cam_poses(self, inputs, outputs):

        orders = {'left': self.spatio_left_order, 'right': self.spatio_right_order}

        self.add_0 = hasattr(self, 'spatio_left_order_add_0') and hasattr(self, 'spatio_right_order_add_0')
        if self.add_0:
            add_0_orders = {'left': self.spatio_left_order_add_0, 'right': self.spatio_right_order_add_0}
        
        self.add_1 = hasattr(self, 'spatio_left_order_add_1') and hasattr(self, 'spatio_right_order_add_1')
        if self.add_1:
            add_1_orders = {'left': self.spatio_left_order_add_1, 'right': self.spatio_right_order_add_1}
        
        self.add_2 = hasattr(self, 'spatio_left_order_add_2') and hasattr(self, 'spatio_right_order_add_2')
        if self.add_2:
            add_2_orders = {'left': self.spatio_left_order_add_2, 'right': self.spatio_right_order_add_2}
                        
        results = {}
        
        # 1. Temporal
        for frame_id in self.frame_ids[1:]:            
            results[('temporal', frame_id)] = torch.stack(
                [outputs[('cam', i)][('cam_T_cam', 0, frame_id)] for i in range(self.num_cams)], dim=1)
        
        # 2. Spatial and Spatial-temporal
        frame_ids_use = []
        if self.spatio and not self.spatio_temporal:
            frame_ids_use = [0]
        elif not self.spatio and self.spatio_temporal:
            frame_ids_use = [-1, 1]
        elif self.spatio and self.spatio_temporal:
            frame_ids_use = self.frame_ids
        
        for frame_id in frame_ids_use:
            for direction in ['left', 'right']:
                key = ('spatio', direction) if frame_id == 0 else ('spatio_temporal', direction, frame_id)
                results[key] = self.compute_pose_s_st(orders[direction], frame_id, inputs, outputs, self.dataset=='lcv_dual_exp')

                if self.add_0:
                    key = ('spatio_add_0', direction) if frame_id == 0 else ('spatio_temporal_add_0', direction, frame_id)
                    results[key] = self.compute_pose_s_st(add_0_orders[direction], frame_id, inputs, outputs, self.dataset=='lcv_dual_exp')
                
                if self.add_1:
                    key = ('spatio_add_1', direction) if frame_id == 0 else ('spatio_temporal_add_1', direction, frame_id)
                    results[key] = self.compute_pose_s_st(add_1_orders[direction], frame_id, inputs, outputs, self.dataset=='lcv_dual_exp')
                
                if self.add_2:
                    key = ('spatio_add_2', direction) if frame_id == 0 else ('spatio_temporal_add_2', direction, frame_id)
                    results[key] = self.compute_pose_s_st(add_2_orders[direction], frame_id, inputs, outputs, self.dataset=='lcv_dual_exp')

        return results