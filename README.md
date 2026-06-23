# Cross-Vehicle Geometry Consistency for Self-Supervised Surround Depth Estimation on Articulated Vehicles

<p align="center">
  <a href="https://arxiv.org/abs/2604.02639"><img src="https://img.shields.io/badge/arXiv-2601.05839-b31b1b.svg" alt="arXiv"></a>
</p>


> **Self-supervised surround depth estimation** on two articulated vehicles via cross-vehicle geometry consistency, surface normal consistency, camera height regularization, and cross-vehicle pose consistency.
<p align="center">
  <img src="gif/abstract.png" width="90%" alt="Surround depth estimation visualization with LiDAR point clouds"/>
</p>


## 🎥 Visualizations

### Surround Depth Estimation

<p align="center">
  <img src="gif/output.gif" width="90%" alt="Surround depth estimation visualization with LiDAR point clouds"/>
</p>

**Surround depth estimation** results with point cloud visualization from two LiDARs. Our method produces dense, scale-aware depth maps across all surrounding views, while maintaining consistency in the overlapping regions between the two articulated vehicles.

### Experimental Platform & Preliminary Experiments

<p align="center">
  <img src="gif/exp.gif" width="70%" alt="Experimental data collection platform and preliminary experiments"/>
</p>

Our **data collection platform** (two articulated vehicles equipped with multiple cameras and two LiDARs) and preliminary experimental setups (sped up for presentation).

---

## 🗂 Code Reference

> ⭐️ **Note:** Currently, only key code related to the core loss functions is open-sourced. The full training pipeline, pretrained weights, and part of the dataset will be released soon.

Our framework is built upon the open-source implementations of [CVCDepth](https://github.com/denyingmxd/CVCDepth), [MonoViT](https://github.com/zxcqlf/MonoViT), [VFDepth](https://github.com/Depth-Estimation/VFDepth), and [Monodepth2](https://github.com/nianticlabs/monodepth2). Below we provide part of our implementation scripts related to the key loss functions for your reference.

### Mapping from Paper Sections to Code

| Paper Section | Description | Key Functions | File |
|:---|:---|---|:---:|
| **§4.1** | Cross-vehicle spatial context enrichment | `compute_each_relative_cam_poses` <br> `compute_pose_s_st` | [articu_pose.py](code/articu_pose.py) <br> [view_rendering.py](code/view_rendering.py) |
| **§4.2** | Cross-view surface normal consistency | `surface_norm_like_photo` <br> `compute_norm_consis_like_photo` <br> `compute_norm_consistency_sp` | [view_rendering.py](code/view_rendering.py) <br> [base_loss.py](code/base_loss.py) <br> [base_loss.py](code/base_loss.py) |
| **§4.3** | Ground plane-aware camera height regularization | `cal_ground_mask` <br> `cal_cam_height` <br> `cam_height_loss` | [view_rendering.py](code/view_rendering.py) <br> [view_rendering.py](code/view_rendering.py) <br> [base_loss.py](code/base_loss.py) |
| **§4.4** | Pose estimation & cross-vehicle pose consistency | `cross_vehicle_pose_consistency` | [base_loss.py](code/base_loss.py) |
| — | All loss composition | `MultiCamLoss.forward` | [loss.py](code/loss.py) |

### File Overview

| File | Description |
|:---|:---|
| [loss.py](code/loss.py) | **Main loss class** (`MultiCamLoss`) that composes all loss terms (reprojection, smoothness, spatial, spatio-temporal, surface normal, camera height, and cross-vehicle pose consistency). |
| [base_loss.py](code/base_loss.py) | **Base loss implementations** including photometric reprojection, edge-aware smoothness, spatial/spatio-temporal consistency, depth consistency, surface normal consistency, camera height loss, and cross-vehicle pose consistency. |
| [view_rendering.py](code/view_rendering.py) | **View rendering & warping pipeline** — depth-to-image warping, spatial/spatio-temporal overlap rendering, surface normal estimation, ground mask computation, and camera height calculation. |
| [articu_pose.py](code/articu_pose.py) | **Articulated vehicle pose** — cross-vehicle relative pose computation, spatial/spatio-temporal pose estimation for multi-camera setups on articulated vehicles. |
| [surface_norm.py](code/surface_norm.py) | **Surface normal estimation** from 3D camera points using local neighborhood cross-product and sign alignment. |

---

## 🔗 References

- [CVCDepth](https://github.com/denyingmxd/CVCDepth)
- [SurroundDepth](https://github.com/weiyithu/SurroundDepth)
- [MonoViT](https://github.com/zxcqlf/MonoViT)
- [VFDepth](https://github.com/Depth-Estimation/VFDepth)
- [Monodepth2](https://github.com/nianticlabs/monodepth2)
