#ifndef NEUROPAIN_CORE_H
#define NEUROPAIN_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Set process-wide tuned OpenMP thread count for all worker threads (prevents ORT/OpenMP oversubscription).
 */
void neuropain_core_set_max_threads(int threads);

/**
 * Query OpenMP CPU C core capabilities (returns active OpenMP max thread count).
 */
int neuropain_core_get_info(char* out_buf, int buf_size);

/**
 * Aspect-ratio-corrected 478-landmark 3D projection + radial Z-axis cheek-puff (cheekPuff)
 * inflation + Depth Anything V2 ROI-clamped normal displacement.
 *
 * landmarks_in : [n_verts * 3] float32 normalized MediaPipe (x, y, z)
 * depth_map    : optional [depth_h * depth_w] float32 in [0..1] (pass NULL if unavailable)
 * crop_bounds  : optional [4] float32 [u0, v0, u1, v1] matching depth_map crop
 * out_pos      : [n_verts * 3] float32 output metric 3D positions
 */
int compute_3d_face_geometry(
    const float* landmarks_in,
    int n_verts,
    float video_aspect,
    float z_depth_gain,
    float cheek_puff,
    float cheek_squint_l,
    float cheek_squint_r,
    float mouth_pucker,
    const float* depth_map,
    int depth_h,
    int depth_w,
    float depth_strength,
    const float* crop_bounds,
    float* out_pos
);

/**
 * Edge/contour-preserving Taubin-Laplacian mesh smoothing + OpenMP smooth vertex normals.
 *
 * positions      : [n_verts * 3] float32 (modified in place)
 * adj_offsets    : [n_verts + 1] uint32 CSR offsets
 * adj_neighbors  : [adj_offsets[n_verts]] uint32 CSR neighbor indices
 * vertex_weights : [n_verts] float32 per-vertex smoothing weight (0..1)
 * triangles      : [n_tris * 3] uint32 triangle vertex indices
 * out_normals    : [n_verts * 3] float32 unit outward vertex normals
 */
int laplacian_smooth_and_normals(
    float* positions,
    int n_verts,
    const uint32_t* adj_offsets,
    const uint32_t* adj_neighbors,
    const float* vertex_weights,
    const uint32_t* triangles,
    int n_tris,
    int passes,
    float lambda_val,
    float* out_normals
);

/**
 * Compute anatomical 3D ear alignment anchored to TMJ plane + ear-to-TMJ mm distance,
 * asymmetry %, inter-auricular tilt (deg), head posture shift %, and 8-D ear biometric cue.
 *
 * out_metrics[16]:
 *   0: left_ear_to_tmj_mm
 *   1: right_ear_to_tmj_mm
 *   2: ear_to_tmj_asymmetry_pct
 *   3: inter_auricular_tilt_deg
 *   4: head_posture_shift_pct
 *   5: ear_height_ratio
 *   6: chin_deviation_mm
 *   7: chin_deviation_pct
 *   8..10: right_ear_anchor_xyz (metric 3D)
 *  11..13: left_ear_anchor_xyz (metric 3D)
 *  14: anatomical_ear_height_scale
 *  15: status_code (0=balanced, 1=mild_tilt, 2=asymmetric)
 */
int compute_ear_and_tmj_metrics(
    const float* landmarks_in,
    int n_verts,
    float video_aspect,
    float* out_metrics,
    float* out_ear_sig8
);

/**
 * SIMD + OpenMP batch cosine similarity for Face ID embeddings (128-D SFace / 512-D ArcFace).
 *
 * query      : [dim] float32
 * gallery    : [count * dim] contiguous float32
 * out_scores : [count] float32 cosine similarities in [-1..1]
 */
int fast_cosine_similarity_batch(
    const float* query,
    const float* gallery,
    int count,
    int dim,
    float* out_scores
);

/**
 * OpenMP CPU fallback for CUDA depth_to_normal_cuda_kernel.
 * Computes 3x3 Sobel gradients on normalized depth [H x W] and packs Three.js tangent-space
 * RGB normals (-dx * strength, +dy * strength, 1.0) into uint8 [H x W x 3].
 */
int depth_to_normal_cpu(
    const float* depth_map,
    int height,
    int width,
    float strength,
    uint8_t* out_normal_rgb
);

/**
 * OpenMP CPU fallback for CUDA skin_rgb_roi_bilateral_kernel.
 * Runs edge-preserving 5x5 bilateral filtering on face ROI RGB & depth without background spikes,
 * and computes robust mean skin RGB [0..255] inside the inner face ROI.
 */
int skin_rgb_roi_bilateral_cpu(
    const uint8_t* rgb_in,
    const float* depth_in,
    int height,
    int width,
    const int* roi_box,
    float sigma_space,
    float sigma_color,
    uint8_t* rgb_out,
    float* depth_out,
    float* out_skin_rgb3
);

#ifdef __cplusplus
}
#endif

#endif /* NEUROPAIN_CORE_H */
