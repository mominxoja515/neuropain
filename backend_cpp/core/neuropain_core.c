#include "neuropain_core.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static inline float clampf_val(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline int clampi_val(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float dist3_metric(
    const float* lms,
    int ia,
    int ib,
    float aspect
) {
    const float dx = (lms[ia * 3 + 0] - lms[ib * 3 + 0]) * aspect;
    const float dy = (lms[ia * 3 + 1] - lms[ib * 3 + 1]);
    const float dz = (lms[ia * 3 + 2] - lms[ib * 3 + 2]) * aspect;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

static int g_tuned_omp_threads = 0;

void neuropain_core_set_max_threads(int threads) {
    g_tuned_omp_threads = threads > 0 ? threads : 1;
#ifdef _OPENMP
    omp_set_num_threads(g_tuned_omp_threads);
#endif
}

static inline int active_omp_threads(void) {
#ifdef _OPENMP
    if (g_tuned_omp_threads > 0) return g_tuned_omp_threads;
    return omp_get_max_threads();
#else
    return 1;
#endif
}

int neuropain_core_get_info(char* out_buf, int buf_size) {
    int threads = active_omp_threads();
    if (out_buf && buf_size > 0) {
        snprintf(
            out_buf,
            (size_t)buf_size,
            "libneuropain_core v1.0 (OpenMP=%d threads, AVX2/native C99)",
            threads
        );
    }
    return threads;
}

/* ============================================================================
 * 1. compute_3d_face_geometry
 *    Aspect-ratio-corrected 478-landmark 3D projection + radial Z-axis cheekPuff
 *    inflation + Depth Anything V2 ROI-masked normal displacement.
 * ============================================================================ */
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
) {
    if (!landmarks_in || !out_pos || n_verts < 468) {
        return -1;
    }

    const float aspect = (video_aspect > 0.3f && video_aspect < 4.0f) ? video_aspect : (16.0f / 9.0f);
    const float z_gain = clampf_val(z_depth_gain, 0.5f, 2.0f);

    /* Center on nasal bridge (168) + face vertical center offset */
    const float bx = landmarks_in[168 * 3 + 0];
    const float by = landmarks_in[168 * 3 + 1];
    const float bz = landmarks_in[168 * 3 + 2];
    const float fy = landmarks_in[10 * 3 + 1];
    const float cy_chin = landmarks_in[152 * 3 + 1];
    const float face_vspan = fabsf(cy_chin - fy) > 0.05f ? fabsf(cy_chin - fy) : 0.44f;

    const float cx = bx;
    const float cy = by + face_vspan * 0.14f;
    const float cz = bz;

    /* IPD-calibrated uniform metric scale (matches Three.js Face3DViewer 1:1!) */
    float ipd = 0.0f;
    if (n_verts >= 478) {
        ipd = dist3_metric(landmarks_in, 468, 473, aspect);
    }
    if (ipd < 0.02f) {
        ipd = dist3_metric(landmarks_in, 33, 263, aspect) * 0.74f;
    }
    if (ipd < 0.02f) {
        ipd = 0.19f;
    }
    const float u_scale = clampf_val(0.54f / ipd, 1.35f, 9.2f);

    /* Left & right cheek centers (landmarks 50/205 right, 280/425 left), nose tip/bridge (1/4) & lip center (0/17) */
    const float r_chk_x = 0.5f * (landmarks_in[50 * 3 + 0] + landmarks_in[205 * 3 + 0]);
    const float r_chk_y = 0.5f * (landmarks_in[50 * 3 + 1] + landmarks_in[205 * 3 + 1]);
    const float l_chk_x = 0.5f * (landmarks_in[280 * 3 + 0] + landmarks_in[425 * 3 + 0]);
    const float l_chk_y = 0.5f * (landmarks_in[280 * 3 + 1] + landmarks_in[425 * 3 + 1]);
    const float nose_x = 0.55f * landmarks_in[1 * 3 + 0] + 0.45f * landmarks_in[4 * 3 + 0];
    const float nose_y = 0.55f * landmarks_in[1 * 3 + 1] + 0.45f * landmarks_in[4 * 3 + 1];
    const float lip_x = 0.5f * (landmarks_in[0 * 3 + 0] + landmarks_in[17 * 3 + 0]);
    const float lip_y = 0.5f * (landmarks_in[0 * 3 + 1] + landmarks_in[17 * 3 + 1]);

    const float chk_sigma = fmaxf(0.032f, ipd * 0.42f);
    const float inv_chk_sig2 = 1.0f / (chk_sigma * chk_sigma);
    const float nose_sigma = fmaxf(0.028f, ipd * 0.38f);
    const float inv_nose_sig2 = 1.0f / (nose_sigma * nose_sigma);
    const float lip_sigma = fmaxf(0.024f, ipd * 0.34f);
    const float inv_lip_sig2 = 1.0f / (lip_sigma * lip_sigma);

    /* Clamp Depth Anything V2 displacement strictly to <= 0.18 so facial relief never balloons */
    const float clamped_depth_strength = clampf_val(depth_strength, 0.0f, 0.18f);

    /* Depth map crop bounds [u0, v0, u1, v1] */
    float u0 = 0.22f, v0 = 0.10f, u1 = 0.78f, v1 = 0.86f;
    if (crop_bounds) {
        u0 = crop_bounds[0];
        v0 = crop_bounds[1];
        u1 = crop_bounds[2];
        v1 = crop_bounds[3];
    }
    const float span_u = fmaxf(0.05f, u1 - u0);
    const float span_v = fmaxf(0.05f, v1 - v0);
    const int has_depth = (depth_map != NULL && depth_h >= 16 && depth_w >= 16 && clamped_depth_strength > 1e-5f);

    /* Face ellipse bounds for smooth ROI edge clamping (prevents perimeter depth spikes) */
    const float face_rx = fmaxf(0.06f, 0.5f * fabsf(landmarks_in[454 * 3 + 0] - landmarks_in[234 * 3 + 0]) * aspect);
    const float face_ry = fmaxf(0.08f, 0.52f * face_vspan);
    const float face_cx_m = 0.5f * (landmarks_in[234 * 3 + 0] + landmarks_in[454 * 3 + 0]);
    const float face_cy_m = 0.5f * (fy + cy_chin);

    const float puff = clampf_val(cheek_puff, 0.0f, 1.3f);
    const float sq_l = clampf_val(cheek_squint_l, 0.0f, 1.0f);
    const float sq_r = clampf_val(cheek_squint_r, 0.0f, 1.0f);
    const float pucker = clampf_val(mouth_pucker, 0.0f, 1.0f);

    #pragma omp parallel for schedule(static) num_threads(active_omp_threads()) if(n_verts >= 256)
    for (int i = 0; i < n_verts; i++) {
        const float px = landmarks_in[i * 3 + 0];
        const float py = landmarks_in[i * 3 + 1];
        const float pz = landmarks_in[i * 3 + 2];

        float vx = -(px - cx) * aspect * u_scale;
        float vy = -(py - cy) * u_scale;
        float vz = -(pz - cz) * aspect * z_gain * u_scale;

        if (i < 468) {
            /* Smooth elliptic ROI weight: 1.0 interior -> 0.0 outer boundary */
            const float ex = ((px - face_cx_m) * aspect) / face_rx;
            const float ey = (py - face_cy_m) / face_ry;
            const float er = sqrtf(ex * ex + ey * ey);
            const float roi_w = clampf_val((1.02f - er) / 0.24f, 0.0f, 1.0f);

            /* 1. Radial Gaussian Cheek Puff (+Z & lateral bulge) + Cheek Squint retraction */
            const float drx = (px - r_chk_x) * aspect;
            const float dry = (py - r_chk_y);
            const float wr = expf(-(drx * drx + dry * dry) * inv_chk_sig2) * roi_w;

            const float dlx = (px - l_chk_x) * aspect;
            const float dly = (py - l_chk_y);
            const float wl = expf(-(dlx * dlx + dly * dly) * inv_chk_sig2) * roi_w;

            const float inflate_r = puff * 0.21f * wr - sq_r * 0.04f * wr;
            const float inflate_l = puff * 0.21f * wl - sq_l * 0.04f * wl;

            vx += (inflate_r * 0.36f - inflate_l * 0.36f);
            vz += (inflate_r + inflate_l);

            /* 2. Forward lip pucker projection (subtle, natural human lip contour) */
            const float dmx = (px - lip_x) * aspect;
            const float dmy = (py - lip_y);
            const float wm = expf(-(dmx * dmx + dmy * dmy) * inv_lip_sig2);
            if (pucker > 0.01f) {
                vz += pucker * 0.036f * wm;
            }

            /* 3. Depth Anything V2 ROI-clamped Z relief displacement (clamped <= 0.18 & 50% attenuated on nose/mouth ROI) */
            if (has_depth && roi_w > 0.01f) {
                const float dnx = (px - nose_x) * aspect;
                const float dny = (py - nose_y);
                const float wn = expf(-(dnx * dnx + dny * dny) * inv_nose_sig2);
                const float nose_mouth_w = clampf_val(fmaxf(wn, wm), 0.0f, 1.0f);
                const float nose_mouth_atten = 1.0f - 0.50f * nose_mouth_w;

                const float u = clampf_val((px - u0) / span_u, 0.01f, 0.99f);
                const float v = clampf_val((py - v0) / span_v, 0.01f, 0.99f);
                const float fx_d = u * (float)(depth_w - 1);
                const float fy_d = v * (float)(depth_h - 1);
                const int x0 = clampi_val((int)fx_d, 0, depth_w - 2);
                const int y0 = clampi_val((int)fy_d, 0, depth_h - 2);
                const float tx = fx_d - (float)x0;
                const float ty = fy_d - (float)y0;
                const float d00 = depth_map[y0 * depth_w + x0];
                const float d10 = depth_map[y0 * depth_w + x0 + 1];
                const float d01 = depth_map[(y0 + 1) * depth_w + x0];
                const float d11 = depth_map[(y0 + 1) * depth_w + x0 + 1];
                const float d_val =
                    (d00 * (1.0f - tx) + d10 * tx) * (1.0f - ty) +
                    (d01 * (1.0f - tx) + d11 * tx) * ty;
                vz += (d_val - 0.50f) * clamped_depth_strength * roi_w * nose_mouth_atten;
            }
        }

        out_pos[i * 3 + 0] = vx;
        out_pos[i * 3 + 1] = vy;
        out_pos[i * 3 + 2] = vz;
    }

    return 0;
}

/* ============================================================================
 * 2. laplacian_smooth_and_normals
 *    Volume-preserving Taubin-Laplacian smoothing + OpenMP smooth vertex normals.
 * ============================================================================ */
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
) {
    if (!positions || !out_normals || n_verts <= 0) {
        return -1;
    }

    /* 1. Optional edge-preserving Taubin-Laplacian passes (strictly capped to 1-2 passes, lambda <= 0.25
     *    so eye sockets, eyelids, nose bridge, and lip margins remain anatomically crisp!) */
    const int safe_passes = clampi_val(passes, 0, 2);
    const float safe_lambda = clampf_val(lambda_val, 0.0f, 0.25f);
    if (adj_offsets && adj_neighbors && safe_passes > 0 && safe_lambda > 1e-6f) {
        float* scratch = (float*)malloc((size_t)n_verts * 3 * sizeof(float));
        if (!scratch) return -2;

        const float mu_val = -safe_lambda * 0.42f;
        for (int p = 0; p < safe_passes; p++) {
            const float steps[2] = { safe_lambda, mu_val };
            for (int s = 0; s < 2; s++) {
                const float step_scale = steps[s];
                memcpy(scratch, positions, (size_t)n_verts * 3 * sizeof(float));

                #pragma omp parallel for schedule(static) num_threads(active_omp_threads()) if(n_verts >= 256)
                for (int i = 0; i < n_verts; i++) {
                    const uint32_t start = adj_offsets[i];
                    const uint32_t end = adj_offsets[i + 1];
                    const uint32_t deg = end - start;
                    if (deg == 0) continue;

                    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
                    for (uint32_t e = start; e < end; e++) {
                        const uint32_t nb = adj_neighbors[e];
                        sx += scratch[nb * 3 + 0];
                        sy += scratch[nb * 3 + 1];
                        sz += scratch[nb * 3 + 2];
                    }
                    const float inv_deg = 1.0f / (float)deg;
                    const float vw = vertex_weights ? vertex_weights[i] : 0.35f;
                    const float w = vw * step_scale;
                    positions[i * 3 + 0] = scratch[i * 3 + 0] + (sx * inv_deg - scratch[i * 3 + 0]) * w;
                    positions[i * 3 + 1] = scratch[i * 3 + 1] + (sy * inv_deg - scratch[i * 3 + 1]) * w;
                    positions[i * 3 + 2] = scratch[i * 3 + 2] + (sz * inv_deg - scratch[i * 3 + 2]) * w;
                }
            }
        }
        free(scratch);
    }

    /* 2. Area-weighted smooth vertex normal computation */
    memset(out_normals, 0, (size_t)n_verts * 3 * sizeof(float));

    if (triangles && n_tris > 0) {
        for (int t = 0; t < n_tris; t++) {
            const uint32_t i0 = triangles[t * 3 + 0];
            const uint32_t i1 = triangles[t * 3 + 1];
            const uint32_t i2 = triangles[t * 3 + 2];
            if ((int)i0 >= n_verts || (int)i1 >= n_verts || (int)i2 >= n_verts) continue;

            const float ax = positions[i0 * 3 + 0], ay = positions[i0 * 3 + 1], az = positions[i0 * 3 + 2];
            const float e1x = positions[i1 * 3 + 0] - ax;
            const float e1y = positions[i1 * 3 + 1] - ay;
            const float e1z = positions[i1 * 3 + 2] - az;
            const float e2x = positions[i2 * 3 + 0] - ax;
            const float e2y = positions[i2 * 3 + 1] - ay;
            const float e2z = positions[i2 * 3 + 2] - az;

            const float nx = e1y * e2z - e1z * e2y;
            const float ny = e1z * e2x - e1x * e2z;
            const float nz = e1x * e2y - e1y * e2x;

            out_normals[i0 * 3 + 0] += nx; out_normals[i0 * 3 + 1] += ny; out_normals[i0 * 3 + 2] += nz;
            out_normals[i1 * 3 + 0] += nx; out_normals[i1 * 3 + 1] += ny; out_normals[i1 * 3 + 2] += nz;
            out_normals[i2 * 3 + 0] += nx; out_normals[i2 * 3 + 1] += ny; out_normals[i2 * 3 + 2] += nz;
        }
    }

    #pragma omp parallel for schedule(static) num_threads(active_omp_threads()) if(n_verts >= 256)
    for (int i = 0; i < n_verts; i++) {
        const float nx = out_normals[i * 3 + 0];
        const float ny = out_normals[i * 3 + 1];
        const float nz = out_normals[i * 3 + 2];
        const float len = sqrtf(nx * nx + ny * ny + nz * nz);
        if (len > 1e-8f) {
            const float inv = 1.0f / len;
            out_normals[i * 3 + 0] = nx * inv;
            out_normals[i * 3 + 1] = ny * inv;
            out_normals[i * 3 + 2] = nz * inv;
        } else {
            out_normals[i * 3 + 0] = 0.0f;
            out_normals[i * 3 + 1] = 0.0f;
            out_normals[i * 3 + 2] = 1.0f;
        }
    }

    return 0;
}

/* ============================================================================
 * 3. compute_ear_and_tmj_metrics
 *    IPD=63mm calibrated bilateral ear-to-TMJ spacing, inter-auricular tilt,
 *    head posture shift, chin deviation, 3D ear anchors & 8-D ear signature.
 * ============================================================================ */
int compute_ear_and_tmj_metrics(
    const float* landmarks_in,
    int n_verts,
    float video_aspect,
    float* out_metrics,
    float* out_ear_sig8
) {
    if (!landmarks_in || !out_metrics || n_verts < 468) {
        return -1;
    }

    const float aspect = (video_aspect > 0.3f && video_aspect < 4.0f) ? video_aspect : (16.0f / 9.0f);

    float ipd = dist3_metric(landmarks_in, 33, 263, aspect) * 0.685f;
    if (n_verts >= 478) {
        const float iris_span = dist3_metric(landmarks_in, 468, 473, aspect);
        if (iris_span > 0.02f) {
            ipd = iris_span * 0.70f + ipd * 0.30f;
        }
    }
    const float mm_per_unit = 63.0f / fmaxf(0.035f, ipd);

    /* Right & left pre-auricular / tragus anchors (234/93 right, 454/323 left) */
    const float rx = landmarks_in[234 * 3 + 0] * 0.6f + landmarks_in[93 * 3 + 0] * 0.4f;
    const float ry = landmarks_in[234 * 3 + 1] * 0.6f + landmarks_in[93 * 3 + 1] * 0.4f;
    const float rz = landmarks_in[234 * 3 + 2] * 0.6f + landmarks_in[93 * 3 + 2] * 0.4f;

    const float lx = landmarks_in[454 * 3 + 0] * 0.6f + landmarks_in[323 * 3 + 0] * 0.4f;
    const float ly = landmarks_in[454 * 3 + 1] * 0.6f + landmarks_in[323 * 3 + 1] * 0.4f;
    const float lz = landmarks_in[454 * 3 + 2] * 0.6f + landmarks_in[323 * 3 + 2] * 0.4f;

    /* Ear-to-TMJ gonion distances in mm (172 right, 397 left) */
    const float r_tmj_d = sqrtf(
        powf((rx - landmarks_in[172 * 3 + 0]) * aspect, 2.0f) +
        powf(ry - landmarks_in[172 * 3 + 1], 2.0f) +
        powf((rz - landmarks_in[172 * 3 + 2]) * aspect, 2.0f)
    );
    const float l_tmj_d = sqrtf(
        powf((lx - landmarks_in[397 * 3 + 0]) * aspect, 2.0f) +
        powf(ly - landmarks_in[397 * 3 + 1], 2.0f) +
        powf((lz - landmarks_in[397 * 3 + 2]) * aspect, 2.0f)
    );

    const float right_ear_tmj_mm = clampf_val(r_tmj_d * mm_per_unit, 18.0f, 72.0f);
    const float left_ear_tmj_mm = clampf_val(l_tmj_d * mm_per_unit, 18.0f, 72.0f);
    const float mean_tmj = fmaxf(10.0f, 0.5f * (right_ear_tmj_mm + left_ear_tmj_mm));
    const float asym_pct = clampf_val(fabsf(left_ear_tmj_mm - right_ear_tmj_mm) / mean_tmj * 100.0f, 0.0f, 35.0f);

    /* Inter-auricular tilt (deg) relative to orbital plane */
    const float ear_dx = (lx - rx) * aspect;
    const float ear_dy = ly - ry;
    const float ear_roll = atan2f(ear_dy, fmaxf(0.03f, fabsf(ear_dx))) * 57.2957795f;
    const float eye_dx = (landmarks_in[263 * 3 + 0] - landmarks_in[33 * 3 + 0]) * aspect;
    const float eye_dy = landmarks_in[263 * 3 + 1] - landmarks_in[33 * 3 + 1];
    const float eye_roll = atan2f(eye_dy, fmaxf(0.03f, fabsf(eye_dx))) * 57.2957795f;
    const float tilt_deg = clampf_val(ear_roll - eye_roll * 0.45f, -18.0f, 18.0f);

    /* Head posture lateral shift (%) */
    const float ear_mid_x = 0.5f * (rx + lx);
    const float face_mid_x = 0.5f * (landmarks_in[168 * 3 + 0] + landmarks_in[152 * 3 + 0]);
    const float bi_temp = fmaxf(0.05f, sqrtf(ear_dx * ear_dx + ear_dy * ear_dy + powf((lz - rz) * aspect, 2.0f)));
    const float lat_shift_pct = (fabsf(ear_mid_x - face_mid_x) * aspect / bi_temp) * 100.0f;
    const float posture_shift_pct = clampf_val(lat_shift_pct * 1.15f + fabsf(tilt_deg) * 1.4f, 0.0f, 45.0f);

    /* Anatomical ear height ratio vs face height (10 -> 152) */
    const float r_span = dist3_metric(landmarks_in, 127, 132, aspect);
    const float l_span = dist3_metric(landmarks_in, 356, 361, aspect);
    const float face_h = fmaxf(0.08f, dist3_metric(landmarks_in, 10, 152, aspect));
    const float ear_h_ratio = clampf_val(((r_span + l_span) * 0.5f * 1.32f) / face_h, 0.24f, 0.44f);

    /* Chin lateral deviation relative to cranial midline (10 -> 168 -> 152) */
    const float mid_ref_x = 0.5f * (landmarks_in[10 * 3 + 0] + landmarks_in[168 * 3 + 0]);
    const float chin_dx_metric = fabsf(landmarks_in[152 * 3 + 0] - mid_ref_x) * aspect;
    const float chin_dev_mm = clampf_val(chin_dx_metric * mm_per_unit, 0.0f, 24.0f);
    const float chin_dev_pct = clampf_val((chin_dx_metric / bi_temp) * 100.0f, 0.0f, 25.0f);

    /* Pre-auricular 3D ear attachment anchors (234/127/132 right, 454/356/361 left) */
    const float r_anc_x = landmarks_in[234 * 3 + 0] * 0.52f + landmarks_in[127 * 3 + 0] * 0.22f + landmarks_in[132 * 3 + 0] * 0.26f;
    const float r_anc_y = landmarks_in[234 * 3 + 1] * 0.52f + landmarks_in[127 * 3 + 1] * 0.22f + landmarks_in[132 * 3 + 1] * 0.26f;
    const float r_anc_z = landmarks_in[234 * 3 + 2] * 0.52f + landmarks_in[127 * 3 + 2] * 0.22f + landmarks_in[132 * 3 + 2] * 0.26f;

    const float l_anc_x = landmarks_in[454 * 3 + 0] * 0.52f + landmarks_in[356 * 3 + 0] * 0.22f + landmarks_in[361 * 3 + 0] * 0.26f;
    const float l_anc_y = landmarks_in[454 * 3 + 1] * 0.52f + landmarks_in[356 * 3 + 1] * 0.22f + landmarks_in[361 * 3 + 1] * 0.26f;
    const float l_anc_z = landmarks_in[454 * 3 + 2] * 0.52f + landmarks_in[356 * 3 + 2] * 0.22f + landmarks_in[361 * 3 + 2] * 0.26f;

    float status_code = 0.0f;
    if (asym_pct >= 9.0f || fabsf(tilt_deg) >= 4.2f) status_code = 2.0f;
    else if (asym_pct >= 4.8f || fabsf(tilt_deg) >= 2.2f) status_code = 1.0f;

    out_metrics[0] = left_ear_tmj_mm;
    out_metrics[1] = right_ear_tmj_mm;
    out_metrics[2] = asym_pct;
    out_metrics[3] = tilt_deg;
    out_metrics[4] = posture_shift_pct;
    out_metrics[5] = ear_h_ratio;
    out_metrics[6] = chin_dev_mm;
    out_metrics[7] = chin_dev_pct;
    out_metrics[8] = r_anc_x;
    out_metrics[9] = r_anc_y;
    out_metrics[10] = r_anc_z;
    out_metrics[11] = l_anc_x;
    out_metrics[12] = l_anc_y;
    out_metrics[13] = l_anc_z;
    out_metrics[14] = clampf_val(ear_h_ratio * 1.45f, 0.35f, 0.58f);
    out_metrics[15] = status_code;

    if (out_ear_sig8) {
        const float r_canth = sqrtf(powf((landmarks_in[33 * 3 + 0] - rx) * aspect, 2.0f) + powf(landmarks_in[33 * 3 + 1] - ry, 2.0f)) / bi_temp;
        const float l_canth = sqrtf(powf((landmarks_in[263 * 3 + 0] - lx) * aspect, 2.0f) + powf(landmarks_in[263 * 3 + 1] - ly, 2.0f)) / bi_temp;
        const float r_cheek = sqrtf(powf((landmarks_in[50 * 3 + 0] - rx) * aspect, 2.0f) + powf(landmarks_in[50 * 3 + 1] - ry, 2.0f)) / bi_temp;
        const float l_cheek = sqrtf(powf((landmarks_in[280 * 3 + 0] - lx) * aspect, 2.0f) + powf(landmarks_in[280 * 3 + 1] - ly, 2.0f)) / bi_temp;

        float raw[8] = {
            right_ear_tmj_mm / 50.0f,
            left_ear_tmj_mm / 50.0f,
            ear_h_ratio * 2.5f,
            r_canth,
            l_canth,
            r_cheek,
            l_cheek,
            (r_span + l_span) / bi_temp
        };
        float norm2 = 0.0f;
        for (int k = 0; k < 8; k++) norm2 += raw[k] * raw[k];
        const float inv_n = norm2 > 1e-8f ? (1.0f / sqrtf(norm2)) : 1.0f;
        for (int k = 0; k < 8; k++) out_ear_sig8[k] = raw[k] * inv_n;
    }

    return 0;
}

/* ============================================================================
 * 4. fast_cosine_similarity_batch
 *    SIMD + OpenMP batch cosine similarity for Face ID embeddings.
 * ============================================================================ */
int fast_cosine_similarity_batch(
    const float* query,
    const float* gallery,
    int count,
    int dim,
    float* out_scores
) {
    if (!query || !gallery || !out_scores || count <= 0 || dim <= 0) {
        return -1;
    }

    float q_norm2 = 0.0f;
    for (int d = 0; d < dim; d++) {
        q_norm2 += query[d] * query[d];
    }
    if (q_norm2 < 1e-12f) {
        memset(out_scores, 0, (size_t)count * sizeof(float));
        return 0;
    }
    const float inv_q = 1.0f / sqrtf(q_norm2);

    #pragma omp parallel for schedule(static) num_threads(active_omp_threads()) if(count >= 32)
    for (int i = 0; i < count; i++) {
        const float* row = gallery + (size_t)i * (size_t)dim;
        float dot = 0.0f;
        float r_norm2 = 0.0f;
        for (int d = 0; d < dim; d++) {
            const float qv = query[d];
            const float rv = row[d];
            dot += qv * rv;
            r_norm2 += rv * rv;
        }
        if (r_norm2 > 1e-12f) {
            out_scores[i] = clampf_val(dot * inv_q / sqrtf(r_norm2), -1.0f, 1.0f);
        } else {
            out_scores[i] = 0.0f;
        }
    }

    return 0;
}

/* ============================================================================
 * 5. depth_to_normal_cpu (OpenMP CPU fallback for depth_to_normal_cuda_kernel)
 * ============================================================================ */
int depth_to_normal_cpu(
    const float* depth_map,
    int height,
    int width,
    float strength,
    uint8_t* out_normal_rgb
) {
    if (!depth_map || !out_normal_rgb || height < 3 || width < 3) {
        return -1;
    }

    #pragma omp parallel for collapse(2) schedule(static) num_threads(active_omp_threads())
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            const int ym = y > 0 ? y - 1 : 0;
            const int yp = y < height - 1 ? y + 1 : height - 1;
            const int xm = x > 0 ? x - 1 : 0;
            const int xp = x < width - 1 ? x + 1 : width - 1;

            const float tl = depth_map[ym * width + xm];
            const float tc = depth_map[ym * width + x];
            const float tr = depth_map[ym * width + xp];
            const float ml = depth_map[y * width + xm];
            const float mr = depth_map[y * width + xp];
            const float bl = depth_map[yp * width + xm];
            const float bc = depth_map[yp * width + x];
            const float br = depth_map[yp * width + xp];

            /* Sobel 3x3 gradients scaled for Three.js OpenGL UV tangent space (v=0 bottom -> v=1 top) */
            const float dx = ((tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl)) * strength;
            const float dy = ((bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr)) * strength;

            const float nx = -dx;
            const float ny = dy;
            const float nz = 1.0f;
            const float inv_len = 1.0f / sqrtf(nx * nx + ny * ny + nz * nz + 1e-8f);

            const size_t dst = ((size_t)y * (size_t)width + (size_t)x) * 3;
            out_normal_rgb[dst + 0] = (uint8_t)clampi_val((int)lrintf((nx * inv_len * 0.5f + 0.5f) * 255.0f), 0, 255);
            out_normal_rgb[dst + 1] = (uint8_t)clampi_val((int)lrintf((ny * inv_len * 0.5f + 0.5f) * 255.0f), 0, 255);
            out_normal_rgb[dst + 2] = (uint8_t)clampi_val((int)lrintf((nz * inv_len * 0.5f + 0.5f) * 255.0f), 0, 255);
        }
    }

    return 0;
}

/* ============================================================================
 * 6. skin_rgb_roi_bilateral_cpu (OpenMP CPU fallback for CUDA bilateral kernel)
 * ============================================================================ */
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
) {
    if (!rgb_in || !depth_in || !rgb_out || !depth_out || height < 5 || width < 5) {
        return -1;
    }

    int x0 = 0, y0 = 0, x1 = width, y1 = height;
    if (roi_box) {
        x0 = clampi_val(roi_box[0], 0, width - 1);
        y0 = clampi_val(roi_box[1], 0, height - 1);
        x1 = clampi_val(roi_box[2], x0 + 1, width);
        y1 = clampi_val(roi_box[3], y0 + 1, height);
    }

    const float inv_2s2 = 1.0f / (2.0f * fmaxf(0.5f, sigma_space) * fmaxf(0.5f, sigma_space));
    const float inv_2c2 = 1.0f / (2.0f * fmaxf(4.0f, sigma_color) * fmaxf(4.0f, sigma_color));
    const float inv_2d2 = 1.0f / (2.0f * 0.085f * 0.085f);

    /* Precompute 5x5 spatial Gaussian weights */
    float spat[25];
    for (int ky = -2; ky <= 2; ky++) {
        for (int kx = -2; kx <= 2; kx++) {
            spat[(ky + 2) * 5 + (kx + 2)] = expf(-(float)(kx * kx + ky * ky) * inv_2s2);
        }
    }

    double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
    long long valid_px = 0;

    const float roi_cx = 0.5f * (float)(x0 + x1);
    const float roi_cy = 0.5f * (float)(y0 + y1);
    const float roi_rx = fmaxf(4.0f, 0.36f * (float)(x1 - x0));
    const float roi_ry = fmaxf(4.0f, 0.36f * (float)(y1 - y0));

    #pragma omp parallel for collapse(2) schedule(static) num_threads(active_omp_threads()) reduction(+:sum_r,sum_g,sum_b,valid_px)
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            const size_t p_idx = (size_t)y * (size_t)width + (size_t)x;
            const size_t rgb_idx = p_idx * 3;

            if (x < x0 || x >= x1 || y < y0 || y >= y1) {
                rgb_out[rgb_idx + 0] = rgb_in[rgb_idx + 0];
                rgb_out[rgb_idx + 1] = rgb_in[rgb_idx + 1];
                rgb_out[rgb_idx + 2] = rgb_in[rgb_idx + 2];
                depth_out[p_idx] = depth_in[p_idx];
                continue;
            }

            const float cr = (float)rgb_in[rgb_idx + 0];
            const float cg = (float)rgb_in[rgb_idx + 1];
            const float cb = (float)rgb_in[rgb_idx + 2];
            const float cd = depth_in[p_idx];

            float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f, w_rgb_sum = 0.0f;
            float acc_d = 0.0f, w_d_sum = 0.0f;

            for (int ky = -2; ky <= 2; ky++) {
                const int ny = clampi_val(y + ky, y0, y1 - 1);
                for (int kx = -2; kx <= 2; kx++) {
                    const int nx = clampi_val(x + kx, x0, x1 - 1);
                    const size_t n_idx = (size_t)ny * (size_t)width + (size_t)nx;
                    const size_t n_rgb = n_idx * 3;
                    const float ws = spat[(ky + 2) * 5 + (kx + 2)];

                    const float nr = (float)rgb_in[n_rgb + 0];
                    const float ng = (float)rgb_in[n_rgb + 1];
                    const float nb = (float)rgb_in[n_rgb + 2];
                    const float dr = nr - cr;
                    const float dg = ng - cg;
                    const float db = nb - cb;
                    const float uc = (dr * dr + dg * dg + db * db) * inv_2c2;
                    const float wc = ws / (1.0f + uc * (1.0f + uc * (0.5f + 0.166667f * uc)));
                    acc_r += nr * wc;
                    acc_g += ng * wc;
                    acc_b += nb * wc;
                    w_rgb_sum += wc;

                    const float nd = depth_in[n_idx];
                    const float dd = nd - cd;
                    const float ud = (dd * dd) * inv_2d2;
                    const float wd = ws / (1.0f + ud * (1.0f + ud * (0.5f + 0.166667f * ud)));
                    acc_d += nd * wd;
                    w_d_sum += wd;
                }
            }

            const float out_r = w_rgb_sum > 1e-6f ? (acc_r / w_rgb_sum) : cr;
            const float out_g = w_rgb_sum > 1e-6f ? (acc_g / w_rgb_sum) : cg;
            const float out_b = w_rgb_sum > 1e-6f ? (acc_b / w_rgb_sum) : cb;
            const float out_d = w_d_sum > 1e-6f ? (acc_d / w_d_sum) : cd;

            rgb_out[rgb_idx + 0] = (uint8_t)clampi_val((int)lrintf(out_r), 0, 255);
            rgb_out[rgb_idx + 1] = (uint8_t)clampi_val((int)lrintf(out_g), 0, 255);
            rgb_out[rgb_idx + 2] = (uint8_t)clampi_val((int)lrintf(out_b), 0, 255);
            depth_out[p_idx] = clampf_val(out_d, 0.0f, 1.0f);

            /* Accumulate inner facial ellipse skin RGB (avoiding harsh shadow & specular clipping) */
            const float ex = ((float)x - roi_cx) / roi_rx;
            const float ey = ((float)y - roi_cy) / roi_ry;
            if (ex * ex + ey * ey <= 1.0f) {
                const float lum = 0.299f * out_r + 0.587f * out_g + 0.114f * out_b;
                if (lum >= 42.0f && lum <= 238.0f) {
                    sum_r += out_r;
                    sum_g += out_g;
                    sum_b += out_b;
                    valid_px += 1;
                }
            }
        }
    }

    if (out_skin_rgb3) {
        if (valid_px > 16) {
            out_skin_rgb3[0] = (float)(sum_r / (double)valid_px);
            out_skin_rgb3[1] = (float)(sum_g / (double)valid_px);
            out_skin_rgb3[2] = (float)(sum_b / (double)valid_px);
        } else {
            out_skin_rgb3[0] = 208.0f;
            out_skin_rgb3[1] = 166.0f;
            out_skin_rgb3[2] = 142.0f;
        }
    }

    return 0;
}
