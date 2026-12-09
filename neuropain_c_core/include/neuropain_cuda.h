#ifndef NEUROPAIN_CUDA_H
#define NEUROPAIN_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Returns 1 if a CUDA-capable GPU is available and initialized, else 0.
 */
int neuropain_cuda_is_available(void);

/**
 * Fill out_buf with GPU name, compute capability, VRAM MB, and persistent buffer status.
 */
int neuropain_cuda_device_info(char* out_buf, int buf_size);

/**
 * Persistent-buffer CUDA kernel computing Sobel tangent-space RGB normal map [H x W x 3 uint8]
 * from normalized float32 depth_map [H x W] in < 0.3 ms on NVIDIA MX130 (sm_61 / sm_50).
 */
int neuropain_cuda_depth_to_normal(
    const float* host_depth,
    int height,
    int width,
    float strength,
    uint8_t* host_normal_rgb
);

/**
 * Persistent-buffer CUDA kernel running edge-preserving 5x5 bilateral filter over the face ROI
 * for both RGB [H x W x 3 uint8] and float32 depth [H x W], clamping background borders cleanly.
 */
int neuropain_cuda_skin_rgb_roi_bilateral(
    const uint8_t* host_rgb_in,
    const float* host_depth_in,
    int height,
    int width,
    const int* roi_box,
    float sigma_space,
    float sigma_color,
    uint8_t* host_rgb_out,
    float* host_depth_out,
    float* out_skin_rgb3
);

/**
 * Release all pre-allocated persistent GPU device buffers and CUDA stream cleanly on shutdown.
 */
void neuropain_cuda_release(void);

#ifdef __cplusplus
}
#endif

#endif /* NEUROPAIN_CUDA_H */
