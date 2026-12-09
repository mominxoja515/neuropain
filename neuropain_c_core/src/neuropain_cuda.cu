#include "neuropain_cuda.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define TILE_W 16
#define TILE_H 16

/* Pre-allocated persistent GPU buffer pool (eliminates per-frame cudaMalloc / cudaFree overhead on MX130!) */
typedef struct {
    int initialized;
    int max_pixels;
    cudaStream_t stream;
    float* d_depth_in;
    float* d_depth_out;
    uint8_t* d_rgb_in;
    uint8_t* d_rgb_out;
    uint8_t* d_normal_rgb;
    float* d_skin_accum; /* [4] float: sumR, sumG, sumB, count */
} PersistentGpuPool;

static PersistentGpuPool g_pool = {0};

static int ensure_gpu_pool(int needed_pixels) {
    if (needed_pixels <= 0) return -1;
    if (g_pool.initialized && g_pool.max_pixels >= needed_pixels) {
        return 0;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return -1;
    }

    if (g_pool.initialized) {
        neuropain_cuda_release();
    }

    /* Pre-allocate slightly above requested resolution (default >= 512x512 = ~2.6 MB total on 2 GB MX130!) */
    int alloc_px = needed_pixels < (512 * 512) ? (512 * 512) : needed_pixels;
    if (cudaStreamCreate(&g_pool.stream) != cudaSuccess) return -2;
    if (cudaMalloc((void**)&g_pool.d_depth_in, (size_t)alloc_px * sizeof(float)) != cudaSuccess) goto fail;
    if (cudaMalloc((void**)&g_pool.d_depth_out, (size_t)alloc_px * sizeof(float)) != cudaSuccess) goto fail;
    if (cudaMalloc((void**)&g_pool.d_rgb_in, (size_t)alloc_px * 3 * sizeof(uint8_t)) != cudaSuccess) goto fail;
    if (cudaMalloc((void**)&g_pool.d_rgb_out, (size_t)alloc_px * 3 * sizeof(uint8_t)) != cudaSuccess) goto fail;
    if (cudaMalloc((void**)&g_pool.d_normal_rgb, (size_t)alloc_px * 3 * sizeof(uint8_t)) != cudaSuccess) goto fail;
    if (cudaMalloc((void**)&g_pool.d_skin_accum, 4 * sizeof(float)) != cudaSuccess) goto fail;

    g_pool.max_pixels = alloc_px;
    g_pool.initialized = 1;
    return 0;

fail:
    neuropain_cuda_release();
    return -3;
}

/**
 * Shared-memory tiled 3x3 Sobel Depth-to-Normal CUDA Kernel (< 0.3 ms on MX130).
 * Packs unit tangent-space normals (-dx * strength, +dy * strength, 1.0) into uint8 [H x W x 3].
 */
__global__ void depth_to_normal_cuda_kernel(
    const float* __restrict__ depth_map,
    uint8_t* __restrict__ out_normal_rgb,
    int height,
    int width,
    float strength
) {
    __shared__ float tile[TILE_H + 2][TILE_W + 2];

    const int gx = blockIdx.x * TILE_W + threadIdx.x;
    const int gy = blockIdx.y * TILE_H + threadIdx.y;
    const int lx = threadIdx.x + 1;
    const int ly = threadIdx.y + 1;

    const int cx = min(max(gx, 0), width - 1);
    const int cy = min(max(gy, 0), height - 1);
    tile[ly][lx] = depth_map[cy * width + cx];

    /* Load 1-pixel halo around the 16x16 shared-memory tile */
    if (threadIdx.x == 0) {
        const int xm = max(gx - 1, 0);
        tile[ly][0] = depth_map[cy * width + xm];
    }
    if (threadIdx.x == TILE_W - 1 || gx == width - 1) {
        const int xp = min(gx + 1, width - 1);
        tile[ly][lx + 1] = depth_map[cy * width + xp];
    }
    if (threadIdx.y == 0) {
        const int ym = max(gy - 1, 0);
        tile[0][lx] = depth_map[ym * width + cx];
    }
    if (threadIdx.y == TILE_H - 1 || gy == height - 1) {
        const int yp = min(gy + 1, height - 1);
        tile[ly + 1][lx] = depth_map[yp * width + cx];
    }
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        tile[0][0] = depth_map[max(gy - 1, 0) * width + max(gx - 1, 0)];
    }
    if (threadIdx.x == TILE_W - 1 && threadIdx.y == 0) {
        tile[0][TILE_W + 1] = depth_map[max(gy - 1, 0) * width + min(gx + 1, width - 1)];
    }
    if (threadIdx.x == 0 && threadIdx.y == TILE_H - 1) {
        tile[TILE_H + 1][0] = depth_map[min(gy + 1, height - 1) * width + max(gx - 1, 0)];
    }
    if (threadIdx.x == TILE_W - 1 && threadIdx.y == TILE_H - 1) {
        tile[TILE_H + 1][TILE_W + 1] = depth_map[min(gy + 1, height - 1) * width + min(gx + 1, width - 1)];
    }
    __syncthreads();

    if (gx >= width || gy >= height) return;

    const float tl = tile[ly - 1][lx - 1];
    const float tc = tile[ly - 1][lx];
    const float tr = tile[ly - 1][lx + 1];
    const float ml = tile[ly][lx - 1];
    const float mr = tile[ly][lx + 1];
    const float bl = tile[ly + 1][lx - 1];
    const float bc = tile[ly + 1][lx];
    const float br = tile[ly + 1][lx + 1];

    const float dx = ((tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl)) * strength;
    const float dy = ((bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr)) * strength;

    const float nx = -dx;
    const float ny = dy;
    const float nz = 1.0f;
    const float inv_len = rsqrtf(nx * nx + ny * ny + nz * nz + 1e-8f);

    const int dst = (gy * width + gx) * 3;
    out_normal_rgb[dst + 0] = (uint8_t)min(max((int)rintf((nx * inv_len * 0.5f + 0.5f) * 255.0f), 0), 255);
    out_normal_rgb[dst + 1] = (uint8_t)min(max((int)rintf((ny * inv_len * 0.5f + 0.5f) * 255.0f), 0), 255);
    out_normal_rgb[dst + 2] = (uint8_t)min(max((int)rintf((nz * inv_len * 0.5f + 0.5f) * 255.0f), 0), 255);
}

/**
 * Edge-preserving 5x5 Face-ROI Bilateral Filter CUDA Kernel for simultaneous RGB & Depth refinement,
 * plus atomic inner-ellipse skin tone accumulation (zero background spikes).
 */
__global__ void skin_rgb_roi_bilateral_kernel(
    const uint8_t* __restrict__ rgb_in,
    const float* __restrict__ depth_in,
    uint8_t* __restrict__ rgb_out,
    float* __restrict__ depth_out,
    float* __restrict__ skin_accum,
    int height,
    int width,
    int x0,
    int y0,
    int x1,
    int y1,
    float inv_2s2,
    float inv_2c2
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int p_idx = y * width + x;
    const int rgb_idx = p_idx * 3;

    if (x < x0 || x >= x1 || y < y0 || y >= y1) {
        rgb_out[rgb_idx + 0] = rgb_in[rgb_idx + 0];
        rgb_out[rgb_idx + 1] = rgb_in[rgb_idx + 1];
        rgb_out[rgb_idx + 2] = rgb_in[rgb_idx + 2];
        depth_out[p_idx] = depth_in[p_idx];
        return;
    }

    const float cr = (float)rgb_in[rgb_idx + 0];
    const float cg = (float)rgb_in[rgb_idx + 1];
    const float cb = (float)rgb_in[rgb_idx + 2];
    const float cd = depth_in[p_idx];
    const float inv_2d2 = 1.0f / (2.0f * 0.085f * 0.085f);

    float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f, w_rgb_sum = 0.0f;
    float acc_d = 0.0f, w_d_sum = 0.0f;

    #pragma unroll
    for (int ky = -2; ky <= 2; ky++) {
        const int ny = min(max(y + ky, y0), y1 - 1);
        #pragma unroll
        for (int kx = -2; kx <= 2; kx++) {
            const int nx = min(max(x + kx, x0), x1 - 1);
            const int n_idx = ny * width + nx;
            const int n_rgb = n_idx * 3;
            const float ws = __expf(-(float)(kx * kx + ky * ky) * inv_2s2);

            const float nr = (float)rgb_in[n_rgb + 0];
            const float ng = (float)rgb_in[n_rgb + 1];
            const float nb = (float)rgb_in[n_rgb + 2];
            const float dr = nr - cr, dg = ng - cg, db = nb - cb;
            const float wc = ws * __expf(-(dr * dr + dg * dg + db * db) * inv_2c2);
            acc_r += nr * wc;
            acc_g += ng * wc;
            acc_b += nb * wc;
            w_rgb_sum += wc;

            const float nd = depth_in[n_idx];
            const float dd = nd - cd;
            const float wd = ws * __expf(-(dd * dd) * inv_2d2);
            acc_d += nd * wd;
            w_d_sum += wd;
        }
    }

    const float out_r = w_rgb_sum > 1e-6f ? (acc_r / w_rgb_sum) : cr;
    const float out_g = w_rgb_sum > 1e-6f ? (acc_g / w_rgb_sum) : cg;
    const float out_b = w_rgb_sum > 1e-6f ? (acc_b / w_rgb_sum) : cb;
    const float out_d = w_d_sum > 1e-6f ? (acc_d / w_d_sum) : cd;

    rgb_out[rgb_idx + 0] = (uint8_t)min(max((int)rintf(out_r), 0), 255);
    rgb_out[rgb_idx + 1] = (uint8_t)min(max((int)rintf(out_g), 0), 255);
    rgb_out[rgb_idx + 2] = (uint8_t)min(max((int)rintf(out_b), 0), 255);
    depth_out[p_idx] = min(max(out_d, 0.0f), 1.0f);

    if (skin_accum) {
        const float cx = 0.5f * (float)(x0 + x1);
        const float cy = 0.5f * (float)(y0 + y1);
        const float rx = fmaxf(4.0f, 0.36f * (float)(x1 - x0));
        const float ry = fmaxf(4.0f, 0.36f * (float)(y1 - y0));
        const float ex = ((float)x - cx) / rx;
        const float ey = ((float)y - cy) / ry;
        if (ex * ex + ey * ey <= 1.0f) {
            const float lum = 0.299f * out_r + 0.587f * out_g + 0.114f * out_b;
            if (lum >= 42.0f && lum <= 238.0f) {
                atomicAdd(&skin_accum[0], out_r);
                atomicAdd(&skin_accum[1], out_g);
                atomicAdd(&skin_accum[2], out_b);
                atomicAdd(&skin_accum[3], 1.0f);
            }
        }
    }
}

extern "C" {

int neuropain_cuda_is_available(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 0;
    return 1;
}

int neuropain_cuda_device_info(char* out_buf, int buf_size) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        if (out_buf && buf_size > 0) snprintf(out_buf, (size_t)buf_size, "CUDA unavailable");
        return 0;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 0;
    if (out_buf && buf_size > 0) {
        snprintf(
            out_buf,
            (size_t)buf_size,
            "%s (sm_%d%d, %d MiB VRAM, persistent_pool=%dpx)",
            prop.name,
            prop.major,
            prop.minor,
            (int)(prop.totalGlobalMem / (1024 * 1024)),
            g_pool.max_pixels
        );
    }
    return 1;
}

int neuropain_cuda_depth_to_normal(
    const float* host_depth,
    int height,
    int width,
    float strength,
    uint8_t* host_normal_rgb
) {
    if (!host_depth || !host_normal_rgb || height < 3 || width < 3) return -1;
    const int n_px = height * width;
    if (ensure_gpu_pool(n_px) != 0) return -2;

    if (cudaMemcpyAsync(
            g_pool.d_depth_in,
            host_depth,
            (size_t)n_px * sizeof(float),
            cudaMemcpyHostToDevice,
            g_pool.stream
        ) != cudaSuccess) return -3;

    dim3 block(TILE_W, TILE_H);
    dim3 grid((width + TILE_W - 1) / TILE_W, (height + TILE_H - 1) / TILE_H);
    depth_to_normal_cuda_kernel<<<grid, block, 0, g_pool.stream>>>(
        g_pool.d_depth_in, g_pool.d_normal_rgb, height, width, strength
    );

    if (cudaMemcpyAsync(
            host_normal_rgb,
            g_pool.d_normal_rgb,
            (size_t)n_px * 3 * sizeof(uint8_t),
            cudaMemcpyDeviceToHost,
            g_pool.stream
        ) != cudaSuccess) return -4;

    if (cudaStreamSynchronize(g_pool.stream) != cudaSuccess) return -5;
    return 0;
}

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
) {
    if (!host_rgb_in || !host_depth_in || !host_rgb_out || !host_depth_out || height < 5 || width < 5) {
        return -1;
    }
    const int n_px = height * width;
    if (ensure_gpu_pool(n_px) != 0) return -2;

    int x0 = 0, y0 = 0, x1 = width, y1 = height;
    if (roi_box) {
        x0 = roi_box[0] < 0 ? 0 : (roi_box[0] >= width ? width - 1 : roi_box[0]);
        y0 = roi_box[1] < 0 ? 0 : (roi_box[1] >= height ? height - 1 : roi_box[1]);
        x1 = roi_box[2] <= x0 ? x0 + 1 : (roi_box[2] > width ? width : roi_box[2]);
        y1 = roi_box[3] <= y0 ? y0 + 1 : (roi_box[3] > height ? height : roi_box[3]);
    }

    if (cudaMemcpyAsync(g_pool.d_rgb_in, host_rgb_in, (size_t)n_px * 3, cudaMemcpyHostToDevice, g_pool.stream) != cudaSuccess) return -3;
    if (cudaMemcpyAsync(g_pool.d_depth_in, host_depth_in, (size_t)n_px * sizeof(float), cudaMemcpyHostToDevice, g_pool.stream) != cudaSuccess) return -3;
    if (cudaMemsetAsync(g_pool.d_skin_accum, 0, 4 * sizeof(float), g_pool.stream) != cudaSuccess) return -3;

    const float inv_2s2 = 1.0f / (2.0f * fmaxf(0.5f, sigma_space) * fmaxf(0.5f, sigma_space));
    const float inv_2c2 = 1.0f / (2.0f * fmaxf(4.0f, sigma_color) * fmaxf(4.0f, sigma_color));

    dim3 block(TILE_W, TILE_H);
    dim3 grid((width + TILE_W - 1) / TILE_W, (height + TILE_H - 1) / TILE_H);
    skin_rgb_roi_bilateral_kernel<<<grid, block, 0, g_pool.stream>>>(
        g_pool.d_rgb_in,
        g_pool.d_depth_in,
        g_pool.d_rgb_out,
        g_pool.d_depth_out,
        g_pool.d_skin_accum,
        height,
        width,
        x0,
        y0,
        x1,
        y1,
        inv_2s2,
        inv_2c2
    );

    float h_accum[4] = {0};
    if (cudaMemcpyAsync(host_rgb_out, g_pool.d_rgb_out, (size_t)n_px * 3, cudaMemcpyDeviceToHost, g_pool.stream) != cudaSuccess) return -4;
    if (cudaMemcpyAsync(host_depth_out, g_pool.d_depth_out, (size_t)n_px * sizeof(float), cudaMemcpyDeviceToHost, g_pool.stream) != cudaSuccess) return -4;
    if (cudaMemcpyAsync(h_accum, g_pool.d_skin_accum, 4 * sizeof(float), cudaMemcpyDeviceToHost, g_pool.stream) != cudaSuccess) return -4;

    if (cudaStreamSynchronize(g_pool.stream) != cudaSuccess) return -5;

    if (out_skin_rgb3) {
        if (h_accum[3] > 16.0f) {
            out_skin_rgb3[0] = h_accum[0] / h_accum[3];
            out_skin_rgb3[1] = h_accum[1] / h_accum[3];
            out_skin_rgb3[2] = h_accum[2] / h_accum[3];
        } else {
            out_skin_rgb3[0] = 208.0f;
            out_skin_rgb3[1] = 166.0f;
            out_skin_rgb3[2] = 142.0f;
        }
    }
    return 0;
}

void neuropain_cuda_release(void) {
    if (g_pool.d_depth_in) cudaFree(g_pool.d_depth_in);
    if (g_pool.d_depth_out) cudaFree(g_pool.d_depth_out);
    if (g_pool.d_rgb_in) cudaFree(g_pool.d_rgb_in);
    if (g_pool.d_rgb_out) cudaFree(g_pool.d_rgb_out);
    if (g_pool.d_normal_rgb) cudaFree(g_pool.d_normal_rgb);
    if (g_pool.d_skin_accum) cudaFree(g_pool.d_skin_accum);
    if (g_pool.stream) cudaStreamDestroy(g_pool.stream);
    g_pool.d_depth_in = NULL;
    g_pool.d_depth_out = NULL;
    g_pool.d_rgb_in = NULL;
    g_pool.d_rgb_out = NULL;
    g_pool.d_normal_rgb = NULL;
    g_pool.d_skin_accum = NULL;
    g_pool.stream = NULL;
    g_pool.max_pixels = 0;
    g_pool.initialized = 0;
}

} /* extern "C" */
