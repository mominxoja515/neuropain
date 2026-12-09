#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace neuropain {

struct ImageRGB {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data; // tightly packed H * W * 3 (RGB)

    bool empty() const { return width <= 0 || height <= 0 || data.size() < static_cast<size_t>(width) * height * 3; }
};

struct RectF {
    float x0 = 0.0f;
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
};

// Fast Base64 codec (strips optional "data:image/...;base64," prefix automatically)
std::vector<uint8_t> base64_decode(std::string_view input);
std::string base64_encode(const uint8_t* data, size_t len);

// Decode JPEG/PNG bytes (or Base64 data URL) into RGB24 via SIMD libturbojpeg / libpng
bool decode_image_bytes(const uint8_t* bytes, size_t len, ImageRGB& out);
bool decode_base64_image(std::string_view b64, ImageRGB& out);

// Fast PNG encoding -> "data:image/png;base64,..."
std::string encode_gray_png_data_url(const uint8_t* gray, int width, int height);
std::string encode_rgb_png_data_url(const uint8_t* rgb, int width, int height);
// Fast SIMD TurboJPEG encoding strictly for browser visual preview rendering (NEVER fed to measurements!)
bool encode_rgb_jpeg_bytes(const ImageRGB& rgb, int quality, std::vector<uint8_t>& out);

// OpenMP-accelerated image geometry operations
ImageRGB resize_bilinear_rgb(const ImageRGB& src, int dst_w, int dst_h);
ImageRGB crop_rgb(const ImageRGB& src, int x0, int y0, int x1, int y1);
ImageRGB crop_box_square_replicate(const ImageRGB& src, const RectF& bbox, int out_size, float expand = 1.58f);

// Fast YCrCb skin-region fallback bounding box when FaceBoxes misses extreme occlusion
RectF fallback_skin_face_box(const ImageRGB& rgb);

// Quick lighting & skin chrominance stats on an RGB frame
struct FrameLightingStats {
    float mean_luma = 128.0f;
    float contrast = 0.0f;
    std::array<float, 3> mean_rgb = {180.0f, 145.0f, 130.0f};
    bool lighting_ok = true;
};
FrameLightingStats evaluate_frame_lighting(const ImageRGB& rgb);

} // namespace neuropain
