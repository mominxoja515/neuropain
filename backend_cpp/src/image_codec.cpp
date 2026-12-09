#include "image_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <png.h>
#include <turbojpeg.h>
#include <zlib.h>

namespace neuropain {

namespace {

constexpr char kB64Table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

const int8_t* get_b64_lut() {
    static int8_t lut[256];
    static bool ready = false;
    if (!ready) {
        std::memset(lut, -1, sizeof(lut));
        for (int i = 0; i < 64; ++i) lut[static_cast<unsigned char>(kB64Table[i])] = static_cast<int8_t>(i);
        ready = true;
    }
    return lut;
}

void png_vec_write_cb(png_structp png_ptr, png_bytep data, png_size_t length) {
    auto* buf = reinterpret_cast<std::vector<uint8_t>*>(png_get_io_ptr(png_ptr));
    buf->insert(buf->end(), data, data + length);
}

struct PngReadCursor {
    const uint8_t* ptr;
    size_t size;
    size_t offset;
};

void png_mem_read_cb(png_structp png_ptr, png_bytep out, png_size_t len) {
    auto* cur = reinterpret_cast<PngReadCursor*>(png_get_io_ptr(png_ptr));
    if (cur->offset + len > cur->size) {
        png_error(png_ptr, "EOF");
        return;
    }
    std::memcpy(out, cur->ptr + cur->offset, len);
    cur->offset += len;
}

bool decode_png_bytes(const uint8_t* bytes, size_t len, ImageRGB& out) {
    if (len < 8 || png_sig_cmp(bytes, 0, 8) != 0) return false;
    png_structp png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png_ptr) return false;
    png_infop info_ptr = png_create_info_struct(png_ptr);
    if (!info_ptr) {
        png_destroy_read_struct(&png_ptr, nullptr, nullptr);
        return false;
    }
    if (setjmp(png_jmpbuf(png_ptr))) {
        png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
        return false;
    }
    PngReadCursor cur{bytes, len, 0};
    png_set_read_fn(png_ptr, &cur, png_mem_read_cb);
    png_read_info(png_ptr, info_ptr);

    png_uint_32 w = png_get_image_width(png_ptr, info_ptr);
    png_uint_32 h = png_get_image_height(png_ptr, info_ptr);
    int color_type = png_get_color_type(png_ptr, info_ptr);
    int bit_depth = png_get_bit_depth(png_ptr, info_ptr);

    if (bit_depth == 16) png_set_strip_16(png_ptr);
    if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png_ptr);
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png_ptr);
    if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(png_ptr);
    if (color_type & PNG_COLOR_MASK_ALPHA) png_set_strip_alpha(png_ptr);
    png_read_update_info(png_ptr, info_ptr);

    out.width = static_cast<int>(w);
    out.height = static_cast<int>(h);
    out.data.resize(static_cast<size_t>(w) * h * 3);

    std::vector<png_bytep> rows(h);
    for (png_uint_32 y = 0; y < h; ++y) {
        rows[y] = out.data.data() + static_cast<size_t>(y) * w * 3;
    }
    png_read_image(png_ptr, rows.data());
    png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
    return true;
}

} // namespace

std::vector<uint8_t> base64_decode(std::string_view input) {
    auto comma = input.find(',');
    if (comma != std::string_view::npos && comma < 64) {
        input = input.substr(comma + 1);
    }
    const int8_t* lut = get_b64_lut();
    std::vector<uint8_t> out;
    out.reserve((input.size() * 3) / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : input) {
        int8_t v = lut[c];
        if (v < 0) continue;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

std::string base64_encode(const uint8_t* data, size_t len) {
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    size_t i = 0;
    while (i + 2 < len) {
        uint32_t n = (static_cast<uint32_t>(data[i]) << 16) |
                     (static_cast<uint32_t>(data[i + 1]) << 8) |
                     static_cast<uint32_t>(data[i + 2]);
        out.push_back(kB64Table[(n >> 18) & 63]);
        out.push_back(kB64Table[(n >> 12) & 63]);
        out.push_back(kB64Table[(n >> 6) & 63]);
        out.push_back(kB64Table[n & 63]);
        i += 3;
    }
    if (i < len) {
        uint32_t n = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) n |= static_cast<uint32_t>(data[i + 1]) << 8;
        out.push_back(kB64Table[(n >> 18) & 63]);
        out.push_back(kB64Table[(n >> 12) & 63]);
        out.push_back(i + 1 < len ? kB64Table[(n >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

bool decode_image_bytes(const uint8_t* bytes, size_t len, ImageRGB& out) {
    if (!bytes || len < 16) return false;
    // PNG magic header
    if (bytes[0] == 0x89 && bytes[1] == 'P' && bytes[2] == 'N' && bytes[3] == 'G') {
        return decode_png_bytes(bytes, len, out);
    }
    // Fast SIMD TurboJPEG decode
    thread_local tjhandle tj = tjInitDecompress();
    if (!tj) return false;
    int w = 0, h = 0, subsamp = 0, colorspace = 0;
    if (tjDecompressHeader3(tj, bytes, static_cast<unsigned long>(len), &w, &h, &subsamp, &colorspace) != 0) {
        return false;
    }
    if (w <= 0 || h <= 0 || w > 8192 || h > 8192) return false;
    out.width = w;
    out.height = h;
    out.data.resize(static_cast<size_t>(w) * h * 3);
    if (tjDecompress2(tj, bytes, static_cast<unsigned long>(len), out.data.data(), w, 0, h, TJPF_RGB, TJFLAG_FASTDCT) != 0) {
        return false;
    }
    return true;
}

bool decode_base64_image(std::string_view b64, ImageRGB& out) {
    if (b64.size() < 24) return false;
    auto bytes = base64_decode(b64);
    if (bytes.size() < 16) return false;
    return decode_image_bytes(bytes.data(), bytes.size(), out);
}

bool encode_rgb_jpeg_bytes(const ImageRGB& rgb, int quality, std::vector<uint8_t>& out) {
    if (rgb.empty()) return false;
    thread_local tjhandle tj = tjInitCompress();
    if (!tj) return false;
    unsigned char* jpeg_buf = nullptr;
    unsigned long jpeg_size = 0;
    const int q = std::max(30, std::min(95, quality));
    int rc = tjCompress2(
        tj,
        rgb.data.data(),
        rgb.width,
        0,
        rgb.height,
        TJPF_RGB,
        &jpeg_buf,
        &jpeg_size,
        TJSAMP_420,
        q,
        TJFLAG_FASTDCT
    );
    if (rc != 0 || !jpeg_buf || jpeg_size == 0) {
        if (jpeg_buf) tjFree(jpeg_buf);
        return false;
    }
    out.assign(jpeg_buf, jpeg_buf + jpeg_size);
    tjFree(jpeg_buf);
    return true;
}

static std::string encode_png_generic(const uint8_t* pixels, int width, int height, int channels) {
    if (!pixels || width <= 0 || height <= 0) return "";
    png_structp png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png_ptr) return "";
    png_infop info_ptr = png_create_info_struct(png_ptr);
    if (!info_ptr) {
        png_destroy_write_struct(&png_ptr, nullptr);
        return "";
    }
    std::vector<uint8_t> out_bytes;
    out_bytes.reserve(static_cast<size_t>(width) * height * channels / 2);
    if (setjmp(png_jmpbuf(png_ptr))) {
        png_destroy_write_struct(&png_ptr, &info_ptr);
        return "";
    }
    png_set_write_fn(png_ptr, &out_bytes, png_vec_write_cb, nullptr);
    png_set_compression_level(png_ptr, 1); // Z_BEST_SPEED -> ~1ms PNG encode!
    png_set_filter(png_ptr, 0, PNG_FILTER_SUB);
    png_set_IHDR(
        png_ptr, info_ptr,
        static_cast<png_uint_32>(width), static_cast<png_uint_32>(height),
        8,
        channels == 1 ? PNG_COLOR_TYPE_GRAY : PNG_COLOR_TYPE_RGB,
        PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT
    );
    png_write_info(png_ptr, info_ptr);
    std::vector<png_bytep> rows(static_cast<size_t>(height));
    for (int y = 0; y < height; ++y) {
        rows[y] = const_cast<png_bytep>(pixels + static_cast<size_t>(y) * width * channels);
    }
    png_write_image(png_ptr, rows.data());
    png_write_end(png_ptr, nullptr);
    png_destroy_write_struct(&png_ptr, &info_ptr);
    return "data:image/png;base64," + base64_encode(out_bytes.data(), out_bytes.size());
}

std::string encode_gray_png_data_url(const uint8_t* gray, int width, int height) {
    return encode_png_generic(gray, width, height, 1);
}

std::string encode_rgb_png_data_url(const uint8_t* rgb, int width, int height) {
    return encode_png_generic(rgb, width, height, 3);
}

ImageRGB resize_bilinear_rgb(const ImageRGB& src, int dst_w, int dst_h) {
    ImageRGB dst;
    if (src.empty() || dst_w <= 0 || dst_h <= 0) return dst;
    if (src.width == dst_w && src.height == dst_h) return src;
    dst.width = dst_w;
    dst.height = dst_h;
    dst.data.resize(static_cast<size_t>(dst_w) * dst_h * 3);

    const float sx = static_cast<float>(src.width) / static_cast<float>(dst_w);
    const float sy = static_cast<float>(src.height) / static_cast<float>(dst_h);

    #pragma omp parallel for schedule(static) if(dst_h >= 120)
    for (int y = 0; y < dst_h; ++y) {
        const float fy = std::clamp((y + 0.5f) * sy - 0.5f, 0.0f, static_cast<float>(src.height - 1));
        const int y0 = static_cast<int>(fy);
        const int y1 = std::min(y0 + 1, src.height - 1);
        const float wy1 = fy - y0;
        const float wy0 = 1.0f - wy1;
        const uint8_t* r0 = src.data.data() + static_cast<size_t>(y0) * src.width * 3;
        const uint8_t* r1 = src.data.data() + static_cast<size_t>(y1) * src.width * 3;
        uint8_t* out_row = dst.data.data() + static_cast<size_t>(y) * dst_w * 3;

        for (int x = 0; x < dst_w; ++x) {
            const float fx = std::clamp((x + 0.5f) * sx - 0.5f, 0.0f, static_cast<float>(src.width - 1));
            const int x0 = static_cast<int>(fx);
            const int x1 = std::min(x0 + 1, src.width - 1);
            const float wx1 = fx - x0;
            const float wx0 = 1.0f - wx1;

            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx1;
            const float w10 = wy1 * wx0;
            const float w11 = wy1 * wx1;

            for (int c = 0; c < 3; ++c) {
                float v = r0[x0 * 3 + c] * w00 + r0[x1 * 3 + c] * w01 +
                          r1[x0 * 3 + c] * w10 + r1[x1 * 3 + c] * w11;
                out_row[x * 3 + c] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(v)), 0, 255));
            }
        }
    }
    return dst;
}

ImageRGB crop_rgb(const ImageRGB& src, int x0, int y0, int x1, int y1) {
    ImageRGB out;
    if (src.empty()) return out;
    x0 = std::clamp(x0, 0, src.width - 1);
    y0 = std::clamp(y0, 0, src.height - 1);
    x1 = std::clamp(x1, x0 + 1, src.width);
    y1 = std::clamp(y1, y0 + 1, src.height);
    out.width = x1 - x0;
    out.height = y1 - y0;
    out.data.resize(static_cast<size_t>(out.width) * out.height * 3);
    for (int y = 0; y < out.height; ++y) {
        std::memcpy(
            out.data.data() + static_cast<size_t>(y) * out.width * 3,
            src.data.data() + (static_cast<size_t>(y0 + y) * src.width + x0) * 3,
            static_cast<size_t>(out.width) * 3
        );
    }
    return out;
}

ImageRGB crop_box_square_replicate(const ImageRGB& src, const RectF& bbox, int out_size, float expand) {
    if (src.empty() || out_size <= 0) return {};
    const float bw = std::max(16.0f, bbox.x1 - bbox.x0);
    const float bh = std::max(16.0f, bbox.y1 - bbox.y0);
    const float cx = 0.5f * (bbox.x0 + bbox.x1);
    const float cy = 0.5f * (bbox.y0 + bbox.y1) - bh * 0.08f;
    const float side = std::max(bw, bh) * expand;
    const float half = side * 0.5f;
    const float sx0 = cx - half;
    const float sy0 = cy - half;
    const float step = side / static_cast<float>(out_size);

    ImageRGB dst;
    dst.width = out_size;
    dst.height = out_size;
    dst.data.resize(static_cast<size_t>(out_size) * out_size * 3);

    #pragma omp parallel for schedule(static) if(out_size >= 120)
    for (int y = 0; y < out_size; ++y) {
        const float fy = std::clamp(sy0 + (y + 0.5f) * step, 0.0f, static_cast<float>(src.height - 1));
        const int y0 = static_cast<int>(fy);
        const int y1 = std::min(y0 + 1, src.height - 1);
        const float wy1 = fy - y0;
        const float wy0 = 1.0f - wy1;
        const uint8_t* r0 = src.data.data() + static_cast<size_t>(y0) * src.width * 3;
        const uint8_t* r1 = src.data.data() + static_cast<size_t>(y1) * src.width * 3;
        uint8_t* out_row = dst.data.data() + static_cast<size_t>(y) * out_size * 3;

        for (int x = 0; x < out_size; ++x) {
            const float fx = std::clamp(sx0 + (x + 0.5f) * step, 0.0f, static_cast<float>(src.width - 1));
            const int x0 = static_cast<int>(fx);
            const int x1 = std::min(x0 + 1, src.width - 1);
            const float wx1 = fx - x0;
            const float wx0 = 1.0f - wx1;
            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx1;
            const float w10 = wy1 * wx0;
            const float w11 = wy1 * wx1;
            for (int c = 0; c < 3; ++c) {
                float v = r0[x0 * 3 + c] * w00 + r0[x1 * 3 + c] * w01 +
                          r1[x0 * 3 + c] * w10 + r1[x1 * 3 + c] * w11;
                out_row[x * 3 + c] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(v)), 0, 255));
            }
        }
    }
    return dst;
}

RectF fallback_skin_face_box(const ImageRGB& rgb) {
    if (rgb.empty()) return {0.0f, 0.0f, 100.0f, 100.0f};
    int min_x = rgb.width, max_x = 0, min_y = rgb.height, max_y = 0, hits = 0;
    const int step = std::max(1, std::min(rgb.width, rgb.height) / 120);
    for (int y = rgb.height / 12; y < (rgb.height * 11) / 12; y += step) {
        const uint8_t* row = rgb.data.data() + static_cast<size_t>(y) * rgb.width * 3;
        for (int x = rgb.width / 10; x < (rgb.width * 9) / 10; x += step) {
            float r = row[x * 3 + 0];
            float g = row[x * 3 + 1];
            float b = row[x * 3 + 2];
            float y_val = 0.299f * r + 0.587f * g + 0.114f * b;
            float cr = 128.0f + 0.5f * r - 0.418688f * g - 0.081312f * b;
            float cb = 128.0f - 0.168736f * r - 0.331264f * g + 0.5f * b;
            if (y_val >= 42.0f && y_val <= 248.0f && cr >= 131.0f && cr <= 178.0f && cb >= 76.0f && cb <= 131.0f) {
                if (x < min_x) min_x = x;
                if (x > max_x) max_x = x;
                if (y < min_y) min_y = y;
                if (y > max_y) max_y = y;
                ++hits;
            }
        }
    }
    if (hits > 24 && (max_x - min_x) >= 24 && (max_y - min_y) >= 24) {
        float bw = static_cast<float>(max_x - min_x);
        float bh = std::min(static_cast<float>(max_y - min_y), bw * 1.38f);
        return {static_cast<float>(min_x), static_cast<float>(min_y), static_cast<float>(max_x), min_y + std::max(32.0f, bh)};
    }
    return {rgb.width * 0.25f, rgb.height * 0.14f, rgb.width * 0.75f, rgb.height * 0.74f};
}

FrameLightingStats evaluate_frame_lighting(const ImageRGB& rgb) {
    FrameLightingStats st;
    if (rgb.empty()) return st;
    double sum_l = 0.0, sum_l2 = 0.0, sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
    size_t cnt = 0;
    const int step = std::max(1, std::min(rgb.width, rgb.height) / 64);
    for (int y = rgb.height / 6; y < (rgb.height * 5) / 6; y += step) {
        const uint8_t* row = rgb.data.data() + static_cast<size_t>(y) * rgb.width * 3;
        for (int x = rgb.width / 5; x < (rgb.width * 4) / 5; x += step) {
            float r = row[x * 3 + 0];
            float g = row[x * 3 + 1];
            float b = row[x * 3 + 2];
            float lum = 0.299f * r + 0.587f * g + 0.114f * b;
            sum_l += lum;
            sum_l2 += lum * lum;
            sum_r += r;
            sum_g += g;
            sum_b += b;
            ++cnt;
        }
    }
    if (cnt > 0) {
        double mean = sum_l / cnt;
        double var = std::max(0.0, (sum_l2 / cnt) - mean * mean);
        st.mean_luma = static_cast<float>(mean);
        st.contrast = static_cast<float>(std::sqrt(var) / std::max(1.0, mean));
        st.mean_rgb = {
            static_cast<float>(sum_r / cnt),
            static_cast<float>(sum_g / cnt),
            static_cast<float>(sum_b / cnt)
        };
        st.lighting_ok = (mean >= 42.0 && mean <= 238.0);
    }
    return st;
}

} // namespace neuropain
