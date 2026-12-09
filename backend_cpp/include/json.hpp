#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace neuropain {

class Json {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };
    using Array = std::vector<Json>;
    using Object = std::map<std::string, Json>;

    Json() : val_(std::monostate{}) {}
    Json(std::nullptr_t) : val_(std::monostate{}) {}
    Json(bool b) : val_(b) {}
    Json(int v) : val_(static_cast<double>(v)) {}
    Json(int64_t v) : val_(static_cast<double>(v)) {}
    Json(uint32_t v) : val_(static_cast<double>(v)) {}
    Json(size_t v) : val_(static_cast<double>(v)) {}
    Json(float v) : val_(static_cast<double>(v)) {}
    Json(double v) : val_(v) {}
    Json(const char* s) : val_(std::string(s ? s : "")) {}
    Json(std::string s) : val_(std::move(s)) {}
    Json(Array a) : val_(std::move(a)) {}
    Json(Object o) : val_(std::move(o)) {}

    static Json array(Array a = {}) { return Json(std::move(a)); }
    static Json object(Object o = {}) { return Json(std::move(o)); }

    Type type() const { return static_cast<Type>(val_.index()); }
    bool is_null() const { return std::holds_alternative<std::monostate>(val_); }
    bool is_bool() const { return std::holds_alternative<bool>(val_); }
    bool is_number() const { return std::holds_alternative<double>(val_); }
    bool is_string() const { return std::holds_alternative<std::string>(val_); }
    bool is_array() const { return std::holds_alternative<Array>(val_); }
    bool is_object() const { return std::holds_alternative<Object>(val_); }

    bool as_bool(bool def = false) const {
        if (auto* p = std::get_if<bool>(&val_)) return *p;
        if (auto* d = std::get_if<double>(&val_)) return *d != 0.0;
        return def;
    }
    double as_double(double def = 0.0) const {
        if (auto* p = std::get_if<double>(&val_)) return std::isfinite(*p) ? *p : def;
        if (auto* b = std::get_if<bool>(&val_)) return *b ? 1.0 : 0.0;
        if (auto* s = std::get_if<std::string>(&val_)) {
            try { return std::stod(*s); } catch (...) { return def; }
        }
        return def;
    }
    int as_int(int def = 0) const { return static_cast<int>(std::llround(as_double(def))); }
    const std::string& as_string() const {
        static const std::string empty;
        if (auto* p = std::get_if<std::string>(&val_)) return *p;
        return empty;
    }
    const Array& as_array() const {
        static const Array empty;
        if (auto* p = std::get_if<Array>(&val_)) return *p;
        return empty;
    }
    Array& as_array_mut() {
        if (!is_array()) val_ = Array{};
        return std::get<Array>(val_);
    }
    const Object& as_object() const {
        static const Object empty;
        if (auto* p = std::get_if<Object>(&val_)) return *p;
        return empty;
    }
    Object& as_object_mut() {
        if (!is_object()) val_ = Object{};
        return std::get<Object>(val_);
    }

    void push_back(Json v) { as_array_mut().push_back(std::move(v)); }

    bool contains(const std::string& k) const {
        if (auto* o = std::get_if<Object>(&val_)) return o->find(k) != o->end();
        return false;
    }

    Json& operator[](const std::string& k) { return as_object_mut()[k]; }
    const Json& at_or_null(const std::string& k) const {
        static const Json null_j;
        if (auto* o = std::get_if<Object>(&val_)) {
            auto it = o->find(k);
            if (it != o->end()) return it->second;
        }
        return null_j;
    }

    std::string get_string(const std::string& k, const std::string& def = "") const {
        const auto& v = at_or_null(k);
        return v.is_string() ? v.as_string() : def;
    }
    double get_double(const std::string& k, double def = 0.0) const {
        const auto& v = at_or_null(k);
        return (v.is_number() || v.is_string()) ? v.as_double(def) : def;
    }
    int get_int(const std::string& k, int def = 0) const {
        const auto& v = at_or_null(k);
        return (v.is_number() || v.is_string()) ? v.as_int(def) : def;
    }
    bool get_bool(const std::string& k, bool def = false) const {
        const auto& v = at_or_null(k);
        return (v.is_bool() || v.is_number()) ? v.as_bool(def) : def;
    }

    static std::string escape_string(std::string_view s) {
        std::string out;
        out.reserve(s.size() + 2);
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        out.push_back('"');
        return out;
    }

    std::string dump() const {
        std::string out;
        out.reserve(256);
        dump_into(out);
        return out;
    }

    void dump_into(std::string& out) const {
        switch (type()) {
            case Type::Null: out += "null"; break;
            case Type::Bool: out += (std::get<bool>(val_) ? "true" : "false"); break;
            case Type::Number: {
                double d = std::get<double>(val_);
                if (!std::isfinite(d)) {
                    out += "0";
                } else {
                    double iv = std::trunc(d);
                    if (std::abs(d - iv) < 1e-12 && std::abs(d) < 9e15) {
                        char buf[32];
                        std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(iv));
                        out += buf;
                    } else {
                        char buf[48];
                        std::snprintf(buf, sizeof(buf), "%.6g", d);
                        out += buf;
                    }
                }
                break;
            }
            case Type::String: out += escape_string(std::get<std::string>(val_)); break;
            case Type::Array: {
                const auto& a = std::get<Array>(val_);
                out.push_back('[');
                for (size_t i = 0; i < a.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    a[i].dump_into(out);
                }
                out.push_back(']');
                break;
            }
            case Type::Object: {
                const auto& o = std::get<Object>(val_);
                out.push_back('{');
                bool first = true;
                for (const auto& [k, v] : o) {
                    if (!first) out.push_back(',');
                    first = false;
                    out += escape_string(k);
                    out.push_back(':');
                    v.dump_into(out);
                }
                out.push_back('}');
                break;
            }
        }
    }

    static bool parse(std::string_view src, Json& out) {
        size_t pos = 0;
        if (!parse_value(src, pos, out, 0)) return false;
        skip_ws(src, pos);
        return pos == src.size();
    }

    static Json parse_or_null(std::string_view src) {
        Json j;
        if (parse(src, j)) return j;
        return Json(nullptr);
    }

private:
    std::variant<std::monostate, bool, double, std::string, Array, Object> val_;

    static void skip_ws(std::string_view s, size_t& pos) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
    }

    static bool parse_string(std::string_view s, size_t& pos, std::string& out) {
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= s.size()) return false;
                char e = s[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos + 4 > s.size()) return false;
                        unsigned int cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s[pos++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                            else return false;
                        }
                        // Handle UTF-16 surrogate pair
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                            unsigned int lo = 0;
                            bool ok_lo = true;
                            for (int k = 0; k < 4; ++k) {
                                char h = s[pos + 2 + k];
                                lo <<= 4;
                                if (h >= '0' && h <= '9') lo |= (h - '0');
                                else if (h >= 'a' && h <= 'f') lo |= (h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') lo |= (h - 'A' + 10);
                                else { ok_lo = false; break; }
                            }
                            if (ok_lo && lo >= 0xDC00 && lo <= 0xDFFF) {
                                pos += 6;
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else if (cp < 0x10000) {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    static bool parse_value(std::string_view s, size_t& pos, Json& out, int depth) {
        if (depth > 96) return false;
        skip_ws(s, pos);
        if (pos >= s.size()) return false;
        char c = s[pos];
        if (c == 'n') {
            if (s.substr(pos, 4) == "null") { pos += 4; out = Json(nullptr); return true; }
            return false;
        }
        if (c == 't') {
            if (s.substr(pos, 4) == "true") { pos += 4; out = Json(true); return true; }
            return false;
        }
        if (c == 'f') {
            if (s.substr(pos, 5) == "false") { pos += 5; out = Json(false); return true; }
            return false;
        }
        if (c == '"') {
            std::string str;
            if (!parse_string(s, pos, str)) return false;
            out = Json(std::move(str));
            return true;
        }
        if (c == '[') {
            ++pos;
            Array arr;
            skip_ws(s, pos);
            if (pos < s.size() && s[pos] == ']') { ++pos; out = Json(std::move(arr)); return true; }
            while (pos < s.size()) {
                Json elem;
                if (!parse_value(s, pos, elem, depth + 1)) return false;
                arr.push_back(std::move(elem));
                skip_ws(s, pos);
                if (pos >= s.size()) return false;
                if (s[pos] == ']') { ++pos; out = Json(std::move(arr)); return true; }
                if (s[pos] != ',') return false;
                ++pos;
            }
            return false;
        }
        if (c == '{') {
            ++pos;
            Object obj;
            skip_ws(s, pos);
            if (pos < s.size() && s[pos] == '}') { ++pos; out = Json(std::move(obj)); return true; }
            while (pos < s.size()) {
                skip_ws(s, pos);
                std::string key;
                if (!parse_string(s, pos, key)) return false;
                skip_ws(s, pos);
                if (pos >= s.size() || s[pos] != ':') return false;
                ++pos;
                Json val;
                if (!parse_value(s, pos, val, depth + 1)) return false;
                obj[std::move(key)] = std::move(val);
                skip_ws(s, pos);
                if (pos >= s.size()) return false;
                if (s[pos] == '}') { ++pos; out = Json(std::move(obj)); return true; }
                if (s[pos] != ',') return false;
                ++pos;
            }
            return false;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t start = pos;
            if (s[pos] == '-') ++pos;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
            if (pos < s.size() && s[pos] == '.') {
                ++pos;
                while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
            }
            if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
                ++pos;
                if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
                while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
            }
            std::string num_str(s.substr(start, pos - start));
            char* endp = nullptr;
            double d = std::strtod(num_str.c_str(), &endp);
            if (endp == num_str.c_str()) return false;
            out = Json(d);
            return true;
        }
        return false;
    }
};

} // namespace neuropain
