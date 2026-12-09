#include "web_bridge_node.hpp"
#include "image_codec.hpp"
#include "neuropain_core.h"
#include "ort_runtime.hpp"

#ifdef NEUROPAIN_HAS_CUDA
#include "neuropain_cuda.h"
#endif

#include <arpa/inet.h>
#include <curl/curl.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <omp.h>
#include <openssl/sha.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <iostream>
#include <sstream>

namespace neuropain {

namespace {

constexpr size_t kMaxHttpBodyBytes = 128ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxWsFrameBytes = 32ULL * 1024ULL * 1024ULL;
constexpr size_t kClientQueueMax = 32;

const char* kFastMobileCamHtml = R"HTML(<!DOCTYPE html>
<html lang="uz">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no"/>
<title>NeuroPain AI • HD Telefon Kamerasi</title>
<style>
*{box-sizing:border-box;margin:0;padding:0;font-family:system-ui,-apple-system,sans-serif}
body{background:#020617;color:#f8fafc;min-height:100dvh;display:flex;flex-direction:column;justify-content:space-between;padding:12px;gap:10px}
.bar{display:flex;align-items:center;justify-content:space-between;background:#0f172a;border:1px solid #1e293b;border-radius:14px;padding:10px 14px}
.title{font-size:13px;font-weight:800}.sub{font-size:11px;color:#38bdf8;font-family:monospace;margin-top:2px}
.pill{font-size:11px;font-weight:800;padding:4px 10px;border-radius:99px;background:rgba(245,158,11,.2);color:#fcd34d}
.pill.ok{background:rgba(16,185,129,.22);color:#6ee7b7}
.view{position:relative;flex:1;background:#000;border:1px solid #1e293b;border-radius:16px;overflow:hidden;display:flex;align-items:center;justify-content:center;min-height:58dvh}
video{width:100%;height:100%;max-height:72dvh;object-fit:cover}
video.mirror{transform:scaleX(-1)}
.err{position:absolute;inset:16px;margin:auto;max-height:fit-content;background:rgba(15,23,42,.95);border:1px solid rgba(245,158,11,.5);border-radius:16px;padding:16px;text-align:center;font-size:12px;line-height:1.45}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:10px}
button,.fbtn{border:none;border-radius:12px;padding:13px 10px;font-size:12px;font-weight:800;cursor:pointer;text-align:center;color:#fff}
.b1{background:#0f172a;border:1px solid rgba(56,189,248,.45);color:#7dd3fc}
.b2,.fbtn{background:linear-gradient(90deg,#0284c7,#0d9488);display:inline-block}
</style>
</head>
<body>
<div class="bar">
  <div>
    <div class="title">NeuroPain AI • HD Kamera</div>
    <div class="sub" id="metaTxt">Ulanyapti...</div>
  </div>
  <span class="pill" id="stPill">Kutilmoqda</span>
</div>
<div class="view">
  <video id="vid" playsinline autoplay muted class="mirror"></video>
  <div class="err" id="errBox" style="display:none">
    <div id="errMsg" style="color:#fde68a;font-weight:700;margin-bottom:10px"></div>
    <label class="fbtn">Kamera orqali uzatish<input type="file" accept="video/*" capture="user" id="fileInp" style="display:none"/></label>
  </div>
</div>
<div class="btns">
  <button class="b1" id="flipBtn" type="button">Old / Orqa kamera</button>
  <button class="b2" id="retryBtn" type="button">Kamerani yangilash</button>
</div>
<script>
(function(){
  const params = new URLSearchParams(location.search);
  const session = params.get('session') || 'default';
  const vid = document.getElementById('vid');
  const stPill = document.getElementById('stPill');
  const metaTxt = document.getElementById('metaTxt');
  const errBox = document.getElementById('errBox');
  const errMsg = document.getElementById('errMsg');
  let facing = 'user', stream = null, ws = null, pc = null, rtcReady = false, enc = false;
  const cvs = document.createElement('canvas');
  metaTxt.textContent = 'Session: ' + session;
  function connectWs(){
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const port = location.protocol === 'https:' ? (location.port || '8443') : '8000';
    ws = new WebSocket(proto + '//' + location.hostname + ':' + port + '/ws/camera/' + encodeURIComponent(session) + '?role=mobile');
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => { stPill.textContent = 'Ulandi (HD)'; stPill.className = 'pill ok'; if (stream) negotiateRtc(); };
    ws.onclose = () => { stPill.textContent = 'Qayta ulanmoqda...'; stPill.className = 'pill'; rtcReady = false; setTimeout(connectWs, 1200); };
    ws.onmessage = async (ev) => {
      if (typeof ev.data !== 'string') return;
      try {
        const m = JSON.parse(ev.data);
        if (m.type === 'peer_status') {
          stPill.textContent = m.desktopConnected ? 'Kompyuter ulandi' : 'Server ulandi';
          stPill.className = 'pill ok';
          if (m.desktopConnected && stream) { rtcReady = false; negotiateRtc(); }
        } else if (m.type === 'webrtc_track_ready') { rtcReady = true; }
        else if (m.type === 'answer' && m.sdp && pc) { await pc.setRemoteDescription(new RTCSessionDescription(m.sdp)); }
        else if (m.type === 'ice-candidate' && m.candidate && pc) { await pc.addIceCandidate(new RTCIceCandidate(m.candidate)); }
        else if (m.type === 'switch_lens') { facing = facing === 'user' ? 'environment' : 'user'; startCam(); }
      } catch(e){}
    };
  }
  async function negotiateRtc(){
    try {
      if (pc) pc.close();
      pc = new RTCPeerConnection({ iceServers: [{ urls: 'stun:stun.l.google.com:19302' }] });
      stream.getVideoTracks().forEach(t => pc.addTrack(t, stream));
      pc.onicecandidate = e => { if (e.candidate && ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'ice-candidate', candidate: e.candidate })); };
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'offer', sdp: pc.localDescription }));
    } catch(e){}
  }
  async function startCam(){
    errBox.style.display = 'none';
    vid.className = facing === 'user' ? 'mirror' : '';
    try {
      if (stream) stream.getTracks().forEach(t => t.stop());
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw new Error('Brauzer kamera ruxsatini HTTPS rejimida talab qiladi.');
      stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
      vid.srcObject = stream; await vid.play();
      const vw = vid.videoWidth || 1280, vh = vid.videoHeight || 720;
      metaTxt.textContent = 'Session: ' + session + ' • ' + vw + 'x' + vh;
      if (ws && ws.readyState === 1) { ws.send(JSON.stringify({ type: 'camera_meta', width: vw, height: vh, facingMode: facing })); negotiateRtc(); }
    } catch(err) { errMsg.textContent = err.message || 'Kamera ruxsati berilmadi.'; errBox.style.display = 'block'; }
  }
  setInterval(() => {
    if (enc || !ws || ws.readyState !== 1 || ws.bufferedAmount > 256000 || !vid.videoWidth) return;
    if (rtcReady && pc && (pc.iceConnectionState === 'connected' || pc.iceConnectionState === 'completed')) return;
    const sc = Math.min(1, 960 / Math.max(vid.videoWidth, vid.videoHeight));
    const w = Math.round(vid.videoWidth * sc), h = Math.round(vid.videoHeight * sc);
    if (cvs.width !== w || cvs.height !== h) { cvs.width = w; cvs.height = h; }
    cvs.getContext('2d').drawImage(vid, 0, 0, w, h);
    enc = true;
    cvs.toBlob(b => { if (b && ws && ws.readyState === 1) { b.arrayBuffer().then(buf => ws.send(buf)).catch(()=>{}).finally(()=>{ enc = false; }); } else enc = false; }, 'image/jpeg', 0.76);
  }, 42);
  document.getElementById('flipBtn').onclick = () => { facing = facing === 'user' ? 'environment' : 'user'; startCam(); };
  document.getElementById('retryBtn').onclick = () => startCam();
  document.getElementById('fileInp').onchange = e => {
    const f = e.target.files && e.target.files[0]; if (!f) return;
    vid.srcObject = null; vid.src = URL.createObjectURL(f); vid.loop = true;
    vid.play().then(() => { errBox.style.display = 'none'; });
  };
  connectWs(); startCam();
})();
</script>
</body>
</html>)HTML";

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(std::string_view sv) {
    size_t a = 0;
    while (a < sv.size() && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\r' || sv[a] == '\n')) ++a;
    size_t b = sv.size();
    while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\r' || sv[b - 1] == '\n')) --b;
    return std::string(sv.substr(a, b - a));
}

std::string url_decode(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (size_t i = 0; i < sv.size(); ++i) {
        if (sv[i] == '%' && i + 2 < sv.size()) {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            int hi = hex(sv[i + 1]);
            int lo = hex(sv[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        } else if (sv[i] == '+') {
            out.push_back(' ');
            continue;
        }
        out.push_back(sv[i]);
    }
    return out;
}

std::string url_encode(std::string_view sv) {
    static const char* kHex = "0123456789ABCDEF";
    std::string out;
    out.reserve(sv.size() * 2);
    for (unsigned char c : sv) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
            c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[c >> 4]);
            out.push_back(kHex[c & 0x0F]);
        }
    }
    return out;
}

std::string sanitize_id(const std::string& raw, const std::string& fallback = "default", size_t max_len = 48) {
    std::string out;
    out.reserve(std::min(raw.size(), max_len));
    for (char c : raw) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') {
            out.push_back(c);
            if (out.size() >= max_len) break;
        }
    }
    return out.empty() ? fallback : out;
}

std::string detect_lan_ipv4() {
    int s = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (s >= 0) {
        sockaddr_in dst{};
        dst.sin_family = AF_INET;
        dst.sin_port = htons(1);
        ::inet_pton(AF_INET, "10.255.255.255", &dst.sin_addr);
        if (::connect(s, reinterpret_cast<sockaddr*>(&dst), sizeof(dst)) == 0) {
            sockaddr_in local{};
            socklen_t len = sizeof(local);
            if (::getsockname(s, reinterpret_cast<sockaddr*>(&local), &len) == 0) {
                char buf[INET_ADDRSTRLEN] = {};
                if (::inet_ntop(AF_INET, &local.sin_addr, buf, sizeof(buf))) {
                    std::string ip(buf);
                    if (!ip.empty() && ip.rfind("127.", 0) != 0) {
                        ::close(s);
                        return ip;
                    }
                }
            }
        }
        ::close(s);
    }

    ifaddrs* ifa = nullptr;
    if (::getifaddrs(&ifa) == 0 && ifa) {
        std::string fallback;
        for (ifaddrs* p = ifa; p != nullptr; p = p->ifa_next) {
            if (!p->ifa_addr || p->ifa_addr->sa_family != AF_INET) continue;
            char buf[INET_ADDRSTRLEN] = {};
            auto* sin = reinterpret_cast<sockaddr_in*>(p->ifa_addr);
            if (::inet_ntop(AF_INET, &sin->sin_addr, buf, sizeof(buf))) {
                std::string ip(buf);
                if (ip.rfind("127.", 0) == 0) continue;
                if (ip.rfind("172.17.", 0) != 0) {
                    ::freeifaddrs(ifa);
                    return ip;
                }
                if (fallback.empty()) fallback = ip;
            }
        }
        ::freeifaddrs(ifa);
        if (!fallback.empty()) return fallback;
    }
    return "127.0.0.1";
}

bool send_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool recv_exact(int fd, uint8_t* dst, size_t len) {
    size_t got = 0;
    while (got < len) {
        ssize_t n = ::recv(fd, dst + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

void send_http_response(
    int fd,
    int status,
    const char* status_text,
    const std::string& content_type,
    const std::string& body
) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\n"
        << "Access-Control-Allow-Headers: *\r\n"
        << "Access-Control-Allow-Credentials: true\r\n"
        << "Connection: close\r\n\r\n";
    const std::string hdr = oss.str();
    send_all(fd, hdr.data(), hdr.size());
    if (!body.empty()) {
        send_all(fd, body.data(), body.size());
    }
}

void send_json_response(int fd, int status, const char* status_text, const Json& j) {
    send_http_response(fd, status, status_text, "application/json; charset=utf-8", j.dump());
}

// Compute RFC 6455 Sec-WebSocket-Accept
std::string ws_accept_key(const std::string& client_key) {
    const std::string concat = trim(client_key) + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    unsigned char digest[SHA_DIGEST_LENGTH];
    SHA1(reinterpret_cast<const unsigned char*>(concat.data()), concat.size(), digest);
    return base64_encode(digest, SHA_DIGEST_LENGTH);
}

bool send_ws_frame_raw(int fd, uint8_t opcode, const uint8_t* payload, size_t len) {
    uint8_t header[10];
    size_t hlen = 0;
    header[hlen++] = static_cast<uint8_t>(0x80u | (opcode & 0x0Fu));
    if (len < 126) {
        header[hlen++] = static_cast<uint8_t>(len);
    } else if (len <= 0xFFFFu) {
        header[hlen++] = 126;
        header[hlen++] = static_cast<uint8_t>((len >> 8) & 0xFFu);
        header[hlen++] = static_cast<uint8_t>(len & 0xFFu);
    } else {
        header[hlen++] = 127;
        uint64_t l64 = static_cast<uint64_t>(len);
        for (int i = 7; i >= 0; --i) {
            header[hlen++] = static_cast<uint8_t>((l64 >> (i * 8)) & 0xFFu);
        }
    }
    if (!send_all(fd, header, hlen)) return false;
    if (len > 0 && payload) {
        if (!send_all(fd, payload, len)) return false;
    }
    return true;
}

bool send_ws_text_locked(int fd, std::mutex& mu, const std::string& text) {
    std::lock_guard<std::mutex> lk(mu);
    return send_ws_frame_raw(fd, 0x1, reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

bool send_ws_binary_locked(int fd, std::mutex& mu, const uint8_t* data, size_t len) {
    std::lock_guard<std::mutex> lk(mu);
    return send_ws_frame_raw(fd, 0x2, data, len);
}

// Read one complete RFC 6455 message (handling fragmentation, ping/pong, close)
enum class WsMsgType { Closed, Text, Binary };

WsMsgType read_ws_message(int fd, std::mutex* write_mu, std::vector<uint8_t>& out_payload) {
    out_payload.clear();
    uint8_t msg_opcode = 0;
    bool in_fragment = false;

    while (true) {
        uint8_t hdr[2];
        if (!recv_exact(fd, hdr, 2)) return WsMsgType::Closed;

        const bool fin = (hdr[0] & 0x80u) != 0;
        const uint8_t opcode = hdr[0] & 0x0Fu;
        const bool masked = (hdr[1] & 0x80u) != 0;
        uint64_t payload_len = hdr[1] & 0x7Fu;

        if (payload_len == 126) {
            uint8_t ext[2];
            if (!recv_exact(fd, ext, 2)) return WsMsgType::Closed;
            payload_len = (static_cast<uint64_t>(ext[0]) << 8) | ext[1];
        } else if (payload_len == 127) {
            uint8_t ext[8];
            if (!recv_exact(fd, ext, 8)) return WsMsgType::Closed;
            payload_len = 0;
            for (int i = 0; i < 8; ++i) payload_len = (payload_len << 8) | ext[i];
        }

        if (payload_len > kMaxWsFrameBytes || out_payload.size() + payload_len > kMaxWsFrameBytes) {
            return WsMsgType::Closed;
        }

        uint8_t mask[4] = {0, 0, 0, 0};
        if (masked) {
            if (!recv_exact(fd, mask, 4)) return WsMsgType::Closed;
        }

        std::vector<uint8_t> chunk(static_cast<size_t>(payload_len));
        if (payload_len > 0) {
            if (!recv_exact(fd, chunk.data(), static_cast<size_t>(payload_len))) return WsMsgType::Closed;
            if (masked) {
                for (size_t i = 0; i < chunk.size(); ++i) chunk[i] ^= mask[i & 3];
            }
        }

        if (opcode == 0x8) { // Close
            if (write_mu) {
                std::lock_guard<std::mutex> lk(*write_mu);
                send_ws_frame_raw(fd, 0x8, nullptr, 0);
            } else {
                send_ws_frame_raw(fd, 0x8, nullptr, 0);
            }
            return WsMsgType::Closed;
        }
        if (opcode == 0x9) { // Ping -> Pong
            if (write_mu) {
                std::lock_guard<std::mutex> lk(*write_mu);
                send_ws_frame_raw(fd, 0xA, chunk.data(), chunk.size());
            } else {
                send_ws_frame_raw(fd, 0xA, chunk.data(), chunk.size());
            }
            continue;
        }
        if (opcode == 0xA) { // Pong -> ignore
            continue;
        }

        if (!in_fragment) {
            if (opcode != 0x1 && opcode != 0x2) return WsMsgType::Closed;
            msg_opcode = opcode;
            out_payload = std::move(chunk);
            in_fragment = !fin;
        } else {
            if (opcode != 0x0) return WsMsgType::Closed;
            out_payload.insert(out_payload.end(), chunk.begin(), chunk.end());
            in_fragment = !fin;
        }

        if (fin) {
            return msg_opcode == 0x2 ? WsMsgType::Binary : WsMsgType::Text;
        }
    }
}

// libcurl HTTPS helper for POST /api/ai-diagnosis
struct CurlHttpResp {
    long status = 0;
    std::string body;
    std::string curl_err;
};

size_t curl_write_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    auto* out = static_cast<std::string*>(userdata);
    out->append(ptr, size * nmemb);
    return size * nmemb;
}

CurlHttpResp curl_http_json(
    const std::string& url,
    const std::string& method,
    const std::vector<std::string>& extra_headers,
    const std::string* json_body,
    long timeout_sec
) {
    CurlHttpResp resp;
    CURL* curl = curl_easy_init();
    if (!curl) {
        resp.curl_err = "curl_easy_init failed";
        return resp;
    }

    curl_slist* hdrs = nullptr;
    hdrs = curl_slist_append(hdrs, "User-Agent: NeuroPain-AI/2.0-cpp20");
    hdrs = curl_slist_append(hdrs, "Accept: application/json");
    if (json_body != nullptr) {
        hdrs = curl_slist_append(hdrs, "Content-Type: application/json");
    }
    for (const auto& h : extra_headers) {
        hdrs = curl_slist_append(hdrs, h.c_str());
    }

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &resp.body);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, timeout_sec);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 8L);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);

    if (method == "POST") {
        curl_easy_setopt(curl, CURLOPT_POST, 1L);
        if (json_body != nullptr) {
            curl_easy_setopt(curl, CURLOPT_POSTFIELDS, json_body->c_str());
            curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(json_body->size()));
        }
    }

    CURLcode rc = curl_easy_perform(curl);
    if (rc != CURLE_OK) {
        resp.curl_err = curl_easy_strerror(rc);
    } else {
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &resp.status);
    }

    curl_slist_free_all(hdrs);
    curl_easy_cleanup(curl);
    return resp;
}

std::string extract_llm_err(const Json& parsed, const std::string& raw, const std::string& curl_err) {
    if (!curl_err.empty()) return curl_err.substr(0, 220);
    if (parsed.is_object()) {
        const auto& e = parsed.at_or_null("error");
        if (e.is_object() && e.contains("message")) return e.get_string("message").substr(0, 240);
        if (e.is_string()) return e.as_string().substr(0, 240);
        if (parsed.contains("message")) return parsed.get_string("message").substr(0, 240);
    }
    return raw.empty() ? "Connection error" : raw.substr(0, 220);
}

struct OpenAICompatCfg {
    std::string label;
    std::string chat_url;
    std::vector<std::string> models;
};

const std::map<std::string, OpenAICompatCfg>& openai_compat_cfgs() {
    static const std::map<std::string, OpenAICompatCfg> kMap = {
        {"groq", {"Groq", "https://api.groq.com/openai/v1/chat/completions", {"llama-3.3-70b-versatile", "llama-3.1-8b-instant", "gemma2-9b-it"}}},
        {"openrouter", {"OpenRouter", "https://openrouter.ai/api/v1/chat/completions", {"google/gemini-2.0-flash-exp:free", "meta-llama/llama-3.3-70b-instruct:free", "openai/gpt-4o-mini"}}},
        {"openai", {"OpenAI", "https://api.openai.com/v1/chat/completions", {"gpt-4o-mini", "gpt-4.1-mini", "gpt-4o"}}},
        {"deepseek", {"DeepSeek", "https://api.deepseek.com/chat/completions", {"deepseek-chat", "deepseek-reasoner"}}},
        {"mistral", {"Mistral", "https://api.mistral.ai/v1/chat/completions", {"mistral-small-latest", "open-mistral-nemo"}}},
        {"xai", {"xAI Grok", "https://api.x.ai/v1/chat/completions", {"grok-2-latest", "grok-3-mini-beta"}}},
        {"cerebras", {"Cerebras", "https://api.cerebras.ai/v1/chat/completions", {"llama3.1-8b", "llama-3.3-70b"}}},
    };
    return kMap;
}

} // namespace

WebBridgeNode::WebBridgeNode(
    ROS2TopicBus& bus,
    CameraNode& camera_node,
    VisionCCoreNode& vision_node,
    DepthAINode& depth_node,
    BiometricsTelemetryNode& biometrics_node,
    HistoryDBNode& history_node
)
    : bus_(bus),
      camera_node_(camera_node),
      vision_node_(vision_node),
      depth_node_(depth_node),
      biometrics_node_(biometrics_node),
      history_node_(history_node),
      start_time_sec_(now_epoch_sec()) {
    for (const char* topic : {
             "/camera/camera_info",
             "/face/mesh_3d",
             "/face/pose_90",
             "/ear/metrics",
             "/face/depth_normal",
             "/face/skin_rgb",
             "/telemetry/vitals",
         }) {
        bus_.subscribe(topic, [this](const auto& msg) { on_topic_message(msg); }, false);
    }
}

WebBridgeNode::~WebBridgeNode() {
    stop();
}

bool WebBridgeNode::start(const std::string& host, int port) {
    if (running_.load()) return true;
    bind_host_ = host;
    bind_port_ = port;

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        std::cerr << "[ROS2:web_bridge_node] socket() failed: " << std::strerror(errno) << "\n";
        return false;
    }

    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#ifdef SO_REUSEPORT
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEPORT, &opt, sizeof(opt));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (host.empty() || host == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
            addr.sin_addr.s_addr = INADDR_ANY;
        }
    }

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::cerr << "[ROS2:web_bridge_node] bind(" << host << ":" << port << ") failed: " << std::strerror(errno) << "\n";
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    if (::listen(listen_fd_, 128) < 0) {
        std::cerr << "[ROS2:web_bridge_node] listen() failed: " << std::strerror(errno) << "\n";
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    running_.store(true);
    accept_thread_ = std::thread([this]() { accept_loop(); });
    std::cout << "[ROS2:web_bridge_node] Listening on http://" << host << ":" << port
              << " (HTTP/1.1 + WS /ws, /ws/depth, /ws/face3d, /ws/camera/{id})\n";
    return true;
}

void WebBridgeNode::stop() {
    if (!running_.exchange(false)) return;
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }

    // Wake and close all connected `/ws` clients
    std::vector<std::shared_ptr<WsClient>> snapshot;
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        for (auto& [_, c] : ws_clients_) snapshot.push_back(c);
        ws_clients_.clear();
    }
    for (auto& c : snapshot) {
        {
            std::lock_guard<std::mutex> qlk(c->q_mu);
            c->closed = true;
        }
        c->q_cv.notify_all();
        if (c->fd >= 0) ::shutdown(c->fd, SHUT_RDWR);
        if (c->writer_thread.joinable()) c->writer_thread.join();
    }
}

void WebBridgeNode::accept_loop() {
    while (running_.load()) {
        pollfd pfd{};
        pfd.fd = listen_fd_;
        pfd.events = POLLIN;
        int rc = ::poll(&pfd, 1, 200);
        if (rc <= 0) continue;
        if (!running_.load()) break;

        sockaddr_in peer{};
        socklen_t plen = sizeof(peer);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &plen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            if (!running_.load()) break;
            continue;
        }

        int nodelay = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        std::thread([this, cfd]() {
            handle_connection(cfd);
            ::close(cfd);
        }).detach();
    }
}

bool WebBridgeNode::read_http_request(int fd, HttpRequest& req) {
    std::string raw;
    raw.reserve(4096);
    char buf[8192];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 128 * 1024 && hdr_end == std::string::npos) return false;
    }

    const std::string header_block = raw.substr(0, hdr_end);
    std::string leftover = raw.substr(hdr_end + 4);

    std::istringstream iss(header_block);
    std::string req_line;
    if (!std::getline(iss, req_line)) return false;
    if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();

    {
        std::istringstream rl(req_line);
        std::string version;
        if (!(rl >> req.method >> req.raw_target >> version)) return false;
    }

    // Split path and query string
    const size_t qpos = req.raw_target.find('?');
    if (qpos == std::string::npos) {
        req.path = url_decode(req.raw_target);
    } else {
        req.path = url_decode(req.raw_target.substr(0, qpos));
        std::string qs = req.raw_target.substr(qpos + 1);
        size_t pos = 0;
        while (pos < qs.size()) {
            size_t amp = qs.find('&', pos);
            std::string pair = qs.substr(pos, amp == std::string::npos ? std::string::npos : amp - pos);
            size_t eq = pair.find('=');
            if (eq == std::string::npos) {
                req.query[url_decode(pair)] = "";
            } else {
                req.query[url_decode(pair.substr(0, eq))] = url_decode(pair.substr(eq + 1));
            }
            if (amp == std::string::npos) break;
            pos = amp + 1;
        }
    }

    // Parse headers
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string k = to_lower(trim(line.substr(0, colon)));
        std::string v = trim(line.substr(colon + 1));
        req.headers[std::move(k)] = std::move(v);
    }

    // Honor Expect: 100-continue
    auto exp_it = req.headers.find("expect");
    if (exp_it != req.headers.end() && to_lower(exp_it->second).find("100-continue") != std::string::npos) {
        const char* c100 = "HTTP/1.1 100 Continue\r\n\r\n";
        send_all(fd, c100, std::strlen(c100));
    }

    // Read Content-Length body if present
    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        size_t content_len = 0;
        try {
            content_len = static_cast<size_t>(std::stoull(cl_it->second));
        } catch (...) {
            return false;
        }
        if (content_len > kMaxHttpBodyBytes) return false;
        req.body = std::move(leftover);
        if (req.body.size() < content_len) {
            const size_t rem = content_len - req.body.size();
            const size_t old_sz = req.body.size();
            req.body.resize(content_len);
            if (!recv_exact(fd, reinterpret_cast<uint8_t*>(req.body.data()) + old_sz, rem)) {
                return false;
            }
        } else if (req.body.size() > content_len) {
            req.body.resize(content_len);
        }
    } else {
        auto te_it = req.headers.find("transfer-encoding");
        if (te_it != req.headers.end() && to_lower(te_it->second).find("chunked") != std::string::npos) {
            std::string buf_str = std::move(leftover);
            while (true) {
                size_t crlf = buf_str.find("\r\n");
                while (crlf == std::string::npos) {
                    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                    if (n <= 0) return false;
                    buf_str.append(buf, static_cast<size_t>(n));
                    crlf = buf_str.find("\r\n");
                }
                size_t chunk_sz = 0;
                try {
                    chunk_sz = std::stoull(buf_str.substr(0, crlf), nullptr, 16);
                } catch (...) {
                    return false;
                }
                buf_str.erase(0, crlf + 2);
                if (chunk_sz == 0) break;
                if (req.body.size() + chunk_sz > kMaxHttpBodyBytes) return false;
                while (buf_str.size() < chunk_sz + 2) {
                    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                    if (n <= 0) return false;
                    buf_str.append(buf, static_cast<size_t>(n));
                }
                req.body.append(buf_str.data(), chunk_sz);
                buf_str.erase(0, chunk_sz + 2);
            }
        }
    }
    return true;
}

void WebBridgeNode::handle_connection(int client_fd) {
    HttpRequest req;
    if (!read_http_request(client_fd, req)) return;

    // Check for RFC 6455 WebSocket upgrade
    auto up_it = req.headers.find("upgrade");
    auto key_it = req.headers.find("sec-websocket-key");
    if (up_it != req.headers.end() && to_lower(up_it->second) == "websocket" && key_it != req.headers.end()) {
        const std::string accept = ws_accept_key(key_it->second);
        std::ostringstream oss;
        oss << "HTTP/1.1 101 Switching Protocols\r\n"
            << "Upgrade: websocket\r\n"
            << "Connection: Upgrade\r\n"
            << "Sec-WebSocket-Accept: " << accept << "\r\n\r\n";
        const std::string hs = oss.str();
        if (!send_all(client_fd, hs.data(), hs.size())) return;

        if (req.path == "/ws") {
            handle_ws_ros2(client_fd);
        } else if (req.path == "/ws/depth") {
            handle_ws_depth(client_fd);
        } else if (req.path == "/ws/face3d") {
            handle_ws_face3d(client_fd);
        } else if (req.path == "/ws/v4l2-preview") {
            handle_ws_v4l2_preview(client_fd);
        } else if (req.path.rfind("/ws/camera/", 0) == 0) {
            std::string sess = req.path.substr(11);
            std::string role = "desktop";
            auto rit = req.query.find("role");
            if (rit != req.query.end() && !rit->second.empty()) role = rit->second;
            handle_ws_mobile_cam(client_fd, sess, role);
        }
        return;
    }

    handle_http_request(client_fd, req);
}

void WebBridgeNode::handle_http_request(int fd, const HttpRequest& req) {
    http_requests_served_.fetch_add(1, std::memory_order_relaxed);

    if (req.method == "OPTIONS") {
        send_http_response(fd, 204, "No Content", "text/plain", "");
        return;
    }

    // --- Health & ROS 2 Graph ---
    if (req.method == "GET" && req.path == "/api/health") {
        send_json_response(fd, 200, "OK", health_endpoint());
        return;
    }
    if (req.method == "GET" && req.path == "/api/ros2/status") {
        send_json_response(fd, 200, "OK", ros2_status());
        return;
    }
    if (req.method == "POST" && req.path.rfind("/api/ros2/service/", 0) == 0) {
        std::string srv = "/" + req.path.substr(18);
        Json payload = req.body.empty() ? Json::object() : Json::parse_or_null(req.body);
        if (!payload.is_object()) payload = Json::object();
        send_json_response(fd, 200, "OK", bus_.call_service(srv, payload));
        return;
    }

    // --- P0-2 / P0-3: Native V4L2 Camera Status, Preview & Release Control ---
    if (req.method == "GET" && req.path == "/api/camera/status") {
        send_json_response(fd, 200, "OK", camera_node_.status_json());
        return;
    }
    if (req.method == "POST" && req.path == "/api/camera/stop") {
        camera_node_.stop_v4l2();
        send_json_response(fd, 200, "OK", camera_node_.status_json());
        return;
    }
    if (req.method == "POST" && req.path == "/api/camera/start") {
        Json body = req.body.empty() ? Json::object() : Json::parse_or_null(req.body);
        std::string dev = body.is_object() ? body.get_string("device", "/dev/video0") : "/dev/video0";
        int w = body.is_object() ? body.get_int("width", 640) : 640;
        int h = body.is_object() ? body.get_int("height", 480) : 480;
        int fps = body.is_object() ? body.get_int("fps", 60) : 60;
        camera_node_.start_v4l2(dev, w, h, fps);
        send_json_response(fd, 200, "OK", camera_node_.status_json());
        return;
    }
    if (req.method == "GET" && req.path == "/api/camera/frame") {
        std::vector<uint8_t> jpg;
        if (!camera_node_.encode_latest_preview_jpeg(jpg, nullptr, 74)) {
            Json err = Json::object();
            err["ok"] = false;
            err["error"] = "No V4L2 frame available";
            send_json_response(fd, 503, "Service Unavailable", err);
            return;
        }
        std::string bin(reinterpret_cast<const char*>(jpg.data()), jpg.size());
        send_http_response(fd, 200, "OK", "image/jpeg", bin);
        return;
    }

    // --- P0-4: 60-Second Anonymous Per-Person Calibration Baselines ---
    if (req.method == "POST" && req.path == "/api/calibration/start") {
        Json body = req.body.empty() ? Json::object() : Json::parse_or_null(req.body);
        if (!body.is_object()) body = Json::object();
        send_json_response(fd, 200, "OK", biometrics_node_.start_calibration(body));
        return;
    }
    if (req.method == "GET" && req.path == "/api/calibration/status") {
        send_json_response(fd, 200, "OK", biometrics_node_.calibration_status());
        return;
    }
    if (req.method == "POST" && req.path == "/api/calibration/finish") {
        Json body = req.body.empty() ? Json::object() : Json::parse_or_null(req.body);
        if (!body.is_object()) body = Json::object();
        send_json_response(fd, 200, "OK", biometrics_node_.finish_calibration(body));
        return;
    }
    if (req.method == "POST" && req.path == "/api/calibration/activate") {
        Json body = req.body.empty() ? Json::object() : Json::parse_or_null(req.body);
        std::string pid = body.is_object() ? body.get_string("profile_id", "") : "";
        send_json_response(fd, 200, "OK", biometrics_node_.activate_baseline_profile(pid));
        return;
    }
    if (req.method == "GET" && req.path == "/api/calibration/profiles") {
        send_json_response(fd, 200, "OK", history_node_.list_baseline_profiles(30));
        return;
    }
    if (req.method == "GET" && req.path.rfind("/api/calibration/profile/", 0) == 0) {
        std::string pid = req.path.substr(25);
        send_json_response(fd, 200, "OK", history_node_.get_baseline_profile(pid));
        return;
    }
    if (req.method == "DELETE" && req.path.rfind("/api/calibration/profile/", 0) == 0) {
        std::string pid = req.path.substr(25);
        if (biometrics_node_.active_baseline().profile_id == pid) {
            biometrics_node_.activate_baseline_profile("");
        }
        send_json_response(fd, 200, "OK", history_node_.delete_baseline_profile(pid));
        return;
    }

    // --- History SQLite CRUD (Zero Face ID / Zero Biometric Lock) ---
    if (req.method == "GET" && req.path == "/api/history") {
        send_json_response(fd, 200, "OK", history_node_.list_records(100));
        return;
    }
    if (req.method == "POST" && req.path == "/api/history") {
        Json body = Json::parse_or_null(req.body);
        if (!body.is_object()) {
            Json err = Json::object();
            err["detail"] = "Invalid JSON body";
            send_json_response(fd, 400, "Bad Request", err);
            return;
        }
        send_json_response(fd, 200, "OK", history_node_.save_record(body));
        return;
    }
    if (req.method == "DELETE" && req.path == "/api/history") {
        send_json_response(fd, 200, "OK", history_node_.clear_all());
        return;
    }
    if (req.method == "DELETE" && req.path.rfind("/api/history/", 0) == 0) {
        std::string rec_id = req.path.substr(13);
        send_json_response(fd, 200, "OK", history_node_.delete_record(rec_id));
        return;
    }

    // --- 7-Stage Clinical Analysis & Biometrics ---
    if (req.method == "POST" && req.path == "/api/analyze-frames") {
        Json body = Json::parse_or_null(req.body);
        if (!body.is_object()) {
            Json err = Json::object();
            err["detail"] = "Invalid JSON payload";
            send_json_response(fd, 400, "Bad Request", err);
            return;
        }
        send_json_response(fd, 200, "OK", biometrics_node_.analyze_frames(body));
        return;
    }
    if (req.method == "GET" && req.path == "/api/biometric/age-status") {
        send_json_response(fd, 200, "OK", biometrics_node_.age_status());
        return;
    }
    if (req.method == "POST" && req.path == "/api/biometric/estimate-age") {
        Json body = Json::parse_or_null(req.body);
        send_json_response(
            fd,
            200,
            "OK",
            biometrics_node_.estimate_age_from_base64(
                body.get_string("imageBase64", ""),
                body.at_or_null("landmarks")
            )
        );
        return;
    }
    if (req.method == "POST" && req.path == "/api/research/analyze-video") {
        send_json_response(fd, 200, "OK", handle_research_video_upload(req));
        return;
    }

    // --- Depth Anything V2 Small ONNX + Sobel Normal ---
    if (req.method == "GET" && req.path == "/api/depth/status") {
        send_json_response(fd, 200, "OK", depth_node_.status());
        return;
    }
    if (req.method == "POST" && req.path == "/api/depth/estimate") {
        Json body = Json::parse_or_null(req.body);
        float strength = static_cast<float>(body.get_double("normalStrength", 5.5));
        send_json_response(
            fd,
            200,
            "OK",
            depth_node_.estimate_from_base64(
                body.get_string("imageBase64", ""),
                body.at_or_null("landmarks"),
                strength
            )
        );
        return;
    }

    // --- 3DDFA_V2 + 6DRepNet Hybrid 3D Face ---
    if (req.method == "GET" && req.path == "/api/face3d/status") {
        send_json_response(fd, 200, "OK", vision_node_.status());
        return;
    }
    if (req.method == "POST" && req.path == "/api/face3d/calibrate") {
        Json body = Json::parse_or_null(req.body);
        std::vector<std::string> frames;
        const auto& fa = body.at_or_null("frames");
        if (fa.is_array()) {
            for (const auto& f : fa.as_array()) {
                if (f.is_string() && !f.as_string().empty()) frames.push_back(f.as_string());
            }
        }
        send_json_response(fd, 200, "OK", vision_node_.calibrate_multiview(frames));
        return;
    }

    // --- Universal AI Clinical Diagnosis Proxy (libcurl) ---
    if (req.method == "POST" && req.path == "/api/ai-diagnosis") {
        Json body = Json::parse_or_null(req.body);
        send_json_response(fd, 200, "OK", handle_ai_diagnosis(body));
        return;
    }

    // --- Mobile HD Camera Bridge ---
    if (req.method == "GET" && req.path == "/api/network-info") {
        Json info = Json::object();
        info["lanIp"] = detect_lan_ipv4();
        info["wsPort"] = bind_port_;
        info["httpsPort"] = 8443;
        info["frontendPort"] = 3000;
        send_json_response(fd, 200, "OK", info);
        return;
    }
    if (req.method == "GET" && req.path == "/api/mobile-url") {
        std::string lan_ip = detect_lan_ipv4();
        std::string sess = "default";
        auto sit = req.query.find("session");
        if (sit != req.query.end()) sess = sanitize_id(sit->second, "default");
        std::string http_cam = "http://" + lan_ip + ":3000/mobile-cam?session=" + sess;
        std::string direct_cam = "http://" + lan_ip + ":" + std::to_string(bind_port_) + "/mobile-cam?session=" + sess;
        Json out = Json::object();
        out["lanIp"] = lan_ip;
        out["tlsReady"] = false;
        out["httpsPort"] = 8443;
        out["frontendPort"] = 3000;
        out["httpsCamUrl"] = Json(nullptr);
        out["httpCamUrl"] = http_cam;
        out["directCamUrl"] = direct_cam;
        out["tunnelUrl"] = Json(nullptr);
        out["recommendedUrl"] = http_cam;
        send_json_response(fd, 200, "OK", out);
        return;
    }
    if (req.method == "GET" && req.path == "/mobile-cam") {
        send_http_response(fd, 200, "OK", "text/html; charset=utf-8", kFastMobileCamHtml);
        return;
    }

    Json not_found = Json::object();
    not_found["detail"] = "Not Found: " + req.path;
    send_json_response(fd, 404, "Not Found", not_found);
}

// ---------------------------------------------------------------------------
// ROS 2 Bidirectional WebSocket Bridge (`WS /ws`)
// ---------------------------------------------------------------------------
void WebBridgeNode::enqueue_client_frame(const std::shared_ptr<WsClient>& client, OutboundFrame frame) {
    {
        std::lock_guard<std::mutex> lk(client->q_mu);
        if (client->closed) return;
        // Best-Effort Sensor QoS: drop oldest queued packet so Three.js WebGL never stalls!
        while (client->queue.size() >= kClientQueueMax) {
            client->queue.pop_front();
        }
        client->queue.push_back(std::move(frame));
    }
    client->q_cv.notify_one();
}

void WebBridgeNode::on_topic_message(const std::shared_ptr<const TopicMessage>& msg) {
    if (!msg) return;

    Json env = Json::object();
    env["type"] = "topic";
    env["topic"] = msg->topic;
    env["seq"] = static_cast<int64_t>(msg->seq);
    env["stamp"] = msg->stamp;
    env["data"] = msg->json_payload;
    const std::string serialized = env.dump();

    std::vector<std::shared_ptr<WsClient>> targets;
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        if (!msg->target_client_id.empty()) {
            auto it = ws_clients_.find(msg->target_client_id);
            if (it != ws_clients_.end()) targets.push_back(it->second);
        } else {
            targets.reserve(ws_clients_.size());
            for (const auto& [_, c] : ws_clients_) targets.push_back(c);
        }
    }

    for (const auto& c : targets) {
        OutboundFrame tf;
        tf.is_binary = false;
        tf.text = serialized;
        enqueue_client_frame(c, std::move(tf));
        messages_streamed_.fetch_add(1, std::memory_order_relaxed);

        if (msg->binary_payload && !msg->binary_payload->empty()) {
            OutboundFrame bf;
            bf.is_binary = true;
            bf.binary = msg->binary_payload;
            enqueue_client_frame(c, std::move(bf));
            messages_streamed_.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

Json WebBridgeNode::handle_ros2_ws_inbound(const std::string& client_id, const Json& msg) {
    const std::string mtype = msg.get_string("type", "frame");

    if (mtype == "ping") {
        Json pong = Json::object();
        pong["type"] = "pong";
        pong["stamp"] = msg.at_or_null("stamp");
        return pong;
    }

    if (mtype == "status") {
        Json st = Json::object();
        st["type"] = "status";
        st["data"] = ros2_status();
        return st;
    }

    if (mtype == "service") {
        const std::string srv = msg.get_string("service", "");
        const Json& payload = msg.at_or_null("payload");
        Json res = bus_.call_service(srv, payload.is_object() ? payload : Json::object());
        Json reply = Json::object();
        reply["type"] = "service_response";
        reply["service"] = srv;
        reply["requestId"] = msg.at_or_null("requestId");
        reply["data"] = std::move(res);
        return reply;
    }

    if (mtype == "frame") {
        camera_node_.ingest_frame(msg, client_id);
        return Json(nullptr); // Async topic replies flow over writer_thread
    }

    Json err = Json::object();
    err["type"] = "error";
    err["error"] = "Unknown web_bridge_node message type: " + mtype;
    return err;
}

void WebBridgeNode::handle_ws_ros2(int fd) {
    auto client = std::make_shared<WsClient>();
    client->id = "ws-cpp-" + std::to_string(client_seq_.fetch_add(1) + 1);
    client->fd = fd;

    client->writer_thread = std::thread([client]() {
        while (true) {
            OutboundFrame f;
            {
                std::unique_lock<std::mutex> lk(client->q_mu);
                client->q_cv.wait(lk, [&]() { return client->closed || !client->queue.empty(); });
                if (client->closed && client->queue.empty()) break;
                f = std::move(client->queue.front());
                client->queue.pop_front();
            }
            bool ok = false;
            if (f.is_binary && f.binary) {
                ok = send_ws_binary_locked(client->fd, client->write_mu, f.binary->data(), f.binary->size());
            } else {
                ok = send_ws_text_locked(client->fd, client->write_mu, f.text);
            }
            if (!ok) break;
        }
    });

    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        ws_clients_[client->id] = client;
    }

    std::vector<uint8_t> payload;
    while (running_.load()) {
        WsMsgType mt = read_ws_message(fd, &client->write_mu, payload);
        if (mt == WsMsgType::Closed) break;
        if (mt != WsMsgType::Text) continue;

        std::string_view sv(reinterpret_cast<const char*>(payload.data()), payload.size());
        Json parsed;
        if (!Json::parse(sv, parsed) || !parsed.is_object()) {
            Json err = Json::object();
            err["type"] = "error";
            err["error"] = "Invalid JSON";
            OutboundFrame f;
            f.text = err.dump();
            enqueue_client_frame(client, std::move(f));
            continue;
        }

        Json reply = handle_ros2_ws_inbound(client->id, parsed);
        if (!reply.is_null()) {
            OutboundFrame f;
            f.text = reply.dump();
            enqueue_client_frame(client, std::move(f));
        }
    }

    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        ws_clients_.erase(client->id);
    }
    {
        std::lock_guard<std::mutex> qlk(client->q_mu);
        client->closed = true;
    }
    client->q_cv.notify_all();
    if (client->writer_thread.joinable()) client->writer_thread.join();
}

// ---------------------------------------------------------------------------
// Direct Depth WebSocket (`WS /ws/depth`)
// ---------------------------------------------------------------------------
void WebBridgeNode::handle_ws_depth(int fd) {
    std::mutex wmu;
    std::vector<uint8_t> payload;
    while (running_.load()) {
        WsMsgType mt = read_ws_message(fd, &wmu, payload);
        if (mt == WsMsgType::Closed) break;
        if (mt != WsMsgType::Text) continue;

        Json parsed;
        if (!Json::parse(std::string_view(reinterpret_cast<const char*>(payload.data()), payload.size()), parsed)) {
            Json err = Json::object();
            err["ok"] = false;
            err["error"] = "Invalid JSON";
            if (!send_ws_text_locked(fd, wmu, err.dump())) break;
            continue;
        }
        if (parsed.get_string("mode") == "ping") {
            Json pong = Json::object();
            pong["mode"] = "pong";
            pong["ok"] = true;
            pong["status"] = depth_node_.status();
            if (!send_ws_text_locked(fd, wmu, pong.dump())) break;
            continue;
        }
        float strength = static_cast<float>(parsed.get_double("normalStrength", 5.5));
        Json res = depth_node_.estimate_from_base64(
            parsed.get_string("imageBase64", ""),
            parsed.at_or_null("landmarks"),
            strength
        );
        if (!send_ws_text_locked(fd, wmu, res.dump())) break;
    }
}

// ---------------------------------------------------------------------------
// Direct Face3D WebSocket (`WS /ws/face3d`)
// ---------------------------------------------------------------------------
void WebBridgeNode::handle_ws_face3d(int fd) {
    std::mutex wmu;
    std::vector<uint8_t> payload;
    while (running_.load()) {
        WsMsgType mt = read_ws_message(fd, &wmu, payload);
        if (mt == WsMsgType::Closed) break;
        if (mt != WsMsgType::Text) continue;

        Json parsed;
        if (!Json::parse(std::string_view(reinterpret_cast<const char*>(payload.data()), payload.size()), parsed)) {
            Json err = Json::object();
            err["ok"] = false;
            err["error"] = "Invalid JSON";
            if (!send_ws_text_locked(fd, wmu, err.dump())) break;
            continue;
        }

        const std::string mode = to_lower(trim(parsed.get_string("mode", "")));
        Json res;
        if (mode == "ping") {
            res = Json::object();
            res["mode"] = "pong";
            res["ok"] = true;
            res["status"] = vision_node_.status();
        } else if (mode == "calibrate") {
            std::vector<std::string> frames;
            const auto& fa = parsed.at_or_null("frames");
            if (fa.is_array()) {
                for (const auto& f : fa.as_array()) {
                    if (f.is_string() && !f.as_string().empty()) frames.push_back(f.as_string());
                }
            }
            res = vision_node_.calibrate_multiview(frames);
        } else if (mode == "track_profile") {
            std::string img = parsed.get_string("imageBase64", "");
            if (img.empty()) img = parsed.get_string("image", "");
            bool force6d = parsed.get_bool("force6dRepNet", false);
            res = vision_node_.track_profile_base64(img, force6d);
        } else {
            res = Json::object();
            res["ok"] = false;
            res["error"] = "Unsupported mode: " + mode;
        }

        if (!send_ws_text_locked(fd, wmu, res.dump())) break;
    }
}

// ---------------------------------------------------------------------------
// Native V4L2 Browser Visual Preview Stream (`WS /ws/v4l2-preview`)
// Zero-sleep event-driven delivery (up to 60 FPS MJPG) using cached preview JPEG!
// ---------------------------------------------------------------------------
void WebBridgeNode::handle_ws_v4l2_preview(int fd) {
    int nodelay = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    uint64_t last_sent_seq = 0;
    double last_send_ms = 0.0;
    constexpr double kMaxPreviewIntervalMs = 33.0; // Max 30 FPS at 640x480, JPEG quality ~70
    std::vector<uint8_t> jpg;
    while (running_.load()) {
        // Wake up immediately when camera_node publishes a fresh V4L2 frame
        camera_node_.wait_for_new_v4l2_frame(last_sent_seq, 45);

        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        int pr = poll(&pfd, 1, 0);
        if (pr > 0) {
            if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) break;
            if (pfd.revents & POLLIN) {
                std::vector<uint8_t> tmp;
                auto mt = read_ws_message(fd, nullptr, tmp);
                if (mt == WsMsgType::Closed) break;
            }
        }

        const double now_ms = now_monotonic_ms();
        if (now_ms - last_send_ms < kMaxPreviewIntervalMs) continue;

        uint64_t cur_seq = 0;
        if (camera_node_.encode_latest_preview_jpeg(jpg, &cur_seq, 70) && cur_seq != last_sent_seq && !jpg.empty()) {
            last_sent_seq = cur_seq;
            last_send_ms = now_ms;
            if (!send_ws_frame_raw(fd, 0x2, jpg.data(), jpg.size())) break;
        }
    }
}

// ---------------------------------------------------------------------------
// Wireless Mobile HD Camera Bridge (`WS /ws/camera/{session_id}`)
// ---------------------------------------------------------------------------
void WebBridgeNode::broadcast_mobile_peer_status(const std::string& session_id) {
    std::vector<std::shared_ptr<MobileCamPeer>> all;
    std::string text;
    {
        std::lock_guard<std::mutex> lk(rooms_mu_);
        auto it = camera_rooms_.find(session_id);
        if (it == camera_rooms_.end()) return;
        Json msg = Json::object();
        msg["type"] = "peer_status";
        msg["mobileConnected"] = !it->second.mobiles.empty();
        msg["desktopConnected"] = !it->second.desktops.empty();
        msg["meta"] = it->second.mobile_meta;
        text = msg.dump();
        for (const auto& p : it->second.desktops) all.push_back(p);
        for (const auto& p : it->second.mobiles) all.push_back(p);
    }
    for (const auto& p : all) {
        if (p->alive.load()) {
            send_ws_text_locked(p->fd, p->write_mu, text);
        }
    }
}

void WebBridgeNode::handle_ws_mobile_cam(int fd, const std::string& session_id, const std::string& role) {
    const std::string clean_sess = sanitize_id(session_id, "default");
    const bool is_mobile = to_lower(role) == "mobile";
    auto peer = std::make_shared<MobileCamPeer>();
    peer->fd = fd;
    peer->is_mobile = is_mobile;

    {
        std::lock_guard<std::mutex> lk(rooms_mu_);
        auto& room = camera_rooms_[clean_sess];
        if (is_mobile) room.mobiles.push_back(peer);
        else room.desktops.push_back(peer);
    }
    broadcast_mobile_peer_status(clean_sess);

    std::vector<uint8_t> payload;
    while (running_.load()) {
        WsMsgType mt = read_ws_message(fd, &peer->write_mu, payload);
        if (mt == WsMsgType::Closed) break;

        if (mt == WsMsgType::Binary) {
            if (is_mobile) {
                std::vector<std::shared_ptr<MobileCamPeer>> desktops;
                {
                    std::lock_guard<std::mutex> lk(rooms_mu_);
                    auto it = camera_rooms_.find(clean_sess);
                    if (it != camera_rooms_.end()) desktops = it->second.desktops;
                }
                for (const auto& d : desktops) {
                    if (d->alive.load()) {
                        send_ws_binary_locked(d->fd, d->write_mu, payload.data(), payload.size());
                    }
                }
            }
            continue;
        }

        if (mt == WsMsgType::Text) {
            std::string raw_text(reinterpret_cast<const char*>(payload.data()), payload.size());
            Json parsed = Json::parse_or_null(raw_text);
            if (is_mobile && parsed.is_object() && parsed.get_string("type") == "camera_meta") {
                {
                    std::lock_guard<std::mutex> lk(rooms_mu_);
                    auto it = camera_rooms_.find(clean_sess);
                    if (it != camera_rooms_.end()) {
                        Json meta = Json::object();
                        meta["width"] = parsed.get_int("width", 1920);
                        meta["height"] = parsed.get_int("height", 1080);
                        meta["facingMode"] = parsed.get_string("facingMode", "user");
                        it->second.mobile_meta = std::move(meta);
                    }
                }
                broadcast_mobile_peer_status(clean_sess);
                continue;
            }

            std::vector<std::shared_ptr<MobileCamPeer>> targets;
            {
                std::lock_guard<std::mutex> lk(rooms_mu_);
                auto it = camera_rooms_.find(clean_sess);
                if (it != camera_rooms_.end()) {
                    targets = is_mobile ? it->second.desktops : it->second.mobiles;
                }
            }
            for (const auto& t : targets) {
                if (t->alive.load()) {
                    send_ws_text_locked(t->fd, t->write_mu, raw_text);
                }
            }
        }
    }

    peer->alive.store(false);
    {
        std::lock_guard<std::mutex> lk(rooms_mu_);
        auto it = camera_rooms_.find(clean_sess);
        if (it != camera_rooms_.end()) {
            auto remove_peer = [&](std::vector<std::shared_ptr<MobileCamPeer>>& vec) {
                vec.erase(std::remove(vec.begin(), vec.end(), peer), vec.end());
            };
            remove_peer(it->second.mobiles);
            remove_peer(it->second.desktops);
            if (it->second.mobiles.empty()) it->second.mobile_meta = Json::object();
            if (it->second.mobiles.empty() && it->second.desktops.empty()) {
                camera_rooms_.erase(it);
            }
        }
    }
    broadcast_mobile_peer_status(clean_sess);
}

// ---------------------------------------------------------------------------
// Multipart Research Video Upload Parser (`POST /api/research/analyze-video`)
// ---------------------------------------------------------------------------
Json WebBridgeNode::handle_research_video_upload(const HttpRequest& req) {
    std::string filename = "recording.webm";
    size_t file_bytes = req.body.size();
    Json stage_timings(nullptr);
    Json executed_modules(nullptr);

    auto ct_it = req.headers.find("content-type");
    if (ct_it != req.headers.end()) {
        const std::string& ct = ct_it->second;
        size_t bpos = ct.find("boundary=");
        if (bpos != std::string::npos) {
            std::string boundary = trim(ct.substr(bpos + 9));
            if (!boundary.empty() && boundary.front() == '"' && boundary.back() == '"') {
                boundary = boundary.substr(1, boundary.size() - 2);
            }
            const std::string delim = "--" + boundary;
            size_t pos = req.body.find(delim);
            while (pos != std::string::npos) {
                pos += delim.size();
                if (pos + 2 <= req.body.size() && req.body.substr(pos, 2) == "--") break;
                if (pos + 2 <= req.body.size() && req.body.substr(pos, 2) == "\r\n") pos += 2;

                size_t next = req.body.find(delim, pos);
                if (next == std::string::npos) break;
                size_t part_end = (next >= 2 && req.body[next - 2] == '\r' && req.body[next - 1] == '\n') ? (next - 2) : next;
                std::string_view part(req.body.data() + pos, part_end - pos);

                size_t h_end = part.find("\r\n\r\n");
                if (h_end != std::string_view::npos) {
                    std::string_view phdr = part.substr(0, h_end);
                    std::string_view pbody = part.substr(h_end + 4);

                    std::string name_field;
                    size_t npos = phdr.find("name=\"");
                    if (npos != std::string_view::npos) {
                        npos += 6;
                        size_t nend = phdr.find('"', npos);
                        if (nend != std::string_view::npos) name_field = std::string(phdr.substr(npos, nend - npos));
                    }

                    size_t fpos = phdr.find("filename=\"");
                    if (fpos != std::string_view::npos) {
                        fpos += 10;
                        size_t fend = phdr.find('"', fpos);
                        if (fend != std::string_view::npos) filename = std::string(phdr.substr(fpos, fend - fpos));
                    }

                    if (name_field == "file") {
                        file_bytes = pbody.size();
                    } else if (name_field == "stageTimingsJson") {
                        stage_timings = Json::parse_or_null(pbody);
                    } else if (name_field == "executedModulesJson") {
                        executed_modules = Json::parse_or_null(pbody);
                    }
                }
                pos = next;
            }
        }
    }

    return biometrics_node_.analyze_video_microsignals(filename, file_bytes, stage_timings, executed_modules);
}

// ---------------------------------------------------------------------------
// Universal AI Clinical Diagnosis Proxy (`POST /api/ai-diagnosis` via libcurl)
// ---------------------------------------------------------------------------
Json WebBridgeNode::handle_ai_diagnosis(const Json& req) const {
    const double t0 = now_monotonic_ms();
    std::string api_key = trim(req.get_string("apiKey", ""));
    if (!api_key.empty() && (api_key.front() == '"' || api_key.front() == '\'')) api_key.erase(api_key.begin());
    if (!api_key.empty() && (api_key.back() == '"' || api_key.back() == '\'')) api_key.pop_back();

    if (api_key.empty()) {
        Json err = Json::object();
        err["ok"] = false;
        err["errorReason"] = "API key is empty.";
        err["latencyMs"] = 0;
        return err;
    }

    const bool is_verify = req.get_string("mode", "diagnose") == "verify";
    const std::string prompt = is_verify ? "Reply OK." : req.get_string("prompt", "Reply OK.");
    const std::string sys_prompt = is_verify ? "" : req.get_string("systemPrompt", "");
    const std::string pref_prov = req.get_string("preferredProvider", "");
    const std::string pref_model = req.get_string("preferredModel", "");

    std::vector<std::string> order;
    if (api_key.rfind("sk-ant-", 0) == 0) order = {"anthropic"};
    else if (api_key.rfind("gsk_", 0) == 0) order = {"groq"};
    else if (api_key.rfind("sk-or-", 0) == 0) order = {"openrouter"};
    else if (api_key.rfind("xai-", 0) == 0) order = {"xai"};
    else if (api_key.rfind("csk-", 0) == 0) order = {"cerebras"};
    else if (api_key.rfind("AIza", 0) == 0) order = {"gemini"};
    else if (api_key.rfind("AQ", 0) == 0) order = {"vertex_express", "gemini"};
    else if (api_key.rfind("sk-", 0) == 0) order = {"openai", "deepseek", "openrouter"};
    else order = {"gemini", "vertex_express", "openai", "groq", "openrouter", "deepseek", "mistral", "anthropic"};

    if (!pref_prov.empty()) {
        auto it = std::find(order.begin(), order.end(), pref_prov);
        if (it != order.end()) {
            order.erase(it);
            order.insert(order.begin(), pref_prov);
        }
    }

    std::string last_err = "Unable to authenticate API key with supported AI providers.";
    const long timeout = is_verify ? 10L : 28L;

    for (const auto& prov : order) {
        if (prov == "gemini" || prov == "vertex_express") {
            const bool use_vertex = (prov == "vertex_express");
            std::vector<std::string> models = {
                "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-2.5-pro"
            };
            if (pref_prov == prov && !pref_model.empty()) {
                models.erase(std::remove(models.begin(), models.end(), pref_model), models.end());
                models.insert(models.begin(), pref_model);
            }
            for (const auto& m : models) {
                std::string url = use_vertex
                    ? ("https://aiplatform.googleapis.com/v1/publishers/google/models/" + url_encode(m) + ":generateContent?key=" + url_encode(api_key))
                    : ("https://generativelanguage.googleapis.com/v1beta/models/" + url_encode(m) + ":generateContent?key=" + url_encode(api_key));
                std::vector<std::string> hdrs;
                if (!use_vertex) hdrs.push_back("x-goog-api-key: " + api_key);

                std::string full_text = (!sys_prompt.empty() && !is_verify) ? (sys_prompt + "\n\n" + prompt) : prompt;
                Json payload = Json::object();
                Json part = Json::object();
                part["text"] = full_text;
                Json content = Json::object();
                content["role"] = "user";
                content["parts"] = Json::array({part});
                payload["contents"] = Json::array({content});
                Json gen = Json::object();
                gen["temperature"] = is_verify ? 0.0 : 0.3;
                gen["maxOutputTokens"] = is_verify ? 24 : 3000;
                payload["generationConfig"] = std::move(gen);

                const std::string body_str = payload.dump();
                auto r = curl_http_json(url, "POST", hdrs, &body_str, timeout);
                Json parsed = Json::parse_or_null(r.body);
                if (r.status == 200 && parsed.is_object()) {
                    const auto& cands = parsed.at_or_null("candidates");
                    if (cands.is_array() && !cands.as_array().empty()) {
                        const auto& parts = cands.as_array()[0].at_or_null("content").at_or_null("parts");
                        std::string out_txt;
                        if (parts.is_array()) {
                            for (const auto& p : parts.as_array()) {
                                if (!p.get_bool("thought", false) && p.at_or_null("text").is_string()) {
                                    if (!out_txt.empty()) out_txt += "\n";
                                    out_txt += p.get_string("text");
                                }
                            }
                        }
                        if (!out_txt.empty()) {
                            Json ok = Json::object();
                            ok["ok"] = true;
                            ok["provider"] = prov;
                            ok["providerLabel"] = use_vertex ? "Google Vertex AI" : "Google Gemini";
                            ok["modelUsed"] = m;
                            ok["discoveredCount"] = static_cast<int>(models.size());
                            ok["text"] = trim(out_txt);
                            ok["latencyMs"] = static_cast<int>(std::llround(now_monotonic_ms() - t0));
                            return ok;
                        }
                    }
                }
                last_err = (use_vertex ? "Vertex (" : "Gemini (") + std::to_string(r.status) + "): " + extract_llm_err(parsed, r.body, r.curl_err);
                if (r.status == 401 || r.status == 403) break;
            }
        } else if (prov == "anthropic") {
            std::vector<std::string> models = {"claude-3-5-haiku-latest", "claude-3-5-sonnet-latest", "claude-3-haiku-20240307"};
            if (pref_prov == "anthropic" && !pref_model.empty()) {
                models.erase(std::remove(models.begin(), models.end(), pref_model), models.end());
                models.insert(models.begin(), pref_model);
            }
            for (const auto& m : models) {
                Json payload = Json::object();
                payload["model"] = m;
                payload["max_tokens"] = is_verify ? 16 : 1600;
                payload["temperature"] = is_verify ? 0.0 : 0.3;
                Json umsg = Json::object();
                umsg["role"] = "user";
                umsg["content"] = prompt;
                payload["messages"] = Json::array({umsg});
                if (!sys_prompt.empty() && !is_verify) payload["system"] = sys_prompt;

                const std::string body_str = payload.dump();
                auto r = curl_http_json(
                    "https://api.anthropic.com/v1/messages",
                    "POST",
                    {"x-api-key: " + api_key, "anthropic-version: 2023-06-01"},
                    &body_str,
                    timeout
                );
                Json parsed = Json::parse_or_null(r.body);
                if (r.status == 200 && parsed.is_object()) {
                    const auto& blocks = parsed.at_or_null("content");
                    std::string out_txt;
                    if (blocks.is_array()) {
                        for (const auto& b : blocks.as_array()) {
                            if (b.at_or_null("text").is_string()) {
                                if (!out_txt.empty()) out_txt += "\n";
                                out_txt += b.get_string("text");
                            }
                        }
                    }
                    if (!out_txt.empty()) {
                        Json ok = Json::object();
                        ok["ok"] = true;
                        ok["provider"] = "anthropic";
                        ok["providerLabel"] = "Anthropic Claude";
                        ok["modelUsed"] = m;
                        ok["discoveredCount"] = static_cast<int>(models.size());
                        ok["text"] = trim(out_txt);
                        ok["latencyMs"] = static_cast<int>(std::llround(now_monotonic_ms() - t0));
                        return ok;
                    }
                }
                last_err = "Anthropic (" + std::to_string(r.status) + "): " + extract_llm_err(parsed, r.body, r.curl_err);
                if (r.status == 401 || r.status == 403) break;
            }
        } else {
            const auto& cfgs = openai_compat_cfgs();
            auto cit = cfgs.find(prov);
            if (cit == cfgs.end()) continue;
            auto models = cit->second.models;
            if (pref_prov == prov && !pref_model.empty()) {
                models.erase(std::remove(models.begin(), models.end(), pref_model), models.end());
                models.insert(models.begin(), pref_model);
            }
            std::vector<std::string> hdrs = {"Authorization: Bearer " + api_key};
            if (prov == "openrouter") {
                hdrs.push_back("HTTP-Referer: http://localhost:3000");
                hdrs.push_back("X-Title: NeuroPain AI");
            }
            for (const auto& m : models) {
                Json msgs = Json::array();
                if (!sys_prompt.empty() && !is_verify) {
                    Json sm = Json::object();
                    sm["role"] = "system";
                    sm["content"] = sys_prompt;
                    msgs.push_back(std::move(sm));
                }
                Json um = Json::object();
                um["role"] = "user";
                um["content"] = prompt;
                msgs.push_back(std::move(um));

                Json payload = Json::object();
                payload["model"] = m;
                payload["messages"] = std::move(msgs);
                payload["max_tokens"] = is_verify ? 16 : 1600;
                payload["temperature"] = is_verify ? 0.0 : 0.3;

                const std::string body_str = payload.dump();
                auto r = curl_http_json(cit->second.chat_url, "POST", hdrs, &body_str, timeout);
                Json parsed = Json::parse_or_null(r.body);
                if (r.status == 200 && parsed.is_object()) {
                    const auto& choices = parsed.at_or_null("choices");
                    if (choices.is_array() && !choices.as_array().empty()) {
                        std::string out_txt = trim(choices.as_array()[0].at_or_null("message").get_string("content", ""));
                        if (!out_txt.empty()) {
                            Json ok = Json::object();
                            ok["ok"] = true;
                            ok["provider"] = prov;
                            ok["providerLabel"] = cit->second.label;
                            ok["modelUsed"] = m;
                            ok["discoveredCount"] = static_cast<int>(models.size());
                            ok["text"] = out_txt;
                            ok["latencyMs"] = static_cast<int>(std::llround(now_monotonic_ms() - t0));
                            return ok;
                        }
                    }
                }
                last_err = cit->second.label + " (" + std::to_string(r.status) + "): " + extract_llm_err(parsed, r.body, r.curl_err);
                if (r.status == 401 || r.status == 403) break;
            }
        }
    }

    Json fail = Json::object();
    fail["ok"] = false;
    fail["errorReason"] = last_err;
    fail["latencyMs"] = static_cast<int>(std::llround(now_monotonic_ms() - t0));
    return fail;
}

// ---------------------------------------------------------------------------
// Health & ROS 2 Telemetry Status JSON Builders
// ---------------------------------------------------------------------------
Json WebBridgeNode::c_core_status() const {
    char core_info[256] = {};
    int omp_threads = neuropain_core_get_info(core_info, sizeof(core_info));

    bool cuda_ready = false;
    std::string gpu_name = "CPU OpenMP Fallback";
    int vram_mb = 0;
#ifdef NEUROPAIN_HAS_CUDA
    char cuda_info[256] = {};
    if (neuropain_cuda_get_info(cuda_info, sizeof(cuda_info)) > 0) {
        cuda_ready = true;
        gpu_name = cuda_info;
    }
#endif

    Json c = Json::object();
    c["cpuCoreReady"] = true;
    c["cudaCoreReady"] = cuda_ready;
    c["openmpThreads"] = omp_threads;
    c["cpuInfo"] = std::string(core_info);
    c["gpuInfo"] = gpu_name;
    c["gpuVramMb"] = vram_mb;
    c["activeImageBackend"] = cuda_ready ? "cuda_sm61" : "openmp_c_native";
    c["activeGeometryBackend"] = "openmp_c_native_cpp20";
    c["onnxRuntimeVersion"] = OrtRuntime::instance().version();
    c["onnxProvider"] = OrtRuntime::instance().active_provider();
    c["zeroPythonGil"] = true;
    return c;
}

Json WebBridgeNode::health() const {
    Json h = Json::object();
    h["node"] = "web_bridge_node";
    h["ready"] = running_.load();
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        h["connectedClients"] = static_cast<int>(ws_clients_.size());
    }
    h["messagesStreamed"] = static_cast<int64_t>(messages_streamed_.load());
    h["httpRequestsServed"] = static_cast<int64_t>(http_requests_served_.load());
    h["subscriptions"] = Json::array({
        "/camera/camera_info",
        "/face/mesh_3d",
        "/face/pose_90",
        "/ear/metrics",
        "/face/depth_normal",
        "/face/skin_rgb",
        "/telemetry/vitals",
    });
    h["publishers"] = Json::array({});
    h["services"] = Json::array({});
    return h;
}

Json WebBridgeNode::ros2_status() const {
    Json nodes = Json::object();
    nodes["camera_node"] = camera_node_.health();
    nodes["vision_c_core_node"] = vision_node_.health();
    nodes["depth_ai_node"] = depth_node_.health();
    nodes["biometrics_telemetry_node"] = biometrics_node_.health();
    nodes["history_db_node"] = history_node_.health();
    nodes["web_bridge_node"] = health();

    Json topics = Json::array();
    for (const auto& t : bus_.list_topics()) topics.push_back(t);

    Json services = Json::array();
    for (const auto& s : bus_.list_services()) services.push_back(s);

    Json out = Json::object();
    out["mode"] = "ros2-cpp20-native-graph";
    out["nodeCount"] = 6;
    out["nodes"] = std::move(nodes);
    out["topics"] = std::move(topics);
    out["services"] = std::move(services);
    out["cCore"] = c_core_status();
    return out;
}

Json WebBridgeNode::health_endpoint() const {
    Json rstat = ros2_status();
    Json ros2_brief = Json::object();
    ros2_brief["mode"] = rstat.at_or_null("mode");
    ros2_brief["nodeCount"] = rstat.at_or_null("nodeCount");
    ros2_brief["nodes"] = Json::array({
        "camera_node",
        "vision_c_core_node",
        "depth_ai_node",
        "biometrics_telemetry_node",
        "history_db_node",
        "web_bridge_node",
    });
    ros2_brief["topics"] = rstat.at_or_null("topics");
    ros2_brief["services"] = rstat.at_or_null("services");

    Json h = Json::object();
    h["status"] = "ok";
    h["detectorReady"] = true;
    h["detectorLoading"] = false;
    h["loadTimeSec"] = std::round((now_epoch_sec() - start_time_sec_) * 100.0) / 100.0;
    h["loadError"] = Json(nullptr);
    h["engine"] = "py-feat-hybrid";
    h["nativeEngine"] = "neuropain_engine (C++20 + OpenMP + ONNX Runtime C++ + FFTW3 + libsqlite3)";
    h["ageEngine"] = biometrics_node_.age_status();
    h["face3d"] = vision_node_.status();
    h["depthEngine"] = depth_node_.status();
    h["cCore"] = c_core_status();
    h["ros2"] = std::move(ros2_brief);
    return h;
}

} // namespace neuropain
