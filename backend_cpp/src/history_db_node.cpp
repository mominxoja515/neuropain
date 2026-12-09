#include "history_db_node.hpp"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <iostream>
#include <random>

namespace neuropain {

namespace {

std::string utc_now_iso() {
    std::time_t t = std::time(nullptr);
    std::tm tm_utc{};
    gmtime_r(&t, &tm_utc);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
    return buf;
}

std::string generate_uuid_v4() {
    thread_local std::mt19937_64 rng(std::random_device{}());
    std::uniform_int_distribution<uint64_t> dist;
    uint64_t a = dist(rng);
    uint64_t b = dist(rng);
    a = (a & 0xFFFFFFFFFFFF0FFFULL) | 0x0000000000004000ULL;
    b = (b & 0x3FFFFFFFFFFFFFFFULL) | 0x8000000000000000ULL;
    char buf[40];
    std::snprintf(
        buf,
        sizeof(buf),
        "%08x-%04x-%04x-%04x-%012llx",
        static_cast<uint32_t>(a >> 32),
        static_cast<uint32_t>((a >> 16) & 0xFFFFu),
        static_cast<uint32_t>(a & 0xFFFFu),
        static_cast<uint32_t>(b >> 48),
        static_cast<unsigned long long>(b & 0xFFFFFFFFFFFFULL)
    );
    return buf;
}

} // namespace

HistoryDBNode::HistoryDBNode(ROS2TopicBus& bus, const std::string& db_path)
    : bus_(bus), db_path_(db_path) {
    bus_.register_service("/history/query", [this](const Json& req) {
        return handle_history_service(req);
    });
}

HistoryDBNode::~HistoryDBNode() {
    std::lock_guard<std::mutex> lk(db_mu_);
    if (db_) {
        sqlite3_close(db_);
        db_ = nullptr;
    }
}

bool HistoryDBNode::init() {
    std::lock_guard<std::mutex> lk(db_mu_);
    if (db_) return true;
    int rc = sqlite3_open(db_path_.c_str(), &db_);
    if (rc != SQLITE_OK) {
        std::cerr << "[ROS2:history_db_node] sqlite3_open failed: "
                  << (db_ ? sqlite3_errmsg(db_) : "oom") << "\n";
        if (db_) { sqlite3_close(db_); db_ = nullptr; }
        return false;
    }
    sqlite3_busy_timeout(db_, 3000);
    bool ok = ensure_schema() && run_migrations();
    if (ok) {
        std::cout << "[ROS2:history_db_node] Ready | Native libsqlite3 (" << db_path_
                  << ", schema v2 w/ baseline_profiles)\n";
    }
    return ok;
}

bool HistoryDBNode::ensure_schema() {
    if (!db_) return false;
    // Preserve existing scan_history and scan_sessions 100% intact!
    const char* sql = R"SQL(
        CREATE TABLE IF NOT EXISTS scan_history (
            id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            patient_name TEXT NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS scan_sessions (
            id TEXT PRIMARY KEY,
            patient_name TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            pspi_score REAL,
            bpm REAL,
            alertness_pct REAL,
            age_estimate TEXT,
            payload_json TEXT
        );
    )SQL";
    char* errmsg = nullptr;
    int rc = sqlite3_exec(db_, sql, nullptr, nullptr, &errmsg);
    if (rc != SQLITE_OK) {
        if (errmsg) {
            std::cerr << "[ROS2:history_db_node] schema error: " << errmsg << "\n";
            sqlite3_free(errmsg);
        }
        return false;
    }
    return true;
}

bool HistoryDBNode::run_migrations() {
    if (!db_) return false;
    int ver = 0;
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, "PRAGMA user_version;", -1, &stmt, nullptr) == SQLITE_OK) {
        if (sqlite3_step(stmt) == SQLITE_ROW) {
            ver = sqlite3_column_int(stmt, 0);
        }
        sqlite3_finalize(stmt);
    }

    if (ver < 2) {
        // Migration v2 (P0-4): Anonymous consent-based per-person baseline calibration profiles
        // Zero names, zero face embeddings — strictly random UUID profile_id!
        const char* mig_v2 = R"SQL(
            CREATE TABLE IF NOT EXISTS baseline_profiles (
                profile_id TEXT PRIMARY KEY,
                consent_granted INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                duration_sec REAL NOT NULL,
                sample_count INTEGER NOT NULL,
                region_lab_json TEXT NOT NULL,
                au_stats_json TEXT NOT NULL,
                resting_bpm REAL,
                resting_bpm_confidence REAL,
                resting_tremor_json TEXT NOT NULL,
                camera_meta_json TEXT NOT NULL
            );
            PRAGMA user_version = 2;
        )SQL";
        char* errmsg = nullptr;
        int rc = sqlite3_exec(db_, mig_v2, nullptr, nullptr, &errmsg);
        if (rc != SQLITE_OK) {
            if (errmsg) {
                std::cerr << "[ROS2:history_db_node] migration v2 error: " << errmsg << "\n";
                sqlite3_free(errmsg);
            }
            return false;
        }
    }
    return true;
}

int HistoryDBNode::schema_version() const {
    std::lock_guard<std::mutex> lk(db_mu_);
    if (!db_) return 0;
    int ver = 0;
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, "PRAGMA user_version;", -1, &stmt, nullptr) == SQLITE_OK) {
        if (sqlite3_step(stmt) == SQLITE_ROW) ver = sqlite3_column_int(stmt, 0);
        sqlite3_finalize(stmt);
    }
    return ver;
}

Json HistoryDBNode::list_records(int limit) {
    std::lock_guard<std::mutex> lk(db_mu_);
    Json out = Json::object();
    Json recs = Json::array();
    if (!db_) {
        out["records"] = recs;
        return out;
    }

    const char* sql = "SELECT payload_json FROM scan_history ORDER BY timestamp DESC LIMIT ?";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_int(stmt, 1, std::max(1, std::min(100, limit)));
        while (sqlite3_step(stmt) == SQLITE_ROW) {
            const unsigned char* txt = sqlite3_column_text(stmt, 0);
            if (txt) {
                Json parsed;
                if (Json::parse(reinterpret_cast<const char*>(txt), parsed)) {
                    recs.push_back(std::move(parsed));
                }
            }
        }
        sqlite3_finalize(stmt);
    }
    out["records"] = std::move(recs);
    return out;
}

Json HistoryDBNode::save_record(const Json& record_in) {
    std::lock_guard<std::mutex> lk(db_mu_);
    Json rec = record_in;
    std::string id = rec.get_string("id", "");
    if (id.empty()) {
        char buf[48];
        std::snprintf(buf, sizeof(buf), "scan_%lld", static_cast<long long>(now_epoch_sec() * 1000.0));
        id = buf;
        rec["id"] = id;
    }
    std::string ts = rec.get_string("timestamp", "");
    if (ts.empty()) { ts = utc_now_iso(); rec["timestamp"] = ts; }
    std::string patient = rec.get_string("patientName", "Anonymous Patient");
    if (patient.empty()) patient = "Anonymous Patient";
    std::string payload_str = rec.dump();

    if (db_) {
        const char* sql_h = "INSERT OR REPLACE INTO scan_history (id, timestamp, patient_name, payload_json) VALUES (?, ?, ?, ?)";
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db_, sql_h, -1, &stmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(stmt, 1, id.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(stmt, 2, ts.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(stmt, 3, patient.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(stmt, 4, payload_str.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_step(stmt);
            sqlite3_finalize(stmt);
        }

        double pspi = rec.get_double("normalizedPSPI", 0.0);
        double bpm = rec.at_or_null("cardioSkin").get_double("heartRateBpm", 72.0);
        double alert = rec.at_or_null("bioAge").get_double("vitalityScore", 90.0);
        std::string age_lbl = rec.at_or_null("bioAge").get_string("ageRangeLabel", "");

        const char* sql_s =
            "INSERT OR REPLACE INTO scan_sessions (id, patient_name, timestamp, pspi_score, bpm, alertness_pct, age_estimate, payload_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)";
        if (sqlite3_prepare_v2(db_, sql_s, -1, &stmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(stmt, 1, id.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(stmt, 2, patient.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(stmt, 3, ts.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_double(stmt, 4, pspi);
            sqlite3_bind_double(stmt, 5, bpm);
            sqlite3_bind_double(stmt, 6, alert);
            sqlite3_bind_text(stmt, 7, age_lbl.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(stmt, 8, payload_str.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_step(stmt);
            sqlite3_finalize(stmt);
        }
    }

    Json out = Json::object();
    out["status"] = "saved";
    out["ok"] = true;
    out["id"] = id;
    return out;
}

Json HistoryDBNode::delete_record(const std::string& id) {
    std::lock_guard<std::mutex> lk(db_mu_);
    if (db_ && !id.empty()) {
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db_, "DELETE FROM scan_history WHERE id = ?", -1, &stmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(stmt, 1, id.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_step(stmt);
            sqlite3_finalize(stmt);
        }
        if (sqlite3_prepare_v2(db_, "DELETE FROM scan_sessions WHERE id = ?", -1, &stmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(stmt, 1, id.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_step(stmt);
            sqlite3_finalize(stmt);
        }
    }
    Json out = Json::object();
    out["status"] = "deleted";
    out["ok"] = true;
    out["id"] = id;
    return out;
}

Json HistoryDBNode::clear_all() {
    std::lock_guard<std::mutex> lk(db_mu_);
    if (db_) {
        sqlite3_exec(db_, "DELETE FROM scan_history; DELETE FROM scan_sessions;", nullptr, nullptr, nullptr);
    }
    Json out = Json::object();
    out["status"] = "cleared";
    out["ok"] = true;
    return out;
}

// ============================================================================
// P0-4: Anonymous Consent-Based Per-Person Calibration Baselines
// ============================================================================

Json HistoryDBNode::save_baseline_profile(const Json& profile_in) {
    std::lock_guard<std::mutex> lk(db_mu_);
    Json out = Json::object();
    if (!db_) {
        out["ok"] = false;
        out["error"] = "Database not initialized";
        return out;
    }

    std::string profile_id = profile_in.get_string("profile_id", "");
    if (profile_id.empty()) profile_id = generate_uuid_v4();
    const bool consent = profile_in.get_bool("consent_granted", true);
    const std::string now_iso = utc_now_iso();
    const std::string created_at = profile_in.get_string("created_at", now_iso);
    const double duration_sec = profile_in.get_double("duration_sec", 60.0);
    const int sample_count = profile_in.get_int("sample_count", 0);
    const std::string region_lab_str = profile_in.at_or_null("region_lab").is_object()
        ? profile_in.at_or_null("region_lab").dump()
        : "{}";
    const std::string au_stats_str = profile_in.at_or_null("au_stats").is_object()
        ? profile_in.at_or_null("au_stats").dump()
        : "{}";
    const double resting_bpm = profile_in.get_double("resting_bpm", 0.0);
    const bool has_bpm = profile_in.at_or_null("resting_bpm").is_number() && resting_bpm > 30.0;
    const double resting_bpm_conf = profile_in.get_double("resting_bpm_confidence", 0.0);
    const std::string tremor_str = profile_in.at_or_null("resting_tremor").is_object()
        ? profile_in.at_or_null("resting_tremor").dump()
        : "{}";
    const std::string cam_meta_str = profile_in.at_or_null("camera_meta").is_object()
        ? profile_in.at_or_null("camera_meta").dump()
        : "{}";

    const char* sql = R"SQL(
        INSERT OR REPLACE INTO baseline_profiles (
            profile_id, consent_granted, created_at, updated_at, duration_sec,
            sample_count, region_lab_json, au_stats_json, resting_bpm,
            resting_bpm_confidence, resting_tremor_json, camera_meta_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    )SQL";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        out["ok"] = false;
        out["error"] = sqlite3_errmsg(db_);
        return out;
    }
    sqlite3_bind_text(stmt, 1, profile_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(stmt, 2, consent ? 1 : 0);
    sqlite3_bind_text(stmt, 3, created_at.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 4, now_iso.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_double(stmt, 5, duration_sec);
    sqlite3_bind_int(stmt, 6, sample_count);
    sqlite3_bind_text(stmt, 7, region_lab_str.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 8, au_stats_str.c_str(), -1, SQLITE_TRANSIENT);
    if (has_bpm) sqlite3_bind_double(stmt, 9, resting_bpm);
    else sqlite3_bind_null(stmt, 9);
    sqlite3_bind_double(stmt, 10, resting_bpm_conf);
    sqlite3_bind_text(stmt, 11, tremor_str.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 12, cam_meta_str.c_str(), -1, SQLITE_TRANSIENT);
    int rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);

    out["ok"] = (rc == SQLITE_DONE);
    out["profile_id"] = profile_id;
    out["updated_at"] = now_iso;
    return out;
}

Json HistoryDBNode::get_baseline_profile(const std::string& profile_id) {
    std::lock_guard<std::mutex> lk(db_mu_);
    Json out = Json::object();
    if (!db_ || profile_id.empty()) {
        out["ok"] = false;
        out["error"] = "Profile not found";
        return out;
    }

    const char* sql = R"SQL(
        SELECT profile_id, consent_granted, created_at, updated_at, duration_sec,
               sample_count, region_lab_json, au_stats_json, resting_bpm,
               resting_bpm_confidence, resting_tremor_json, camera_meta_json
        FROM baseline_profiles WHERE profile_id = ?
    )SQL";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(stmt, 1, profile_id.c_str(), -1, SQLITE_TRANSIENT);
        if (sqlite3_step(stmt) == SQLITE_ROW) {
            auto col_str = [&](int idx) -> std::string {
                const unsigned char* s = sqlite3_column_text(stmt, idx);
                return s ? std::string(reinterpret_cast<const char*>(s)) : "";
            };
            Json p = Json::object();
            p["profile_id"] = col_str(0);
            p["consent_granted"] = sqlite3_column_int(stmt, 1) != 0;
            p["created_at"] = col_str(2);
            p["updated_at"] = col_str(3);
            p["duration_sec"] = sqlite3_column_double(stmt, 4);
            p["sample_count"] = sqlite3_column_int(stmt, 5);
            p["region_lab"] = Json::parse_or_null(col_str(6));
            p["au_stats"] = Json::parse_or_null(col_str(7));
            p["resting_bpm"] = sqlite3_column_type(stmt, 8) == SQLITE_NULL
                ? Json(nullptr)
                : Json(sqlite3_column_double(stmt, 8));
            p["resting_bpm_confidence"] = sqlite3_column_double(stmt, 9);
            p["resting_tremor"] = Json::parse_or_null(col_str(10));
            p["camera_meta"] = Json::parse_or_null(col_str(11));
            sqlite3_finalize(stmt);
            out["ok"] = true;
            out["profile"] = std::move(p);
            return out;
        }
        sqlite3_finalize(stmt);
    }
    out["ok"] = false;
    out["error"] = "Profile not found";
    return out;
}

Json HistoryDBNode::list_baseline_profiles(int limit) {
    std::lock_guard<std::mutex> lk(db_mu_);
    Json out = Json::object();
    Json arr = Json::array();
    if (db_) {
        const char* sql = R"SQL(
            SELECT profile_id, created_at, updated_at, duration_sec, sample_count,
                   resting_bpm, resting_bpm_confidence
            FROM baseline_profiles ORDER BY updated_at DESC LIMIT ?
        )SQL";
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_int(stmt, 1, std::max(1, std::min(100, limit)));
            while (sqlite3_step(stmt) == SQLITE_ROW) {
                auto col_str = [&](int idx) -> std::string {
                    const unsigned char* s = sqlite3_column_text(stmt, idx);
                    return s ? std::string(reinterpret_cast<const char*>(s)) : "";
                };
                Json row = Json::object();
                row["profile_id"] = col_str(0);
                row["created_at"] = col_str(1);
                row["updated_at"] = col_str(2);
                row["duration_sec"] = sqlite3_column_double(stmt, 3);
                row["sample_count"] = sqlite3_column_int(stmt, 4);
                row["resting_bpm"] = sqlite3_column_type(stmt, 5) == SQLITE_NULL
                    ? Json(nullptr)
                    : Json(sqlite3_column_double(stmt, 5));
                row["resting_bpm_confidence"] = sqlite3_column_double(stmt, 6);
                arr.push_back(std::move(row));
            }
            sqlite3_finalize(stmt);
        }
    }
    out["ok"] = true;
    out["profiles"] = std::move(arr);
    return out;
}

Json HistoryDBNode::delete_baseline_profile(const std::string& profile_id) {
    std::lock_guard<std::mutex> lk(db_mu_);
    if (db_ && !profile_id.empty()) {
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db_, "DELETE FROM baseline_profiles WHERE profile_id = ?", -1, &stmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(stmt, 1, profile_id.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_step(stmt);
            sqlite3_finalize(stmt);
        }
    }
    Json out = Json::object();
    out["ok"] = true;
    out["profile_id"] = profile_id;
    return out;
}

Json HistoryDBNode::handle_history_service(const Json& req) {
    history_calls_.fetch_add(1, std::memory_order_relaxed);
    std::string action = req.get_string("action", "list");
    if (action == "clear") return clear_all();
    if (action == "delete") return delete_record(req.get_string("id", req.get_string("sessionId", "")));
    if (action == "save") {
        const auto& full = req.at_or_null("fullResult");
        return save_record(full.is_object() ? full : req);
    }
    Json res = list_records(req.get_int("limit", 50));
    res["ok"] = true;
    return res;
}

Json HistoryDBNode::health() const {
    Json h = Json::object();
    h["node"] = "history_db_node";
    h["ready"] = (db_ != nullptr);
    h["dbPath"] = db_path_;
    h["schemaVersion"] = schema_version();
    h["historyCalls"] = static_cast<int64_t>(history_calls_.load());
    h["biometricLockEnabled"] = false;
    h["publishers"] = Json::array({});
    h["subscriptions"] = Json::array({});
    h["services"] = Json::array({"/history/query"});
    return h;
}

} // namespace neuropain
