#pragma once

#include "ros2_bus.hpp"

#include <atomic>
#include <mutex>
#include <sqlite3.h>
#include <string>

namespace neuropain {

/**
 * ROS 2 Node 5: history_db_node
 * Native C++20 `libsqlite3` persistence for `Tarix`, `Tahlil`, and anonymous consent-based
 * 60-second per-person calibration baselines (`baseline_profiles`, random UUID, zero face embeddings!).
 * Exposes RPC Service: `/history/query` (`list`, `save`, `delete`, `clear`)
 */
class HistoryDBNode {
public:
    HistoryDBNode(ROS2TopicBus& bus, const std::string& db_path);
    ~HistoryDBNode();

    bool init();

    // Direct REST helpers for GET/POST/DELETE /api/history (preserved 100%)
    Json list_records(int limit = 100);
    Json save_record(const Json& record);
    Json delete_record(const std::string& id);
    Json clear_all();

    // P0-4: Anonymous consent-based per-person baseline calibration CRUD (`baseline_profiles`)
    Json save_baseline_profile(const Json& profile);
    Json get_baseline_profile(const std::string& profile_id);
    Json list_baseline_profiles(int limit = 30);
    Json delete_baseline_profile(const std::string& profile_id);
    int schema_version() const;

    Json health() const;
    std::string name() const { return "history_db_node"; }

private:
    Json handle_history_service(const Json& req);
    bool ensure_schema();
    bool run_migrations();

    ROS2TopicBus& bus_;
    std::string db_path_;
    mutable std::mutex db_mu_;
    sqlite3* db_ = nullptr;
    std::atomic<uint64_t> history_calls_{0};
};

} // namespace neuropain
