#include <gtest/gtest.h>

#include "biometrics_telemetry_node.hpp"
#include "camera_node.hpp"
#include "face_regions_generated.hpp"
#include "history_db_node.hpp"
#include "shared_frame_buffer.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <set>
#include <sqlite3.h>
#include <string>
#include <vector>

namespace neuropain {
namespace {

FramePacket make_synthetic_face_packet(
    uint8_t r,
    uint8_t g,
    uint8_t b,
    bool compressed_jpeg,
    double ts_ms
) {
    FramePacket pkt;
    pkt.seq = 1;
    pkt.capture_ts_ms = ts_ms;
    pkt.actual_fps = 30.0f;
    pkt.color_fidelity = compressed_jpeg ? ColorFidelity::CompressedJpeg : ColorFidelity::RawV4L2;
    pkt.is_compressed_jpeg = compressed_jpeg;
    pkt.landmark_count = 468;
    pkt.landmarks_xyz.resize(468u * 3u);

    // Populate anatomically plausible normalized 468 landmarks inside [0.25..0.75]
    for (int i = 0; i < 468; ++i) {
        pkt.landmarks_xyz[i * 3 + 0] = 0.50f + 0.08f * std::sin(static_cast<float>(i) * 0.13f);
        pkt.landmarks_xyz[i * 3 + 1] = 0.48f + 0.12f * std::cos(static_cast<float>(i) * 0.11f);
        pkt.landmarks_xyz[i * 3 + 2] = -0.04f;
    }
    // Pin key region anchor landmarks cleanly
    pkt.landmarks_xyz[10 * 3 + 0] = 0.50f; pkt.landmarks_xyz[10 * 3 + 1] = 0.25f;
    pkt.landmarks_xyz[152 * 3 + 0] = 0.50f; pkt.landmarks_xyz[152 * 3 + 1] = 0.72f;
    pkt.landmarks_xyz[1 * 3 + 0] = 0.50f; pkt.landmarks_xyz[1 * 3 + 1] = 0.50f;

    pkt.rgb.width = 160;
    pkt.rgb.height = 120;
    pkt.rgb.data.resize(static_cast<size_t>(160) * 120 * 3u);
    for (size_t i = 0; i < static_cast<size_t>(160) * 120; ++i) {
        pkt.rgb.data[i * 3 + 0] = r;
        pkt.rgb.data[i * 3 + 1] = g;
        pkt.rgb.data[i * 3 + 2] = b;
    }
    pkt.has_full_blendshapes = true;
    return pkt;
}

TEST(Phase1P0, SharedFaceRegionsAllTwelveValid) {
    EXPECT_EQ(kFaceRegionCount, 12u);
    std::set<std::string> ids;
    for (size_t i = 0; i < kFaceRegionCount; ++i) {
        ids.insert(kFaceRegions[i].id);
        EXPECT_GT(kFaceRegions[i].landmark_count, 0u);
        for (size_t k = 0; k < kFaceRegions[i].landmark_count; ++k) {
            EXPECT_LT(kFaceRegions[i].landmarks[k], 468u);
        }
    }
    EXPECT_EQ(ids.count("forehead"), 1u);
    EXPECT_EQ(ids.count("left_cheek"), 1u);
    EXPECT_EQ(ids.count("right_cheek"), 1u);
    EXPECT_EQ(ids.count("nose"), 1u);
    EXPECT_EQ(ids.count("chin"), 1u);
    EXPECT_EQ(ids.count("upper_lip"), 1u);
    EXPECT_EQ(ids.count("lower_lip"), 1u);
    EXPECT_EQ(ids.count("left_eyelid"), 1u);
    EXPECT_EQ(ids.count("right_eyelid"), 1u);
    EXPECT_EQ(ids.count("left_ear"), 1u);
    EXPECT_EQ(ids.count("right_ear"), 1u);
    EXPECT_EQ(ids.count("neck"), 1u);
}

TEST(Phase1P0, MetricEnvelopeSchemaValidation) {
    Json good = make_metric_envelope(
        "rppg.bpm", 72.5, true, "bpm", 1234.5, 0.88, {"no_baseline"}, "cpp20_engine", false, 0.0, "forehead"
    );
    std::string err;
    EXPECT_TRUE(validate_metric_envelope(good, &err)) << err;

    Json bad_conf = good;
    bad_conf["confidence"] = 1.5;
    EXPECT_FALSE(validate_metric_envelope(bad_conf, &err));

    Json bad_flag = good;
    bad_flag["quality_flags"] = Json::array({"made_up_flag"});
    EXPECT_FALSE(validate_metric_envelope(bad_flag, &err));

    Json bad_src = good;
    bad_src["source"] = "unknown_cloud";
    EXPECT_FALSE(validate_metric_envelope(bad_src, &err));
}

TEST(Phase1P0, ColorSignalIntegrityRejectsCompressedJpeg) {
    ROS2TopicBus bus;
    BiometricsTelemetryNode bio(bus, "/nonexistent");

    // Compressed JPEG frame MUST be rejected for color & rPPG measurements!
    FramePacket jpg_pkt = make_synthetic_face_packet(210, 165, 145, true, 1000.0);
    std::vector<RegionMeasurement> regions;
    std::vector<std::string> flags;
    EXPECT_FALSE(BiometricsTelemetryNode::extract_region_measurements(jpg_pkt, 0.0f, regions, flags));
    EXPECT_NE(std::find(flags.begin(), flags.end(), "low_color_fidelity"), flags.end());

    Json vit_jpg = bio.process_frame_packet(jpg_pkt);
    EXPECT_TRUE(vit_jpg.at_or_null("bpm").is_null());
    EXPECT_DOUBLE_EQ(vit_jpg.get_double("bpmConfidence", -1.0), 0.0);

    // Raw uncompressed V4L2 frame MUST succeed and produce valid CIELAB + schema-valid metrics!
    FramePacket raw_pkt = make_synthetic_face_packet(210, 165, 145, false, 1033.0);
    EXPECT_TRUE(BiometricsTelemetryNode::extract_region_measurements(raw_pkt, 0.0f, regions, flags));
    EXPECT_EQ(regions.size(), kFaceRegionCount);
    EXPECT_GT(regions[0].pixel_count, 0);
    EXPECT_GT(regions[0].confidence, 0.5f);

    Json vit_raw = bio.process_frame_packet(raw_pkt);
    ASSERT_TRUE(vit_raw.at_or_null("metrics").is_array());
    ASSERT_GE(vit_raw.at_or_null("metrics").as_array().size(), 5u);
    for (const auto& m : vit_raw.at_or_null("metrics").as_array()) {
        std::string err;
        EXPECT_TRUE(validate_metric_envelope(m, &err)) << err;
    }
}

TEST(Phase1P0, FullAuPspiFormulaMatchesPrkachinSolomon) {
    FramePacket pkt = make_synthetic_face_packet(200, 160, 140, false, 2000.0);
    pkt.brow_down_l = 0.5f; pkt.brow_down_r = 0.5f;         // AU04 = 2.8
    pkt.cheek_squint_l = 0.4f; pkt.cheek_squint_r = 0.4f;   // AU06 = 2.2
    pkt.nose_sneer_l = 0.5f; pkt.nose_sneer_r = 0.5f;       // AU09 = 2.9
    pkt.eye_blink_l = 1.0f; pkt.eye_blink_r = 1.0f;         // AU43 = 1.0

    auto aus = BiometricsTelemetryNode::compute_aus_from_packet(pkt);
    auto [raw_pspi, norm_pspi] = BiometricsTelemetryNode::compute_pspi_pair(aus);
    // Expected raw = 2.8 + 2.2 + 2.9 + 1.0 = 8.9 -> norm = (8.9 / 16) * 10 = 5.56
    EXPECT_NEAR(raw_pspi, 8.9, 0.05);
    EXPECT_NEAR(norm_pspi, 5.56, 0.05);
}

TEST(Phase1P0, BaselineCalibrationAndSqliteMigrationPreservesLegacyHistory) {
    const std::string tmp_db = "/tmp/neuropain_test_p0_migration.db";
    std::error_code ec;
    std::filesystem::remove(tmp_db, ec);

    // Pre-seed a legacy v0 SQLite database with an existing scan_history & scan_sessions row
    {
        sqlite3* db = nullptr;
        ASSERT_EQ(sqlite3_open(tmp_db.c_str(), &db), SQLITE_OK);
        const char* legacy_sql = R"SQL(
            CREATE TABLE scan_history (id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, patient_name TEXT NOT NULL, payload_json TEXT NOT NULL);
            CREATE TABLE scan_sessions (id TEXT PRIMARY KEY, patient_name TEXT NOT NULL, timestamp TEXT NOT NULL, pspi_score REAL, bpm REAL, alertness_pct REAL, age_estimate TEXT, payload_json TEXT);
            INSERT INTO scan_history VALUES ('legacy_1', '2026-01-01T00:00:00Z', 'Ali', '{"id":"legacy_1","patientName":"Ali"}');
            INSERT INTO scan_sessions VALUES ('legacy_1', 'Ali', '2026-01-01T00:00:00Z', 1.2, 71.0, 92.0, '24-26', '{"id":"legacy_1"}');
        )SQL";
        ASSERT_EQ(sqlite3_exec(db, legacy_sql, nullptr, nullptr, nullptr), SQLITE_OK);
        sqlite3_close(db);
    }

    ROS2TopicBus bus;
    HistoryDBNode history(bus, tmp_db);
    ASSERT_TRUE(history.init());
    EXPECT_EQ(history.schema_version(), 2);

    // Existing scan history MUST remain 100% intact after migration!
    Json recs = history.list_records(10);
    ASSERT_EQ(recs.at_or_null("records").as_array().size(), 1u);
    EXPECT_EQ(recs.at_or_null("records").as_array()[0].get_string("id", ""), "legacy_1");

    // Run end-to-end anonymous calibration -> SQLite persistence -> reload -> delta reporting
    BiometricsTelemetryNode bio(bus, "/nonexistent");
    bio.set_history_db(&history);
    Json start_req = Json::object();
    start_req["consent"] = true;
    start_req["duration_sec"] = 2.0;
    Json started = bio.start_calibration(start_req);
    ASSERT_TRUE(started.get_bool("ok", false));
    const std::string pid = started.get_string("profile_id", "");
    ASSERT_FALSE(pid.empty());

    // Feed 10 resting raw skin frames (baseline skin RGB = 195, 160, 145)
    for (int i = 0; i < 10; ++i) {
        FramePacket pkt = make_synthetic_face_packet(195, 160, 145, false, 3000.0 + i * 33.3);
        bio.process_frame_packet(pkt);
    }
    Json fin_req = Json::object();
    fin_req["force"] = true;
    Json finished = bio.finish_calibration(fin_req);
    ASSERT_TRUE(finished.get_bool("ok", false));
    EXPECT_EQ(finished.get_string("profile_id", ""), pid);

    // Reload from fresh BiometricsTelemetryNode via profile_id
    BiometricsTelemetryNode bio2(bus, "/nonexistent");
    bio2.set_history_db(&history);
    Json act = bio2.activate_baseline_profile(pid);
    ASSERT_TRUE(act.get_bool("ok", false));

    // Inject redder skin (R + 30 -> positive delta a*!)
    FramePacket red_pkt = make_synthetic_face_packet(225, 155, 140, false, 5000.0);
    Json vit = bio2.process_frame_packet(red_pkt);
    EXPECT_EQ(vit.get_string("baselineProfileId", ""), pid);
    double delta_a = vit.at_or_null("regions").at_or_null("forehead").get_double("deltaAStar", 0.0);
    EXPECT_GT(delta_a, 5.0);

    std::filesystem::remove(tmp_db, ec);
}

TEST(Phase1P0, SharedFrameBufferWriteAndReadTearFree) {
    const std::string shm_name = "/neuropain_unit_test_shm";
    SharedFrameBufferWriter writer;
    ASSERT_TRUE(writer.open(shm_name, true));

    std::vector<uint8_t> pixels(160 * 120 * 3, 0);
    for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = static_cast<uint8_t>((i * 7 + 13) & 0xFF);
    ASSERT_TRUE(writer.publish_rgb24(
        pixels.data(), 160, 120, 4242.5, 30.0f, kShmFlagV4L2Active | kShmFlagAwbLocked, 1u, 110.f, 112.f, 115.f
    ));

    SharedFrameBufferReader reader;
    ASSERT_TRUE(reader.open(shm_name));
    SharedFrameBufferReader::FrameSnapshot snap;
    ASSERT_TRUE(reader.read_latest(snap));
    EXPECT_EQ(snap.width, 160u);
    EXPECT_EQ(snap.height, 120u);
    EXPECT_EQ(snap.pixel_format, 1u);
    EXPECT_DOUBLE_EQ(snap.capture_ts_ms, 4242.5);
    EXPECT_EQ(snap.control_flags, kShmFlagV4L2Active | kShmFlagAwbLocked);
    EXPECT_EQ(snap.rgb, pixels);
}

TEST(Phase1P0, BackgroundDriftDetectorDetectsAeAndWbShift) {
    BackgroundDriftDetector det;
    // Settle baseline at neutral gray (120, 120, 120)
    for (int i = 0; i < 12; ++i) {
        auto st = det.update_from_patch_rgb(120.f, 120.f, 120.f, true);
        EXPECT_FALSE(st.wb_drift);
        EXPECT_FALSE(st.ae_drift);
    }
    // Stable frame -> zero drift
    auto steady = det.update_from_patch_rgb(121.f, 120.f, 119.f, true);
    EXPECT_FALSE(steady.wb_drift);
    EXPECT_FALSE(steady.ae_drift);

    // Exposure jump (+25% brighter gray) -> AE drift flagged, WB steady
    auto ae_jump = det.update_from_patch_rgb(152.f, 152.f, 152.f, true);
    EXPECT_TRUE(ae_jump.ae_drift);
    EXPECT_FALSE(ae_jump.wb_drift);

    // White balance warmth shift (reddish cast) -> WB drift flagged!
    auto wb_jump = det.update_from_patch_rgb(140.f, 115.f, 105.f, true);
    EXPECT_TRUE(wb_jump.wb_drift);
}

TEST(Phase1P0, LowLightGammaClaheLiftBrightensDarkRedFrame) {
    // 1. Bright frame should NOT be modified
    ImageRGB bright;
    bright.width = 64;
    bright.height = 48;
    bright.data.assign(64 * 48 * 3, 150);
    EXPECT_FALSE(CameraNode::apply_low_light_gamma_clahe_lift(bright, 150.0f, 1.35f, 104.0f));
    EXPECT_EQ(bright.data[0], 150);

    // 2. Dark frame with strong red cast should be lifted & de-casted cleanly
    ImageRGB dark;
    dark.width = 64;
    dark.height = 48;
    dark.data.resize(64 * 48 * 3);
    for (int i = 0; i < 64 * 48; ++i) {
        const int jitter = (i % 7) * 2;
        dark.data[i * 3 + 0] = static_cast<uint8_t>(68 + jitter); // dark red cast
        dark.data[i * 3 + 1] = static_cast<uint8_t>(38 + jitter);
        dark.data[i * 3 + 2] = static_cast<uint8_t>(32 + jitter);
    }
    const auto before = evaluate_frame_lighting(dark);
    ASSERT_LT(before.mean_luma, 60.0f);
    const double before_rg = 74.0 / 44.0;

    EXPECT_TRUE(CameraNode::apply_low_light_gamma_clahe_lift(dark, before.mean_luma, 1.35f, 104.0f));
    const auto after = evaluate_frame_lighting(dark);
    EXPECT_GT(after.mean_luma, before.mean_luma + 18.0f);

    double mr = 0.0, mg = 0.0;
    for (int i = 0; i < 64 * 48; ++i) {
        mr += dark.data[i * 3 + 0];
        mg += dark.data[i * 3 + 1];
    }
    const double after_rg = mr / std::max(1.0, mg);
    EXPECT_LT(after_rg, before_rg);
}

TEST(Phase1P0, DataHonestyReturnsNullOnLowSignalOrHighMotion) {
    ROS2TopicBus bus;
    BiometricsTelemetryNode bio(bus, "/nonexistent");

    // 1. Insufficient rPPG buffer (single frame) MUST return null BPM (never fake 72 or 45!)
    FramePacket pkt1 = make_synthetic_face_packet(205, 165, 145, false, 1000.0);
    Json vit1 = bio.process_frame_packet(pkt1);
    EXPECT_TRUE(vit1.at_or_null("bpm").is_null());
    EXPECT_FALSE(vit1.get_bool("bpmSignalOk", true));

    // 2. High head yaw (profile turn) MUST flag high_motion and return null BPM
    FramePacket moving = make_synthetic_face_packet(205, 165, 145, false, 1033.0);
    moving.yaw_hint = 45.0f;
    Json vit_mv = bio.process_frame_packet(moving);
    EXPECT_TRUE(vit_mv.at_or_null("bpm").is_null());
    EXPECT_TRUE(vit_mv.get_bool("headMoving", false));
    bool saw_high_motion = false;
    for (const auto& fl : vit_mv.at_or_null("qualityFlags").as_array()) {
        if (fl.is_string() && fl.as_string() == "high_motion") saw_high_motion = true;
    }
    EXPECT_TRUE(saw_high_motion);

    // 3. Missing age ONNX model MUST NOT return hardcoded [23, 25] fallback
    // Valid minimal 1x1 PNG base64
    const std::string tiny_png =
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    Json age_res = bio.estimate_age_from_base64(tiny_png, Json::array());
    EXPECT_FALSE(age_res.get_bool("ok", true));
    EXPECT_TRUE(age_res.at_or_null("age").is_null());
    EXPECT_TRUE(age_res.at_or_null("ageRange").is_null());
}

} // namespace
} // namespace neuropain
