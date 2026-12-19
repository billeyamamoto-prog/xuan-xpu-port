#include "app/h3_cli.hpp"
#include "app/h3_pipeline_runner.hpp"

#include <atomic>
#include <chrono>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace r9700::app;

bool check(bool cond, const char* expr, int line) {
    if (!cond) std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
    return cond;
}
#define EXPECT_TRUE(x) do { if (!check((x), #x, __LINE__)) return false; } while (0)

struct MockTracker {
    std::mutex mu;
    std::vector<std::string> events;
    RenderCliOptions last_opts{};
    std::atomic<int> active_in_stage{0}, peak_in_stage{0};
    int sleep_ms = 0;
    bool fail_stage_b = false, throw_stage_b = false;
    uint64_t stage_b_delta_mib = 4;

    void push(const std::string& ev) { std::lock_guard<std::mutex> lk(mu); events.push_back(ev); }
    void enter() {
        const int cur = ++active_in_stage;
        int prev = peak_in_stage.load();
        while (cur > prev && !peak_in_stage.compare_exchange_weak(prev, cur)) {}
        if (sleep_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
    }
    void leave() { --active_in_stage; }
};

StageBackendCallbacks make_mock_callbacks(MockTracker& tr) {
    StageBackendCallbacks cb;
    cb.require_disk_files_in_job = false;
    cb.run_stage_a_qwen = [&tr](const RenderCliOptions& o, const FullPipelinePlan&,
                                const PipelineStagePlan&, std::string*) {
        tr.enter();
        { std::lock_guard<std::mutex> lk(tr.mu); tr.last_opts = o; }
        tr.push("run:A");
        tr.leave();
        return true;
    };
    cb.run_stage_b_dit = [&tr](const RenderCliOptions&, const FullPipelinePlan&,
                               const PipelineStagePlan&, std::string* err) {
        tr.enter();
        tr.push("run:B");
        tr.leave();
        if (tr.throw_stage_b) throw std::runtime_error("simulated DiT runtime fault");
        if (tr.fail_stage_b) { if (err) *err = "simulated DiT step error"; return false; }
        return true;
    };
    cb.run_stage_c_upscale = [&tr](const RenderCliOptions&, const FullPipelinePlan&,
                                   const PipelineStagePlan&, std::string*) {
        tr.enter(); tr.push("run:C"); tr.leave(); return true;
    };
    cb.run_stage_d_vae_mux = [&tr](const RenderCliOptions&, const FullPipelinePlan&,
                                   const PipelineStagePlan&, std::string*) {
        tr.enter(); tr.push("run:D"); tr.leave(); return true;
    };
    cb.release_stage_vmm = [&tr](const PipelineStagePlan& s, std::string*) {
        tr.push("rel:" + s.stage_id); return true;
    };
    cb.query_vram_delta_mib = [&tr](const PipelineStagePlan& s) -> uint64_t {
        tr.push("delta:" + s.stage_id);
        return (s.stage_id == "B" || s.stage_index == 1) ? tr.stage_b_delta_mib : 2;
    };
    cb.run_serve_loop = [](const ServeCliOptions&, std::string*) { return kExitOk; };
    return cb;
}

bool test_unregistered_defaults_and_symbols() {
    set_active_stage_backends(nullptr);
    EXPECT_TRUE(!has_active_stage_backends());
    RenderCliOptions opts;
    opts.prompt_raw = opts.prompt_text = "aurora over glacier";
    FullPipelinePlan plan;
    std::string err;
    EXPECT_TRUE(build_full_pipeline_plan(opts, false, plan, &err));
    EXPECT_TRUE(execute_full_h3_render(opts, plan, &err) == kExitGpuPipelineDisabled && !err.empty());
    ServeCliOptions sopts;
    EXPECT_TRUE(execute_full_h3_serve(sopts, &err) == kExitGpuPipelineDisabled);
    EXPECT_TRUE(!execute_full_h3_render_job("{\"prompt\":\"hello\"}", "build/out.mp4", &err));
    const char* argv[] = {"h3_cli", "--version"};
    EXPECT_TRUE(run_h3_cli(2, argv) == kExitOk);
    return true;
}

bool test_4stage_and_544p_skip_c() {
    MockTracker tr;
    auto cb = make_mock_callbacks(tr);
    RenderCliOptions opts;
    opts.prompt_raw = opts.prompt_text = "neon rain street";
    opts.resolution = ResolutionMode::Res544pPlus1088p;
    FullPipelinePlan plan_full, plan_544;
    PipelineRunReport rep_full, rep_544;
    std::string err;
    EXPECT_TRUE(build_full_pipeline_plan(opts, false, plan_full, &err));
    EXPECT_TRUE(run_staged_pipeline(opts, plan_full, cb, rep_full, &err) && rep_full.completed);
    const std::vector<std::string> exp_abcd = {"A", "B", "C", "D"};
    EXPECT_TRUE(rep_full.executed_stage_ids == exp_abcd && rep_full.released_stage_ids == exp_abcd);
    EXPECT_TRUE(tr.events.size() == 12 && tr.events[0] == "run:A" && tr.events[3] == "run:B" &&
                tr.events[6] == "run:C" && tr.events[9] == "run:D");

    tr.events.clear();
    opts.resolution = ResolutionMode::Res544p;
    EXPECT_TRUE(build_full_pipeline_plan(opts, false, plan_544, &err));
    EXPECT_TRUE(run_staged_pipeline(opts, plan_544, cb, rep_544, &err) && rep_544.completed);
    const std::vector<std::string> exp_abd = {"A", "B", "D"};
    EXPECT_TRUE(rep_544.executed_stage_ids == exp_abd && rep_544.released_stage_ids == exp_abd);
    EXPECT_TRUE(tr.events.size() == 9 && !rep_544.stage_results[2].enabled && !rep_544.stage_results[2].executed);
    return true;
}

bool test_stage_b_failure_and_vram_delta_38mib() {
    for (int mode = 0; mode < 2; ++mode) {
        MockTracker tr;
        tr.fail_stage_b = (mode == 0);
        tr.throw_stage_b = (mode == 1);
        auto cb = make_mock_callbacks(tr);
        RenderCliOptions opts;
        opts.prompt_raw = opts.prompt_text = "fail midflight";
        FullPipelinePlan plan;
        PipelineRunReport rep;
        std::string err;
        EXPECT_TRUE(build_full_pipeline_plan(opts, false, plan, &err));
        EXPECT_TRUE(!run_staged_pipeline(opts, plan, cb, rep, &err) && !rep.completed);
        const std::vector<std::string> exp_ab = {"A", "B"};
        EXPECT_TRUE(rep.executed_stage_ids == exp_ab && rep.released_stage_ids == exp_ab);
        EXPECT_TRUE(tr.events.size() == 6 && err.find("Stage B") != std::string::npos);
    }

    MockTracker tr_delta;
    tr_delta.stage_b_delta_mib = 38;  // > 32 MiB post-free residual ceiling
    auto cb_delta = make_mock_callbacks(tr_delta);
    RenderCliOptions opts;
    opts.prompt_raw = opts.prompt_text = "delta gate check";
    FullPipelinePlan plan;
    PipelineRunReport rep;
    std::string err;
    EXPECT_TRUE(build_full_pipeline_plan(opts, false, plan, &err));
    EXPECT_TRUE(!run_staged_pipeline(opts, plan, cb_delta, rep, &err) && !rep.completed);
    const std::vector<std::string> exp_ab = {"A", "B"};
    EXPECT_TRUE(rep.max_observed_delta_mib == 38 && rep.executed_stage_ids == exp_ab &&
                rep.released_stage_ids == exp_ab);
    EXPECT_TRUE(err.find("38") != std::string::npos && err.find("32") != std::string::npos);
    return true;
}

bool test_render_job_json_and_int4_rejection_and_serial_mutex() {
    MockTracker tr;
    tr.sleep_ms = 5;
    auto cb = make_mock_callbacks(tr);
    set_active_stage_backends(&cb);
    EXPECT_TRUE(has_active_stage_backends());

    std::string err;
    const std::string ok_json =
        "{\"prompt\":\"waves crashing on cliffs\",\"resolution\":\"544p+1088p\","
        "\"steps\":16,\"seed\":777,\"video_vae_mode\":\"int8_convrot\","
        "\"models_dir\":\"/tmp/lossless_h3_models\"}";
    EXPECT_TRUE(execute_full_h3_render_job(ok_json, "build/job_ok.mp4", &err));
    EXPECT_TRUE(tr.last_opts.steps == 16 && tr.last_opts.seed == 777 &&
                tr.last_opts.video_vae_mode == VideoVaeMode::Int8ConvRot &&
                tr.last_opts.out_path == "build/job_ok.mp4");

    const size_t ev_before = tr.events.size();
    EXPECT_TRUE(!execute_full_h3_render_job(
        "{\"prompt\":\"test\",\"models_dir\":\"/models/qwen3_vl_int4_awq\"}", "build/bad1.mp4", &err));
    EXPECT_TRUE(!execute_full_h3_render_job(
        "{\"prompt\":\"test\",\"dit_path\":\"/models/h3_dit_int4.safetensors\"}", "build/bad2.mp4", &err));
    EXPECT_TRUE(tr.events.size() == ev_before);

    std::atomic<bool> t1_ok{false}, t2_ok{false};
    std::thread t1([&]() { std::string e; t1_ok = execute_full_h3_render_job(ok_json, "build/t1.mp4", &e); });
    std::thread t2([&]() { std::string e; t2_ok = execute_full_h3_render_job(ok_json, "build/t2.mp4", &e); });
    t1.join();
    t2.join();
    EXPECT_TRUE(t1_ok.load() && t2_ok.load() && tr.peak_in_stage.load() == 1);

    set_active_stage_backends(nullptr);
    return true;
}

}  // namespace

int main() {
    const bool ok = test_unregistered_defaults_and_symbols() &&
                    test_4stage_and_544p_skip_c() &&
                    test_stage_b_failure_and_vram_delta_38mib() &&
                    test_render_job_json_and_int4_rejection_and_serial_mutex();
    if (!ok) return 1;
    std::cout << "[PASS] test_pipeline_runner_cpu: all suites passed (strict 4-stage serial CPU runner)\n";
    return 0;
}
