// sample_schedule_main.cpp — Euler / res_multistep sampler scheduler CLI.
//
// Usage: sample_schedule <steps> <denoise> <shift_v> <shift_a> [dense_steps]
// Prints sigma_v, sigma_a, t_v, t_a per step.
//
// Original code, Apache-2.0.
#include "sampler.hpp"

#include <iostream>
#include <iomanip>

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "usage: sample_schedule <steps> <denoise> <shift_v> <shift_a> [dense_steps]\n";
        return 2;
    }
    xpu_missing::SamplerConfig cfg;
    cfg.steps = std::atoi(argv[1]);
    cfg.denoise = std::atof(argv[2]);
    cfg.shift_v = std::atof(argv[3]);
    cfg.shift_a = std::atof(argv[4]);
    if (argc > 5) cfg.dense_steps = std::atoi(argv[5]);

    xpu_missing::SamplerScheduler sched;
    std::vector<float> sigmas_v, sigmas_a;
    std::vector<xpu_missing::StepTimestepMap> maps;
    std::string err;
    if (!sched.build_schedule(cfg, sigmas_v, sigmas_a, maps, &err)) {
        std::cerr << "build_schedule failed: " << err << "\n";
        return 1;
    }
    std::cout << "step\tsigma_v\tsigma_v_next\tsigma_a\tsigma_a_next\tt_v\tt_a\n";
    for (const auto& m : maps) {
        std::cout << m.step << "\t" << m.sigma_v << "\t" << m.sigma_v_next
                  << "\t" << m.sigma_a << "\t" << m.sigma_a_next << "\t"
                  << m.t_v << "\t" << m.t_a << "\n";
    }
    return 0;
}
