// main.cpp — xpu-cli-runner entry point.
//
// Standalone CLI / end-to-end runner for xuan-XPU pipeline. Parses argv, runs
// the full generation pipeline (tokenizer → TE → preprocess/conditioning →
// sampler → DiT → VAE → mux), reports timings/VRAM/errors.
//
// Host C++20, compiles with g++ -std=c++20; no GPU/DPC++ needed for host build.
// Original code, Apache-2.0.
//
// NOT compiled here (no compiler / B70 in this environment).
#include "cli_runner.hpp"

int main(int argc, char** argv) {
    return CLIRunner::run_cli_main(argc, argv);
}
