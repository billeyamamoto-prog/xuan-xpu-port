set -uo pipefail
R=/tmp/xuan-xpu-p60
cd "$R"
export ASAN_OPTIONS="detect_leaks=0:halt_on_error=1:abort_on_error=0:handle_segv=1:handle_abort=1:print_stacktrace=1"
z0=$(date +%s.%N)
timeout -k 30 --signal=INT 60 ./bin/xpu_p60_minharness_preflight --no-gpu > logs/preflight_nogpu.log 2>&1
rc=$?
z1=$(date +%s.%N)
echo "rc=$rc wall_s=$(echo "$z1 - $z0" | bc)"
echo "--- preflight_nogpu.log ---"
cat logs/preflight_nogpu.log
