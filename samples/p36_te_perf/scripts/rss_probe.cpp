// rss_probe.cpp — minimal standalone RSS probe for mmap of the 27 GB TE file.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static long long rss(const char* field) {
    std::ifstream in("/proc/self/status");
    std::string l;
    while (std::getline(in, l)) {
        if (l.rfind(field, 0) == 0) {
            const size_t c = l.find(':');
            if (c != std::string::npos) return std::atoll(l.c_str() + c + 1);
        }
    }
    return -1;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::printf("start %lld\n", rss("VmRSS"));
    int fd = ::open(argv[1], O_RDONLY);
    if (fd < 0) return 1;
    struct stat st{};
    if (::fstat(fd, &st) != 0) return 1;
    void* m = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ,
                     MAP_PRIVATE | MAP_NORESERVE, fd, 0);
    if (m == MAP_FAILED) { std::printf("mmap failed\n"); return 1; }
    std::printf("after mmap %lld\n", rss("VmRSS"));
    unsigned long long hlen = 0;
    if (::pread(fd, &hlen, 8, 0) != 8) return 1;
    std::string h(static_cast<size_t>(hlen), '\0');
    if (::pread(fd, h.data(), static_cast<size_t>(hlen), 8) != static_cast<ssize_t>(hlen)) return 1;
    std::printf("after header %lld len=%llu\n", rss("VmRSS"), hlen);
    return 0;
}
