#include <cuda_runtime_api.h>
#include <cerrno>
#include <cstdio>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <map>
#include <mutex>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

namespace stencil {
namespace {

std::string artifact(std::string sm, std::string recipe) {
    Dl_info info{};
    if (!dladdr(reinterpret_cast<void*>(&artifact), &info)) return {};
    auto archive = std::filesystem::path(info.dli_fname).parent_path() / GYX_BUNDLE;
    char* argv[] = {const_cast<char*>(GYX_PYTHON), const_cast<char*>("-I"), const_cast<char*>("-S"),
                    const_cast<char*>(archive.c_str()), sm.data(), recipe.data(), nullptr};
    int pipefd[2];
    if (pipe2(pipefd, O_CLOEXEC)) return {};
    posix_spawn_file_actions_t actions;
    int error = posix_spawn_file_actions_init(&actions);
    pid_t pid;
    if (!error) {
        error = posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDOUT_FILENO);
        if (!error) error = posix_spawn(&pid, argv[0], &actions, nullptr, argv, environ);
        posix_spawn_file_actions_destroy(&actions);
    }
    close(pipefd[1]);
    std::string path;
    if (!error) {
        char data[1024];
        while (true) {
            ssize_t n = read(pipefd[0], data, sizeof(data));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            path.append(data, n);
        }
        int status;
        while (waitpid(pid, &status, 0) < 0) {
            if (errno == EINTR) continue;
            error = errno;
            break;
        }
        if (!error && (!WIFEXITED(status) || WEXITSTATUS(status))) path.clear();
    }
    close(pipefd[0]);
    if (error || path.empty() || path.back() != '\n') return {};
    path.pop_back();
    return path;
}

struct Image {
    cudaLibrary_t library{};
    cudaKernel_t kernel{};
};
struct Entry {
    std::mutex mutex;
    Image image;
};
} // namespace

cudaError_t resolve_kernel(std::string recipe, cudaKernel_t& kernel) {
    int device, major, minor;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    status = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (status != cudaSuccess) return status;
    status = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    if (status != cudaSuccess) return status;
    auto sm = std::to_string(10 * major + minor);

    static std::mutex mutex;
    static std::map<std::string, Entry> images;
    auto& entry = [&]() -> Entry& {
        std::lock_guard lock(mutex);
        return images[sm + recipe];
    }();
    std::lock_guard lock(entry.mutex);
    auto& image = entry.image;
    if (!image.kernel) {
        auto path = artifact(sm, recipe);
        if (path.empty()) {
            fprintf(stderr, "Cannot generate %s for sm_%s with %s\n", recipe.c_str(), sm.c_str(), GYX_BUNDLE);
            return cudaErrorInvalidKernelImage;
        }
        Image loaded;
        status = cudaLibraryLoadFromFile(&loaded.library, path.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0);
        if (status != cudaSuccess) return status;
        unsigned count;
        status = cudaLibraryGetKernelCount(&count, loaded.library);
        if (status == cudaSuccess && count != 1) status = cudaErrorInvalidKernelImage;
        if (status == cudaSuccess) status = cudaLibraryEnumerateKernels(&loaded.kernel, 1, loaded.library);
        if (status != cudaSuccess) {
            cudaLibraryUnload(loaded.library);
            return status;
        }
        image = loaded;
    }
    kernel = image.kernel;
    return cudaSuccess;
}
} // namespace stencil
