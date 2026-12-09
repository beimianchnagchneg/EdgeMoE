// Included inside edge_moe's private namespace, after Runtime configuration helpers.
struct StartupPreloadStats {
    PoolStats pool{};
    IOProfile io{};
};

StartupPreloadStats preload_from_manifest(ExpertCacheV2 & cache, const char * path) {
    const auto start = std::chrono::steady_clock::now();
    std::ifstream file(path);
    if (!file) throw std::runtime_error(std::string("Cannot open EDGE_MOE_PRELOAD_FILE: ") + path);

    std::array<std::vector<int>, NUM_LAYERS> by_layer;
    std::array<std::array<bool, NUM_EXPERTS>, NUM_LAYERS> seen{};
    size_t count = 0;
    std::string line;
    for (size_t line_number = 1; std::getline(file, line); ++line_number) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        std::istringstream stream(line);
        int layer, expert;
        std::string extra;
        if (!(stream >> layer >> expert) || (stream >> extra) ||
            layer < 0 || layer >= NUM_LAYERS || expert < 0 || expert >= NUM_EXPERTS ||
            seen[layer][expert]) {
            throw std::invalid_argument("Invalid or duplicate (layer expert) on preload line " +
                                        std::to_string(line_number));
        }
        seen[layer][expert] = true;
        by_layer[layer].push_back(expert);
        ++count;
    }
    if (file.bad()) throw std::runtime_error("I/O error reading preload manifest");
    size_t speculative_reserve = 0;
    if (cache.prefetch_budget()) {
        const char * reserve = std::getenv("EDGE_MOE_SPEC_SLOTS");
        // This option has already passed the cache initializer's range and syntax checks.
        if (reserve) speculative_reserve = std::strtoull(reserve, nullptr, 10);
    }
    if (!count || count > cache.capacity() - speculative_reserve) {
        throw std::invalid_argument("Preload count must fit ordinary expert slots and be nonzero");
    }

    const auto pool_before = cache.stats();
    const auto io_before = cache.io_profile();
    // Future layers are more recent in the startup LRU. Leases are released
    // after each completed read batch, so demand/LES always retain eviction rights.
    for (int layer = 0; layer < NUM_LAYERS; ++layer) {
        const auto & experts = by_layer[layer];
        for (size_t offset = 0; offset < experts.size(); offset += 8) {
            const auto end = std::min(offset + 8, experts.size());
            std::vector<int> batch(experts.begin() + offset, experts.begin() + end);
            cache.acquire_batch(layer, batch);
        }
    }
    const auto after = cache.stats();
    StartupPreloadStats result;
    result.pool = {after.hits - pool_before.hits, after.misses - pool_before.misses,
                   after.evictions - pool_before.evictions, after.bytes_read - pool_before.bytes_read};
    result.io = cache.io_profile() - io_before;
    if (result.pool.misses != count || result.pool.hits || result.pool.evictions ||
        result.pool.bytes_read != count * EXPERT_BYTES) {
        throw std::runtime_error("Startup preload did not populate the complete manifest");
    }
    const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    std::fprintf(stderr, "[EdgeMoE preload] experts=%zu reads=%llu bytes=%llu wall_ms=%.3f\n",
                 count, static_cast<unsigned long long>(result.pool.misses),
                 static_cast<unsigned long long>(result.pool.bytes_read), elapsed);
    return result;
}
