  if (const auto *value = std::getenv("ENVDRAFT_PACK"); value && std::string_view(value) == "1") {
    auto &weights = std::get<Qwen4ExpWeights>(result.target);
    uint64_t bytes = 0;
    unsigned count = 0;
    const auto prepare = [&](ops::Projection &projection) {
      using Segment = ops::QuantizedSegment;
      for (auto &s : projection.packingBlocks().segments) {
        const auto n = s.outputSize, k = s.inputSize;
        const auto size = uint64_t(n) * k / 2;
        if (s.formatId != quant_affine_format_of(4, 64) || s.codes != Segment::Codes::Whole ||
            s.layout != Segment::Layout::Planes || !size || n % 64 || k % 64 ||
            s.plane0.sizeBytes() < size || !s.plane0.contents())
          continue;
        auto packed = backend.allocateBuffer(size, metal::BufferStorage::Shared, "envdraft-sg16");
        envdraft::pack16(packed.contents(), s.plane0.contents(), n, k);
        bytes += packed.allocatedBytes();
        ++count;
        s.sg16 = std::move(packed);
      }
    };
    const auto hyper = [&](Qwen4HyperWeights &h) {
      prepare(h.down);
      prepare(h.up);
    };
    for (auto &layer : weights.layers) {
      hyper(layer.mixerHyper);
      hyper(layer.ffnHyper);
      std::visit([&](auto &m) {
        prepare(m.inputProjection);
        prepare(m.outputProjection);
      }, layer.mixer);
    }
    hyper(weights.finalHyper);
    if (!count) throw std::runtime_error("no AF4G64 planes available for SG16");
    weights.actualAllocatedBytes += bytes;
    std::fprintf(stderr, "envdraft-sg16 %u segments %llu bytes\n", count, (unsigned long long)bytes);
  }
