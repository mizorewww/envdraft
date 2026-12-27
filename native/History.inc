  // The archive is scoped to this engine. Draft, verify and look-ahead
  // submissions share one ordered queue. Persistent lane state remains real.
  envdraft::History history;
  MetalBuffer historyRows, historySelection, historyScratch;
  std::vector<ops::LaneTable> virtualRings;
  bool historyReady = false;

  void saveDraftHistory(CommandGraph &graph, std::span<Request *const> entries,
                        std::span<const uint64_t> positions) {
    historyReady = false;
    if (!envdraft::useHistory() || entries.size()!=1 || positions[0]+16>envdraft::History::limit ||
        geometry.draft.layers!=5 || geometry.target.vocabularySize!=248320 ||
        draftModel.blockRows(1)!=8 || verifyBudget || forcedStep) return;
    auto &entry=*entries[0];
    if (entry.tokens.size()!=positions[0] || entry.router.mode!=envdraft::Router::ToolWide ||
        entry.router.capture || entry.constraint!=ConstraintMode::None || samplingPolicy(entry).samples() ||
        entry.replayingGeneration || !entry.promptComplete) return;
    const auto &layers=states.draft(entry.stateLane);
    constexpr size_t words=2048*256, bytes=words*2;
    for (uint32_t i=0;i<5;++i)
      if (layers[i].keys.sizeBytes()!=bytes || layers[i].values.sizeBytes()!=bytes) return;
    if (!historyRows) {
      historyRows=backend.allocateBuffer(envdraft::History::limit*envdraft::History::rowBytes,
                                         BufferStorage::Private,"draft history archive");
      historySelection=backend.allocateBuffer((envdraft::HistoryParams::maxBlocks+2)*sizeof(uint32_t),
                                             BufferStorage::Private,"draft history selection");
      historyScratch=backend.allocateBuffer(10*bytes,BufferStorage::Private,"draft history scratch");
      for (uint32_t i=0;i<5;++i) {
        std::array<MetalBuffer,1> keys{backend.view(historyScratch,(2*i)*bytes,bytes)};
        std::array<MetalBuffer,1> values{backend.view(historyScratch,(2*i+1)*bytes,bytes)};
        virtualRings.push_back(ops::laneTable({keys,values}));
      }
    }
    const uint32_t first=history.prepare(entry.tokens,entry.id,entry.restoredTokens,!entry.historySeen);
    entry.historySeen=true;
    if (first<history.params.position) {
      graph.add("env_history_store",{historyRows},first,
                {history.params.position-first,10,1},{128,1,1});
      graph.addresses(historyTable(layers));
    }
    historyReady = history.count > history.params.blocks;
  }

  template <class Rings>
  static ops::LaneTable historyTable(const Rings &rings) {
    auto table=std::make_shared<std::vector<MetalBuffer>>();
    table->reserve(10);
    for (uint32_t i=0;i<5;++i) {
      table->push_back(rings[i].keys);
      table->push_back(rings[i].values);
    }
    return table;
  }

  void packDraftHistory(CommandGraph &graph,std::span<Request *const> entries,
                        std::span<const uint64_t> positions,DFlashDecodeBuffers &buffers) {
    if (!historyReady || entries.size()!=1 || !history.pending || history.params.position!=positions[0]) return;
    auto &entry=*entries[0];
    const auto &q=entry.blockTrace;
    if (entry.id!=history.owner || !q.scores || q.position!=positions[0] || !q.cap || q.cap>16 ||
        q.stride <= (q.position+q.cap)/4 || size_t(q.cap)*q.stride>q.scores.sizeBytes()/4) return;
    auto p=history.params;
    p.stride=q.stride;
    p.cap=q.cap;
    const auto retained=decodeArena->batchSlice(DecodeTensor::RetainedRows,1);
    history.replacing=!history.append(history.interval());
    if (history.replacing) {
      graph.add("env_history_select",{q.scores,retained,historySelection},p,{1,1,1},{256,1,1});
      graph.add("env_history_pack",{historyRows,historySelection,historyScratch},{128,2,10},{128,1,1});
      ++entry.historyPacked;
    } else {
      graph.add("env_history_append",{retained,historyScratch},p.position,{16,10,1},{128,1,1});
      ++entry.historyAppended;
    }
    graph.addresses(historyTable(states.draft(entry.stateLane)));
    buffers.rings=virtualRings;
    history.scheduled=true;
  }
