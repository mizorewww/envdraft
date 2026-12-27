      // Every SIMD group loads two rows of 64 adjacent inputs. Four groups
      // share the same transposed span instead of rereading an input table.
      // Direct AF4G64 coefficients leave all 2 KiB of coefs free.
      const bool stage = kEnvStage && affine64 && !Mix;
      threadgroup bfloat *tile = reinterpret_cast<threadgroup bfloat *>(coefs);
      threadgroup float *totals = reinterpret_cast<threadgroup float *>(tile + 640 * L);
      if (stage) {
        static_assert(kCoefs<FmtAF4G64> * sizeof(Coef<FmtAF4G64>) >= 1344);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (L == 2) {
          // Two eight-row tables, padded to 80 fragments each. Lanes 0–15
          // load the lower rows, lanes 16–31 the upper rows. Write the two
          // halves of each bfloat4 in opposite order for the two groups.
          const uint r = lane >> 4, m = lane & 15;
          const uint slot = r * 80 + (m >> 3) * 41 + 10 * (m & 3) + sg;
          const uint offset = slot * 8 + (m & 4);
#pragma unroll
          for (uint i = 0; i < 2; ++i) {
            const uint row = 8 * r + 2 * sg + i;
            const bfloat4 v = reinterpret_cast<device const bfloat4 *>(table)[row * (K / 4) + span * 16 + m];
#pragma unroll
            for (uint part = 0; part < 2; ++part) {
              const uint b = part ^ r;
              tile[offset + 2 * b + i] = v[2 * b];
              tile[offset + 2 * b + i + 40] = v[2 * b + 1];
            }
            float s = (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
            s += simd_shuffle_xor(s, 1u);
            s += simd_shuffle_xor(s, 2u);
            s += simd_shuffle_xor(s, 4u);
            if (!(lane & 7)) totals[16 * r + 8 * (m >> 3) + 2 * sg + i] = s;
          }
        } else {
          const uint2 logical = klogical(2 * lane);
          const uint slot = (logical.x >> 2) * 41 + logical.y * 5 + sg;
          const uint index = slot * 8 + (logical.x & 3) * 2;
#pragma unroll
          for (uint i = 0; i < 2; ++i) {
            uint row = 2 * sg + i;
            bfloat2 v = reinterpret_cast<device const bfloat2 *>(table)[row * (K / 2) + span * 32 + lane];
            tile[index + i] = v.x;
            tile[index + 40 + i] = v.y;
            float value = float(v.x) + float(v.y);
            value += simd_shuffle_xor(value, 1u);
            value += simd_shuffle_xor(value, 2u);
            value += simd_shuffle_xor(value, 4u);
            value += simd_shuffle_xor(value, 8u);
            if (!(lane & 15)) totals[8 * (lane >> 4) + row] = value;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
