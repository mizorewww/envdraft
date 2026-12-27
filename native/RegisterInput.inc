// For each half of a 64-input span, lanes with fm=2a+e, fn=2c load
// four consecutive values of row 2c+e. XOR 2 exchanges e within a pair.
// Shared memory, a precomputed Table16 and separate sums are not needed.
inline vec<bfloat, 8> env_register_input(device const bfloat *x,
                                        uint width, uint fm, uint fn, uint q,
                                        thread float &first, thread float2 &sum) {
  const uint e = fm & 1u, a = fm >> 1;
  vec<bfloat, 8> bq;
  float parts[2];
#pragma unroll
  for (uint h = 0; h < 2; ++h) {
    const auto row = x + ulong(fn + e) * width + 32 * q + 16 * h + 4 * a;
    const bfloat4 v = *reinterpret_cast<device const bfloat4 *>(row);
    float s = (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
    s += simd_shuffle_xor(s, 4u);
    s += simd_shuffle_xor(s, 16u);
    parts[h] = s;
    const uint2 pair = as_type<uint2>(v);
    const bfloat4 peer = as_type<bfloat4>(uint2(simd_shuffle_xor(pair.x, 2u),
                                               simd_shuffle_xor(pair.y, 2u)));
    const bfloat4 even = e ? peer : v, odd = e ? v : peer;
    bq[4 * h] = even[e];
    bq[4 * h + 1] = odd[e];
    bq[4 * h + 2] = even[2 + e];
    bq[4 * h + 3] = odd[2 + e];
  }
  const float current = parts[0] + parts[1];
  if (!q) {
    first = current;
  } else {
    const float own = current + first;
    const float peer = simd_shuffle_xor(own, 2u);
    sum = e ? float2(peer, own) : float2(own, peer);
  }
  return bq;
}
