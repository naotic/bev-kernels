#pragma once

// Each (batch, head, channel) owns its spatial gradient slice. Contributions to
// any pixel are therefore accumulated by one thread in query/level/point order.
template <typename scalar_t, typename acc_t>
__global__ void msda_deterministic_grad_value_kernel(
    const scalar_t* grad_out, int64_t sb, int64_t sq, int64_t sh, int64_t sc,
    const int64_t* shapes, const int64_t* starts, const scalar_t* loc,
    const scalar_t* attn, int batch, int spatial_size, int heads, int channels,
    int levels, int queries, int points, acc_t* grad_value) {
  const int64_t hc = static_cast<int64_t>(heads) * channels;
  const int64_t thread = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (thread >= batch * hc) return;
  const int b = thread / hc;
  const int h = (thread % hc) / channels;
  const int c = thread % channels;
  acc_t* slice = grad_value + b * spatial_size * hc + h * channels + c;

  for (int q = 0; q < queries; ++q) {
    const acc_t top_grad = static_cast<acc_t>(grad_out[b * sb + q * sq + h * sh + c * sc]);
    int64_t sample = ((static_cast<int64_t>(b) * queries + q) * heads + h) * levels * points;
    for (int l = 0; l < levels; ++l) {
      const int height = shapes[2 * l];
      const int width = shapes[2 * l + 1];
      acc_t* level = slice + starts[l] * hc;
      for (int p = 0; p < points; ++p, ++sample) {
        const acc_t x = static_cast<acc_t>(loc[2 * sample]) * width - acc_t(0.5);
        const acc_t y = static_cast<acc_t>(loc[2 * sample + 1]) * height - acc_t(0.5);
        if (!(x > -1 && y > -1 && x < width && y < height)) continue;
        // Match the coordinate rounding in the existing backward helpers.
        const int x0 = static_cast<int>(floor(x));
        const int y0 = static_cast<int>(floor(y));
        const int x1 = x0 + 1, y1 = y0 + 1;
        const acc_t lx = x - x0, ly = y - y0;
        const acc_t hx = acc_t(1) - lx, hy = acc_t(1) - ly;
        const acc_t g = top_grad * static_cast<acc_t>(attn[sample]);
        const int64_t row0 = static_cast<int64_t>(y0) * width;
        const int64_t row1 = row0 + width;
        if (y0 >= 0 && x0 >= 0) level[(row0 + x0) * hc] += hy * hx * g;
        if (y0 >= 0 && x1 < width) level[(row0 + x1) * hc] += hy * lx * g;
        if (y1 < height && x0 >= 0) level[(row1 + x0) * hc] += ly * hx * g;
        if (y1 < height && x1 < width) level[(row1 + x1) * hc] += ly * lx * g;
      }
    }
  }
}

template <typename scalar_t, typename acc_t>
static void launch_deterministic_grad_value(
    musaStream_t stream, const scalar_t* grad_out, int64_t sb, int64_t sq,
    int64_t sh, int64_t sc, const int64_t* shapes, const int64_t* starts,
    const scalar_t* loc, const scalar_t* attn, int batch, int spatial_size,
    int heads, int channels, int levels, int queries, int points, acc_t* grad_value) {
  constexpr int threads = 256;
  const int64_t owners = static_cast<int64_t>(batch) * heads * channels;
  if (owners == 0) return;
  msda_deterministic_grad_value_kernel<<<(owners + threads - 1) / threads, threads, 0, stream>>>(
      grad_out, sb, sq, sh, sc, shapes, starts, loc, attn, batch, spatial_size,
      heads, channels, levels, queries, points, grad_value);
  C10_MUSA_KERNEL_LAUNCH_CHECK();
}
