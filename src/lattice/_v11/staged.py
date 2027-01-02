"""Host-backed execution for tall TabBioMed regressions without a KV cache."""

import math
import os

import torch

from .many_class import embed_targets

_RESIDENT_BYTES = 8 * 2**30
_MAX_KERNEL_BYTES = 2560 * 2**20


def needs_staging(rows, columns, tokens, channels):
    """Trigger on the size of the full BF16 cell tensor for a single member."""
    return rows * (columns + tokens) * channels * 2 > 16 * 2**30


def staged_forward(self, x, y, categorical_mask):
    """Move BF16 activations, keeping every row and column on its attention axis."""
    dev = x.device
    dtype = torch.get_autocast_dtype("cuda")
    _, n, p = x.shape
    k = y.shape[-1]
    h = self.channels
    t = self.readout_token.shape[0]
    width = p + t
    # Preserve the uncapped kernel shapes even under an allocator limit.
    # No process-wide environment or allocator settings are changed.
    total = torch.cuda.get_device_properties(dev).total_memory
    budget = min(
        int(total * float(os.getenv("SDM_CHUNK_MEMORY_FRACTION", "0.05"))), _MAX_KERNEL_BYTES
    )

    def limit(block, q, c):
        return max(1, budget // block.peak_bytes_per_example(2, q, c))

    col = self.col_blocks[0]
    u = col.inducing_points.size(0)
    inducing = limit(col.inducing_block, u, k)
    output = limit(col.output_block, n, u)
    stride = math.lcm(inducing, output)
    stripe = stride * max(1, 48 // stride)
    step = limit(self.row_blocks[0], width, width)
    resident = step * max(1, _RESIDENT_BYTES // (step * width * h * 2))
    # A common multiple preserves both attention block boundaries. Bound
    # unusually large stripes to avoid a second table-sized allocation.
    stripe = min(stripe, max(1, (3 * 2**30) // (n * h * 2)))
    # Keep the readout in GPU memory at all times. The host shards are
    # contiguous along columns within each row, and copied in both directions.
    # Keep buffers local to the call so they cannot leak into fitted snapshots.
    host = [
        torch.empty(
            (1, n - resident, min(stripe, p - j), h), dtype=dtype, pin_memory=True
        )
        for j in range(0, p, stripe)
    ]
    torch.cuda.empty_cache()
    head = torch.empty((1, resident, width, h), device=dev, dtype=dtype)
    tail = torch.empty((1, n - resident, t, h), device=dev, dtype=dtype)

    def store(a, b, buf):
        if b <= resident:
            head[:, a:b].copy_(buf)
            return
        if a < resident:
            head[:, a:].copy_(buf[:, : resident - a])
            buf = buf[:, resident - a :]
            a = resident
        sl = slice(a - resident, b - resident)
        tail[:, sl].copy_(buf[:, :, :t])
        for j, dst in enumerate(host):
            lo = t + j * stripe
            dst[:, sl].copy_(
                buf[:, :, lo : lo + dst.size(2)].contiguous(), non_blocking=True
            )

    def load(a, b):
        if b <= resident:
            return head[:, a:b]
        whole = head.new_empty((1, b - a, width, h))
        buf = whole
        if a < resident:
            whole[:, : resident - a].copy_(head[:, a:])
            buf = whole[:, resident - a :]
            a = resident
        sl = slice(a - resident, b - resident)
        buf[:, :, :t].copy_(tail[:, sl])
        for j, src in enumerate(host):
            lo = t + j * stripe
            buf[:, :, lo : lo + src.size(2)].copy_(
                src[:, sl].to(dev, non_blocking=True)
            )
        return whole

    def spans(block):
        for a in range(0, n, block):
            yield a, min(a + block, n)

    def embed():
        cell = self.cell_embedding
        v, missing = cell._impute(x, k, None)
        ranks = cell._ecdf_rank(v, k, k, None) if cell.ecdf_lin is not None else None
        v, mask, missing, ranks = cell._group(v, categorical_mask, missing, ranks, None)
        projection = cell._projection(mask, dtype)
        fixed = sum(z.numel() * z.element_size() for z in projection)
        elements = cell.group_size * cell.num_lin.in_features + 2 * h
        block = max(1, (budget - fixed) // (elements * 2 * p))
        labels = embed_targets(self, y)
        for a, b in spans(block):
            buf = head.new_empty((1, b - a, width, h))
            buf[:, :, :t] = self.readout_token.to(dtype)
            cell._embed(
                v[:, a:b],
                missing[:, a:b],
                None if ranks is None else ranks[:, a:b],
                projection,
                buf[:, :, t:],
            )
            if a < k:
                buf[:, : min(k, b) - a, t:] += (
                    labels[:, a : min(k, b)].unsqueeze(-2).to(dtype)
                )
            store(a, b, buf)
            del buf

    embed()
    torch.cuda.empty_cache()
    for i, (column, row) in enumerate(zip(self.col_blocks, self.row_blocks)):
        for j, src in enumerate(host):
            lo = t + j * stripe
            top = head[:, :, lo : lo + src.size(2)]
            buf = head.new_empty((1, n, src.size(2), h))
            buf[:, :resident].copy_(top)
            buf[:, resident:].copy_(src, non_blocking=True)
            features = buf.transpose(-2, -3)
            summary = column.inducing_block(
                column.inducing_points, features[..., :k, :], batch_size_limit=inducing
            )
            column.output_block(
                features, summary, batch_size_limit=output, out=features
            )
            del summary
            top.copy_(buf[:, :resident])
            src.copy_(buf[:, resident:], non_blocking=True)
            del features, buf, top
        last = i + 1 == len(self.row_blocks)
        if last:
            out = head.new_empty((1, n, t, h))
        per = limit(row, t if last else width, width)
        for a, b in spans(per * max(1, 5000 // per)):
            buf = load(a, b)
            q = buf[:, :, :t] if last else buf
            row(q, buf, batch_size_limit=per, out=q)
            if last:
                out[:, a:b].copy_(q)
            elif b > resident:
                store(a, b, buf)
            del buf, q
    return self.norm(out).flatten(-2)
