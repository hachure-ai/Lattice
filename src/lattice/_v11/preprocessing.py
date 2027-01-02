"""Train-only member transforms for the two Lattice 1.1 checkpoints."""

from __future__ import annotations

import numpy as np
import torch

from lattice._sklearn.cache_residency import available_bytes
from lattice._sklearn.lattice_preprocessing.ensemble import LatticeEncoder
from lattice._sklearn.lattice_preprocessing.numerical import LatticeNumericView
from lattice._sklearn.lattice_preprocessing.support_mean import support_mean

from .batching import MEM_LIMIT
from .many_class import NATIVE_CLASSES

MEMBERS = 8
CLASSIFICATION_LIMIT = 500


def _available_workspace(device):
    # The driver reports device-wide free memory, even when the PyTorch
    # allocator has a lower per-process ceiling.
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    total = torch.cuda.get_device_properties(device).total_memory
    limit = int(total * torch.cuda.get_per_process_memory_fraction(device))
    return available_bytes(device, limit=min(limit, MEM_LIMIT))


def _prefer_selected(rows, width, members, free_bytes):
    # Estimate the union before scanning the table or consuming any RNG.
    # Members are correlated, so this is only a cost estimate.
    coverage = 1 - (1 - CLASSIFICATION_LIMIT / width) ** members
    # Include simultaneous float64 views, clipping temporaries and member codes.
    return coverage < 0.9 or rows * width * 192 > free_bytes // 2


def _block_width(rows, free_bytes):
    # Allow ~16 float64 temporaries per cell. Leave room for member outputs,
    # cached contexts and the forward pass even on otherwise idle devices.
    budget = min(1 << 30, free_bytes // 4)
    return max(2, budget // (128 * rows))


def _gather_columns(encoded, columns):
    # np.take processes C-order rows directly, but would first copy the
    # entire table for strided inputs. In that case copy just this block.
    if encoded.flags.c_contiguous:
        return np.take(encoded, columns, axis=1)
    return np.ascontiguousarray(encoded[:, columns])


def _retained(encoded, route):
    """Reproduce LatticeNumericView.fit before allocating any device views."""
    different = np.zeros(encoded.shape[1], dtype=bool)
    observed = different.copy()
    for start in range(0, len(encoded), 512):
        block = encoded[start : start + 512]
        different |= (block != encoded[:1]).any(axis=0)
        observed |= (~np.isnan(block)).any(axis=0)
    keep = different & observed
    return np.concatenate((np.flatnonzero(keep & ~route), np.flatnonzero(keep & route)))


def _cbrt(x):
    return x.sign() * x.abs().pow(1 / 3)


class _View(LatticeNumericView):
    """Use the same retained columns for the original and cube-root views."""

    def __init__(self, device, classification):
        super().__init__(
            "none", device, 4.0 if classification else None, tensor_output=True
        )

    def __getstate__(self):
        # Keep all members and fitted views on the same device when pickled.
        return vars(self).copy()


class Ensemble:
    def __init__(self, classification, categorical_indices, seed, device, *, diversify=False):
        self.classification = classification
        self.device = device
        self.seed = seed
        self.diversify = diversify
        self.encoder = LatticeEncoder(
            categorical_indices=categorical_indices,
            onehot_width=0,
            max_onehot_card=0,
            count_card=50 if classification else np.inf,
            max_missing_indicators=0,
        )

    def _codes(self, x, generator):
        # Include dropped categorical columns in the RNG order used during evaluation.
        columns = np.flatnonzero(self.encoder.category_route_)
        levels = {j: int(x[:, j].max()) + 1 for j in columns}
        latin = {}
        if self.classification:
            for _ in range(MEMBERS):
                for j, n in levels.items():
                    if n >= 2:
                        latin.setdefault(j, []).append(
                            torch.randperm(n, device=self.device, generator=generator)
                        )
        rng = np.random.default_rng(self.seed + 291)
        tables, raw, dest, shifts = [], [], [], []
        offset = 0
        for col, n in levels.items():
            if col not in self.positions or n < (1 if self.classification else 3):
                continue
            permutations = (
                torch.stack(latin[col]).cpu().numpy()
                if col in latin
                else np.stack([rng.permutation(n) for _ in range(MEMBERS)])
            )
            table = np.column_stack((np.full(MEMBERS, -1.0), permutations))
            seen = table[:, x[:, col].astype(np.int64) + 1]
            if self.classification:
                lo, hi = seen.min(1, keepdims=True), seen.max(1, keepdims=True)
                table = 2 * (table - lo) / np.maximum(1.0, hi - lo) - 1
            else:
                table = (table - seen.mean(1, keepdims=True)) / (
                    seen.std(1, keepdims=True) + 1.0e-6
                )
            raw.append(col)
            dest.append(self.positions[col])
            shifts.append(offset + 1)
            tables.append(table)
            offset += n + 1
        self.lookup = None
        if tables:
            self.lookup = tuple(
                torch.as_tensor(v, device=self.device)
                for v in (raw, dest, shifts, np.concatenate(tables, axis=1))
            )

    def _paired_features(self, numeric, limit):
        # Pair members with the same numeric view and missing-value policy.
        rng = np.random.default_rng(self.seed)
        first = np.array([0, 1, 4, 5])
        width = len(numeric)
        base = rng.permutation(width)
        cols = np.empty((MEMBERS, width), dtype=np.int64)
        cols[first] = rng.permuted(np.tile(base, (len(first), 1)), axis=1)
        cols[first + 2] = cols[first, ::-1]
        signs = np.ones((MEMBERS, width))
        direction = rng.choice([-1.0, 1.0], size=(len(first), int(numeric.sum())))
        signs[np.ix_(first, numeric)] = direction
        signs[np.ix_(first + 2, numeric)] = -direction
        return cols[:, :limit], signs

    def _class_permutations(self, k):
        if k > NATIVE_CLASSES:
            # Independent stream for the assignments to hierarchical groups.
            rng = np.random.default_rng([self.seed, 748831])
            return np.stack([rng.permutation(k) for _ in range(MEMBERS)])
        # A randomized Latin square balances the output slots for each class.
        rng = np.random.default_rng(self.seed)
        rows = []
        while len(rows) < MEMBERS:
            a, b, c = (rng.permutation(k) for _ in range(3))
            rows.extend(c[(a[None, :] + b[:, None]) % k])
        return np.stack(rows[:MEMBERS])

    def _random_features(self, features, numeric, generator, limit):
        device = generator.device
        width = len(numeric)
        signs = np.ones((MEMBERS, width))
        for i in range(MEMBERS):
            signs[i, numeric] = (
                torch.empty((1, int(numeric.sum())), device=device, dtype=torch.float64)
                .bernoulli_(0.5, generator=generator)
                .mul_(-2)
                .add_(1)
                .cpu()
                .numpy()[0]
            )
        self._codes(features, generator)
        base = torch.randperm(width, generator=generator, device=device)
        rows = torch.randperm(width, generator=generator, device=device)
        cols = torch.stack([base[(i - rows) % width][:limit] for i in range(MEMBERS)])
        return cols.cpu().numpy(), signs

    def _plan(self, features, y, mask, numeric):
        device = self.device if self.classification else torch.device("cpu")
        generator = torch.Generator(device=device).manual_seed(self.seed)

        k = len(np.unique(y)) if self.classification else 0
        limit = CLASSIFICATION_LIMIT if self.classification else 1000
        if self.diversify and k <= NATIVE_CLASSES:
            self._codes(features, generator)
            cols, signs = self._paired_features(numeric, limit)
        else:
            cols, signs = self._random_features(features, numeric, generator, limit)
        self.indices = torch.as_tensor(cols, device=self.device)
        self.signs = torch.as_tensor(signs, device=self.device).gather(1, self.indices)
        self.mask = torch.as_tensor(mask[cols], dtype=torch.bool, device=self.device)
        if self.classification:
            if self.diversify:
                self.labels = torch.as_tensor(self._class_permutations(k), device=device)
            else:
                offsets = torch.cat([
                    torch.randperm(k, generator=generator, device=device)
                    for _ in range((MEMBERS + k - 1) // k)
                ])[:MEMBERS]
                self.labels = (torch.arange(k, device=device) - offsets[:, None]) % k
            return self.labels[:, torch.as_tensor(y, dtype=torch.long, device=device)]
        signs = (
            torch.empty(MEMBERS).bernoulli_(0.5, generator=generator).mul_(-2).add_(1)
        )
        self.labels = signs.to(self.device)
        return torch.as_tensor(
            signs.numpy()[:, None] * y, device=self.device, dtype=torch.float32
        )

    def _members(self, encoded, y, kept, n_estimators):
        route = self.encoder.category_route_
        self.positions = {col: i for i, col in enumerate(kept)}
        mask = route[kept] if len(kept) else np.array([False])
        targets = self._plan(
            encoded, y, mask, ~mask if len(kept) else np.array([False])
        )
        # Draw the full plan so every RNG stream matches the eight-member recipe.
        # Restrict the plan before materializing feature tensors or building KV.
        if n_estimators < MEMBERS:
            for name in ("indices", "signs", "mask", "labels"):
                setattr(self, name, getattr(self, name)[:n_estimators])
            if self.lookup is not None:
                *meta, table = self.lookup
                self.lookup = (*meta, table[:n_estimators])
            targets = targets[:n_estimators]
        return targets

    def _use_wide(self, rows, members):
        return (
            self.classification
            and self.device.type == "cuda"
            and len(self.encoder.category_route_) > CLASSIFICATION_LIMIT
            and _prefer_selected(
                rows, len(self.encoder.category_route_), members,
                _available_workspace(self.device),
            )
        )

    def encode(self, X):
        # Dense numeric arrays already have the fitted column order. Cast only
        # selected blocks, including when predicting a large query in chunks.
        if (
            getattr(self, "wide_blocks", None) is not None
            and self.encoder.ordinal_ is None
            and type(X) is np.ndarray
            and X.dtype in (np.float32, np.float64)
            and X.ndim == 2
            and min(X.strides) >= 0
            and X.shape[1] == self.encoder.n_features_in_
        ):
            return X
        return self.encoder.transform(X)

    def fit_transform(self, X, y, *, n_estimators=MEMBERS):
        self.encoder.fit(X)
        route = self.encoder.category_route_
        wide = len(X) > 1 and self._use_wide(len(X), n_estimators)
        self.wide_blocks = [] if wide else None
        encoded = self.encode(X)
        if wide:
            kept = _retained(encoded, route)
            # Even when every retained column fits in a member, the original
            # table may contain thousands of constant or all-missing columns.
            targets = self._members(encoded, y, kept, n_estimators)
            self._wide_plan(kept, len(X))
            return self._wide_transform(encoded, fit=True), targets

        self.wide_blocks = None
        x = torch.as_tensor(encoded, device=self.device, dtype=torch.float64)
        self.views = [
            _View(self.device, self.classification).fit(block)
            for block in (x[:, ~route], _cbrt(x[:, ~route]), x[:, route])
        ]
        kept = np.concatenate(
            [
                np.flatnonzero(~route)[self.views[0].keep_],
                np.flatnonzero(route)[self.views[2].keep_],
            ]
        )
        targets = self._members(encoded, y, kept, n_estimators)
        blocks = [v.X_transformed_ for v in self.views]
        for view in self.views:
            del view.X_transformed_
        return self._assemble(x, blocks, fit=True), targets

    def _wide_plan(self, kept, rows):
        """Map selected numeric columns to member slots, separately for each view."""
        self.views, self.fill = [], []
        if not len(kept):
            # _plan uses one synthetic feature when no training column survives.
            return
        cols = self.indices.cpu().numpy()
        categorical = self.mask.cpu().numpy()
        free = _available_workspace(self.device) if self.device.type == "cuda" else 1 << 32
        width = _block_width(rows, free)
        for parity in (0, 1):
            used = np.unique(cols[parity::2][~categorical[parity::2]])
            for start in range(0, len(used), width):
                block = used[start : start + width]
                slots = []
                for member in range(parity, len(cols), 2):
                    dest = np.flatnonzero(np.isin(cols[member], block))
                    if len(dest):
                        source = np.searchsorted(block, cols[member, dest])
                        slots.append((member, source, dest))
                self.wide_blocks.append((parity, kept[block], slots))

        # Every retained ordinal column is replaced by its member-specific code
        # in _assemble. Count features stay on the numeric route above.
        self.wide_codes = []
        used = np.unique(cols[categorical])
        self.code_columns = kept[used]
        if len(used):
            positions = self.lookup[1].cpu().numpy()
            for member, mask in enumerate(categorical):
                dest = np.flatnonzero(mask)
                if len(dest):
                    source = np.searchsorted(positions, cols[member, dest])
                    gather = np.searchsorted(used, cols[member, dest])
                    self.wide_codes.append((member, gather, source, dest))

    def _wide_transform(self, encoded, *, fit):
        out = torch.empty(
            (len(self.indices), len(encoded), self.indices.size(1)),
            dtype=torch.float32,
            device=self.device,
        )
        if not self.positions:
            return out.zero_()
        for i, (cube, columns, slots) in enumerate(self.wide_blocks):
            x = torch.as_tensor(
                _gather_columns(encoded, columns),
                device=self.device,
                dtype=torch.float64,
            )
            if cube:
                x = _cbrt(x)
            if fit:
                view = _View(self.device, True).fit(x)
                if not view.keep_.all():
                    raise ValueError("A selected feature became constant after transformation")
                values = view.X_transformed_
                del view.X_transformed_
                self.views.append(view)
                self.fill.append(support_mean(values, use_cpu=False))
            else:
                values = self.views[i].transform(x)
            filled = torch.where(values.isfinite(), values, self.fill[i])
            for member, source, dest in slots:
                block = values if member < 4 else filled
                selected = block[:, source] * self.signs[member, dest]
                out[member, :, dest] = selected.float()

        if self.wide_codes:
            # Transfer each selected ordinal column once, then gather on device.
            _, _, shifts, table = self.lookup
            codes = torch.as_tensor(
                _gather_columns(encoded, self.code_columns),
                device=self.device,
                dtype=torch.long,
            )
            for member, gather, source, dest in self.wide_codes:
                indices = codes[:, gather] + shifts[source]
                out[member, :, dest] = table[member, indices].float()
        return out

    def transform(self, encoded):
        if getattr(self, "wide_blocks", None) is not None:
            return self._wide_transform(encoded, fit=False)
        x = torch.as_tensor(encoded, device=self.device, dtype=torch.float64)
        route = self.encoder.category_route_
        blocks = [
            v.transform(block)
            for v, block in zip(
                self.views, (x[:, ~route], _cbrt(x[:, ~route]), x[:, route])
            )
        ]
        return self._assemble(x, blocks, fit=False)

    def _assemble(self, x, blocks, *, fit):
        members = self.indices.size(0)
        values = [torch.cat((v, blocks[2]), dim=1) for v in blocks[:2]]
        if not self.positions:
            values = [x.new_zeros((len(x), 1))] * 2
        if fit:
            self.fill = [support_mean(v, use_cpu=False) for v in values]
        filled = [
            torch.where(v.isfinite(), v, mean) for v, mean in zip(values, self.fill)
        ]
        if self.lookup is not None:
            raw, dest, shifts, table = self.lookup
            idx = x.index_select(1, raw).long() + shifts
            codes = table.index_select(1, idx.flatten()).view(members, len(x), -1)
        out = x.new_empty((members, len(x), self.indices.size(1)), dtype=torch.float32)
        for i in range(members):
            block = (values if self.classification and i < 4 else filled)[i % 2]
            if self.lookup is not None:
                block = block.index_copy(1, dest, codes[i])
            torch.mul(block.index_select(1, self.indices[i]), self.signs[i], out=out[i])
        return out

    def to(self, device):
        self.device = device
        for v in self.views:
            v.to(device)
        for name in ("indices", "mask", "labels", "signs"):
            setattr(self, name, getattr(self, name).to(device))
        self.fill = [t.to(device) for t in self.fill]
        if self.lookup is not None:
            self.lookup = tuple(t.to(device) for t in self.lookup)
