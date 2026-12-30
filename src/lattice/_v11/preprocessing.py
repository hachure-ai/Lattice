"""Train-only member transforms for the two Lattice 1.1 checkpoints."""

from __future__ import annotations

import numpy as np
import torch

from lattice._sklearn.lattice_preprocessing.ensemble import LatticeEncoder
from lattice._sklearn.lattice_preprocessing.numerical import LatticeNumericView
from lattice._sklearn.lattice_preprocessing.support_mean import support_mean

from .many_class import NATIVE_CLASSES

MEMBERS = 8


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
        limit = 500 if self.classification else 1000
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

    def fit_transform(self, X, y, *, n_estimators=MEMBERS):
        encoded = self.encoder.fit_transform(X)
        x = torch.as_tensor(encoded, device=self.device, dtype=torch.float64)
        route = self.encoder.category_route_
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
        blocks = [v.X_transformed_ for v in self.views]
        for view in self.views:
            del view.X_transformed_
        return self._assemble(x, blocks, fit=True), targets

    def transform(self, encoded):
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
