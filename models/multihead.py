# file: models/multihead.py
"""
Centralised model with one classification head per subject.

The capacity-matched centralised counterpart of personalised FL (FedPer): one trunk
trained on the pooled data of all subjects, and one linear head per subject, as many
parameters as FedPer in total.  Everything else is the centralised protocol unchanged:
same split, same mixed batches, same optimiser, schedule and stopping rule.

Each trial carries the index of its subject.  SubjectLoader sets these indices on the
head just before the batch reaches the model, so the training and evaluation loops are
the centralised ones, untouched.

    MultiHead.from_linear(model.classifier, n_subjects)   replaces the head
    SubjectTagged(dataset, subject_index)                 adds the index to each trial
    SubjectLoader(loader, head)                           sets it on the head per batch
"""
from __future__ import annotations

import copy
from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class MultiHead(nn.Module):
    """One linear head per subject, each its own nn.Linear.

    A batch is split by subject, so the head of a subject absent from the batch gets no
    gradient and Adam leaves it untouched, as a separate model would.  Every head
    starts from the same initial head, as the clients of FedPer all start from the
    broadcast model.
    """

    def __init__(self, heads: Sequence[nn.Linear]):
        super().__init__()
        self.heads = nn.ModuleList(heads)
        self.subjects = None                    # (batch,) subject indices, set per batch

    @classmethod
    def from_linear(cls, linear: nn.Linear, n_subjects: int) -> "MultiHead":
        return cls([copy.deepcopy(linear) for _ in range(n_subjects)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.subjects is None or len(self.subjects) != x.shape[0]:
            raise RuntimeError("MultiHead: subject indices missing for this batch "
                               "(wrap the DataLoader in SubjectLoader)")
        s = self.subjects.to(x.device)
        out = x.new_empty(x.shape[0], self.heads[0].out_features)
        for k in s.unique().tolist():
            m = s == k
            out[m] = self.heads[k](x[m])
        return out

    @torch.no_grad()
    def renorm_(self, maxnorm: float) -> None:
        """Row-wise max-norm of every head (EEGNet's constraint on its dense layer)."""
        for h in self.heads:
            h.weight.data = torch.renorm(h.weight.data, p=2, dim=0, maxnorm=maxnorm)


def eegnet_constraints(model: nn.Module):
    """EEGNet.apply_constraints with a MultiHead: the same max-norms, per head."""
    def apply():
        with torch.no_grad():
            model.conv_spatial.weight.data = torch.renorm(
                model.conv_spatial.weight.data, p=2, dim=0, maxnorm=1.0)
        model.classifier.renorm_(model.norm_rate)
    return apply


class SubjectTagged(Dataset):
    """`dataset` whose items are (x, y, subject index)."""

    def __init__(self, dataset: Dataset, subject_index: np.ndarray):
        assert len(dataset) == len(subject_index)
        self.dataset = dataset
        self.subject_index = torch.as_tensor(np.asarray(subject_index), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i):
        x, y = self.dataset[i]
        return x, y, self.subject_index[i]


class SubjectLoader:
    """Iterates a DataLoader of SubjectTagged items as (x, y) batches, after setting the
    subject indices of the batch on `head`.  Other attributes go to the DataLoader."""

    def __init__(self, loader: DataLoader, head: MultiHead):
        self.loader, self.head = loader, head

    def __iter__(self):
        for x, y, s in self.loader:
            self.head.subjects = s
            yield x, y

    def __len__(self) -> int:
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)


@torch.no_grad()
def per_subject_accuracy(model: nn.Module, loader: SubjectLoader, device,
                         subjects: Sequence) -> Dict[str, float]:
    """Test accuracy of each subject, keyed by subject ID."""
    model.eval()
    correct = np.zeros(len(subjects))
    total = np.zeros(len(subjects))
    for x, y, s in loader.loader:
        loader.head.subjects = s
        pred = model(x.to(device)).argmax(1).cpu()
        for k in s.unique().tolist():
            m = s == k
            correct[k] += (pred[m] == y[m]).sum().item()
            total[k] += m.sum().item()
    return {str(subjects[k]): float(correct[k] / total[k])
            for k in range(len(subjects)) if total[k] > 0}
