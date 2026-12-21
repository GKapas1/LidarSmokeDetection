"""Bound radius-3 inference memory without changing training or model outputs."""
import torch
from smoke_trainer.models import ContextVoxelPointNet

_original_forward = ContextVoxelPointNet.forward

def bounded_forward(self, features):
    if torch.is_grad_enabled() or self.context_radius_voxels != 3 or not len(features):
        return _original_forward(self, features)
    if features.ndim != 2 or features.shape[1] != 7:
        raise ValueError('context voxel model expects N x 7 features')
    coordinates, inverse = torch.unique(features[:, 4:].long(), dim=0, return_inverse=True)
    embeddings = self.encoder(features[:, :4])
    pooled = embeddings.new_full((len(coordinates), embeddings.shape[1]), -torch.inf)
    pooled = pooled.scatter_reduce(0, inverse[:, None].expand_as(embeddings), embeddings, reduce='amax', include_self=True)
    radius = self.context_radius_voxels
    origin = coordinates.min(dim=0).values - radius
    extent = coordinates.max(dim=0).values - origin + radius + 1
    if float(extent.double().prod()) >= 2**63:
        raise ValueError('voxel grid is too large for integer lookup')
    strides = torch.stack((extent[1] * extent[2], extent[2], extent.new_ones(())))
    keys = ((coordinates - origin) * strides).sum(dim=1)
    sorted_keys, order = keys.sort()
    contexts = []
    for block in coordinates.split(512):
        neighbor_keys = ((block[:, None, :] + self.offsets - origin) * strides).sum(dim=2)
        positions = torch.searchsorted(sorted_keys, neighbor_keys)
        bounded = positions.clamp(max=len(keys) - 1)
        present = (positions < len(keys)) & (sorted_keys[bounded] == neighbor_keys)
        neighbors = pooled[order[bounded]].masked_fill(~present[:, :, None], -torch.inf)
        contexts.append(neighbors.max(dim=1).values)
    return self.classify(embeddings, pooled, torch.cat(contexts, dim=0), inverse)

def install():
    ContextVoxelPointNet.forward = bounded_forward
