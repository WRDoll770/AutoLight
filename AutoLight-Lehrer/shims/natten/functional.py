"""natten1dqkrpb / natten1dav / natten2dqkrpb / natten2dav in plain PyTorch (CPU/MPS, any OS).

Window and relative-position-bias indexing follow NATTEN's reference kernels
(get_window_start / get_pb_start): windows are shifted, not cut, at the borders.
"""
import functools

import torch


def _window_start(i, length, k, nh, d):
    if d <= 1:
        return max(i - nh, 0) + (i + nh >= length) * (length - i - nh - 1)
    ni = i - nh * d
    if ni < 0:
        return i % d
    if i + nh * d >= length:
        imodd = i % d
        a = (length // d) * d
        b = length - a
        if imodd < b:
            return length - b + imodd - 2 * nh * d
        return a + imodd - k * d
    return ni


def _pb_start(i, length, k, nh, d):
    if d <= 1:
        return nh + (i < nh) * (nh - i) + (i + nh >= length) * (length - i - 1 - nh)
    if i - nh * d < 0:
        return k - 1 - (i // d)
    if i + nh * d >= length:
        return (length - i - 1) // d
    return nh


@functools.lru_cache(maxsize=256)
def _indices(length, k, d, device):
    if length < k * d:
        raise ValueError(f"sequence of {length} too short for kernel {k} with dilation {d}")
    nh = k // 2
    idx, pb = [], []
    for i in range(length):
        s, p = _window_start(i, length, k, nh, d), _pb_start(i, length, k, nh, d)
        idx.append([s + j * d for j in range(k)])
        pb.append([p + j for j in range(k)])
    return torch.tensor(idx, device=device), torch.tensor(pb, device=device)


def natten1dqkrpb(query, key, rpb, kernel_size, dilation):
    # query/key: [B, H, L, D]; rpb: [H, 2k-1] -> [B, H, L, k]
    L = query.shape[2]
    idx, pb = _indices(L, kernel_size, dilation, query.device)
    keys = key[:, :, idx, :]  # [B, H, L, k, D]
    attn = torch.einsum("bhld,bhlkd->bhlk", query, keys)
    if rpb is not None:
        attn = attn + rpb[:, pb].unsqueeze(0)
    return attn


def natten1dav(attn, value, kernel_size, dilation):
    L = value.shape[2]
    idx, _ = _indices(L, kernel_size, dilation, value.device)
    return torch.einsum("bhlk,bhlkd->bhld", attn, value[:, :, idx, :])


def _gather2d(t, ix, iy):
    # t: [B, H, X, Y, D] -> [B, H, X, Y, kx, ky, D]
    g = t[:, :, ix[:, :, None, None], iy[None, None, :, :], :]  # [B, H, X, kx, Y, ky, D]
    return g.permute(0, 1, 2, 4, 3, 5, 6)


def natten2dqkrpb(query, key, rpb, kernel_size, dilation):
    B, H, X, Y, D = query.shape
    k = kernel_size
    ix, px = _indices(X, k, dilation, query.device)
    iy, py = _indices(Y, k, dilation, query.device)
    attn = torch.einsum("bhxyd,bhxyijd->bhxyij", query, _gather2d(key, ix, iy))
    if rpb is not None:
        bias = rpb[:, px[:, :, None, None], py[None, None, :, :]]  # [H, X, kx, Y, ky]
        attn = attn + bias.permute(0, 1, 3, 2, 4).unsqueeze(0)
    return attn.reshape(B, H, X, Y, k * k)


def natten2dav(attn, value, kernel_size, dilation):
    B, H, X, Y, D = value.shape
    k = kernel_size
    ix, _ = _indices(X, k, dilation, value.device)
    iy, _ = _indices(Y, k, dilation, value.device)
    a = attn.reshape(B, H, X, Y, k, k)
    return torch.einsum("bhxyij,bhxyijd->bhxyd", a, _gather2d(value, ix, iy))
