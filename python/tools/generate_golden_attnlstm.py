#!/usr/bin/env python3
"""Independent NumPy oracle for the v3 AttnLSTM forward and learning kernels.

Usage: python generate_golden_attnlstm.py [output_path] [--steps {1,2,3,10}]
See write_fixture for the binary contract shared with the multi-step generator.
"""
import argparse
import struct
from pathlib import Path

import numpy as np


# DefaultConfig network dimensions (window length is a fixture parameter).
OBS_N, OBS_DIM, INNER_DIM, ACT_DIM = 16, 8, 8, 2
D_E, H_KV, H_Q = 8, 2, 4
D_H, D_H1, D_H2, D_C = 16, 12, 8, 16
Q_N = H_Q // H_KV
D_IN = D_H + INNER_DIM + H_Q * D_E
FIELDS = ('Wkv', 'Wq', 'bcat', 'Wico', 'bico', 'Wf', 'bf',
          'Wc1', 'bc1', 'Wc2', 'bc2', 'Wc3', 'bc3', 'Wc4', 'bc4')
WEIGHT_FLOATS = 4259  # logical fields only; neither record's tail padding


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_d(y):
    return y * (1.0 - y)


def tanh_d(y):
    return 1.0 - y * y


def draw(rng, shape, scale):
    # Round inputs exactly once to the bytes the device will receive. Keep
    # oracle arithmetic in double so GPU rounding differences stay observable.
    return (rng.standard_normal(shape) * scale).astype(np.float32).astype(np.float64)


class AttnLSTMReference:
    def __init__(self, rng):
        def weight(*shape):
            return draw(rng, shape, 1 / np.sqrt(shape[-1]))

        def bias(size):
            return draw(rng, size, 0.01)

        self.Wkv = weight(2, H_KV, D_E, OBS_DIM)  # K heads, then V heads
        self.Wq = weight(H_Q, D_E, D_H1)
        self.bcat = bias(H_Q * D_E)
        self.Wico = weight(3 * D_H, D_IN)  # vertical stack of Wi, Wc, Wo
        self.bico = bias(3 * D_H)
        self.Wf, self.bf = weight(ACT_DIM, D_H2), bias(ACT_DIM)
        self.Wc1, self.bc1 = weight(D_C, OBS_DIM), bias(D_C)
        self.Wc2, self.bc2 = weight(D_C, D_C + INNER_DIM), bias(D_C)
        self.Wc3, self.bc3 = weight(D_C, D_C), bias(D_C)
        self.Wc4, self.bc4 = weight(1, D_C), bias(1)
        self.zero_grad()

    def zero_grad(self):
        self.grad = {name: np.zeros_like(getattr(self, name)) for name in FIELDS}

    def forward(self, observe, inner, h_prev, c_prev):
        # observe is [entity, feature]. Each KV tile is shared by Q_N queries.
        k, v = np.einsum('thei,mi->them', self.Wkv, observe)
        q = np.einsum('qei,i->qe', self.Wq, h_prev[:D_H1])
        valid = np.flatnonzero(observe[:, -1] != 0)
        p = np.zeros((H_Q, OBS_N))
        o = np.empty((H_Q, D_E))
        for head in range(H_Q):
            group = head // Q_N
            if valid.size:
                scores = q[head] @ k[group][:, valid] / np.sqrt(D_E)
                exps = np.exp(scores - np.max(scores))
                p[head, valid] = exps / np.sum(exps)
            o[head] = v[group] @ p[head]

        encoded = sigmoid(o.ravel() + self.bcat)
        x = np.concatenate([h_prev, inner, encoded])
        zi, zc, zo = np.split(self.Wico @ x + self.bico, 3)
        gate_i, c_alt, gate_o = sigmoid(zi), np.tanh(zc), sigmoid(zo)
        c_new = (1.0 - gate_i) * c_prev + gate_i * c_alt
        tanhc = np.tanh(c_new)
        h_new = gate_o * tanhc
        lstm_o = h_new[-D_H2:]
        mu = np.tanh(self.Wf @ lstm_o + self.bf)

        # Select first maximum of the preactivations, then apply sigmoid.
        z1 = self.Wc1 @ observe.T + self.bc1[:, None]
        winners = np.full(D_C, OBS_N)
        pooled = np.full(D_C, -1e9)
        if valid.size:
            winners = valid[np.argmax(z1[:, valid], axis=1)]
            pooled = z1[np.arange(D_C), winners]
        # exp(-1e9) underflows benignly; avoid exp(+1e9) overflow.
        h1 = np.exp(-np.logaddexp(0., -pooled))
        c12 = np.concatenate([h1, inner])
        h2 = sigmoid(self.Wc2 @ c12 + self.bc2)
        h3 = sigmoid(self.Wc3 @ h2 + self.bc3)
        value = (self.Wc4 @ h3 + self.bc4).item()
        actor = (x, c_prev, q, k, v, p, gate_i, c_alt, gate_o, tanhc, lstm_o, mu)
        critic = (winners, h1, c12, h2, h3)
        return mu, value, h_new, c_new, (actor, critic)

    def backward_actor(self, d_mu, observe, cache, dh_future, dc_future):
        x, c_prev, q, k, v, p, gi, alt, go, tanhc, lstm_o, mu = cache
        g = self.grad
        df = d_mu * tanh_d(mu)
        g['Wf'] += np.outer(df, lstm_o)
        g['bf'] += df
        dh = dh_future.copy()
        dh[-D_H2:] += self.Wf.T @ df
        dc = dc_future + dh * go * tanh_d(tanhc)
        dz = np.concatenate([dc * (alt - c_prev) * sigmoid_d(gi),
                             dc * gi * tanh_d(alt), dh * tanhc * sigmoid_d(go)])
        g['Wico'] += np.outer(dz, x)
        g['bico'] += dz
        dx = self.Wico.T @ dz
        dh_prev = dx[:D_H].copy()
        d_encoded = dx[D_H + INNER_DIM:] * sigmoid_d(x[D_H + INNER_DIM:])
        g['bcat'] += d_encoded
        d_o = d_encoded.reshape(H_Q, D_E)
        for head in range(H_Q):
            group = head // Q_N
            dv = np.outer(d_o[head], p[head])
            dp = v[group].T @ d_o[head]
            ds = p[head] * (dp - np.dot(dp, p[head])) / np.sqrt(D_E)
            dk = np.outer(q[head], ds)
            dq = k[group] @ ds
            g['Wkv'][0, group] += dk @ observe
            g['Wkv'][1, group] += dv @ observe
            g['Wq'][head] += np.outer(dq, x[:D_H1])
            dh_prev[:D_H1] += self.Wq[head].T @ dq
        return dh_prev, dc * (1.0 - gi)

    def backward_critic(self, d_value, observe, cache):
        winners, h1, c12, h2, h3 = cache
        g = self.grad
        g['Wc4'] += d_value * h3
        g['bc4'] += d_value
        dz3 = self.Wc4.ravel() * d_value * sigmoid_d(h3)
        g['Wc3'] += np.outer(dz3, h2)
        g['bc3'] += dz3
        dz2 = (self.Wc3.T @ dz3) * sigmoid_d(h2)
        g['Wc2'] += np.outer(dz2, c12)
        g['bc2'] += dz2
        dz1 = (self.Wc2.T @ dz2)[:D_C] * sigmoid_d(h1)
        won = winners != OBS_N
        g['Wc1'][won] += dz1[won, None] * observe[winners[won]]
        g['bc1'][won] += dz1[won]


def pack_weights_col_major(ref, gradients=False):
    """Reverse only the two matrix axes: head and K/V tile order is fixed."""
    parts = []
    for name in FIELDS:
        a = ref.grad[name] if gradients else getattr(ref, name)
        parts.append((a.swapaxes(-1, -2) if a.ndim >= 2 else a).ravel())
    packed = np.concatenate(parts)
    assert packed.size == WEIGHT_FLOATS
    return packed


def write_fixture(out_path, steps):
    """ATLN (single) or ATLM (multi), version 3. All numbers little-endian.

    After the 14-int dimension header each array has int32 count and float32
    payload. Records are chronological. Scores/advantages are upstream data,
    not sampled actions or differentiated targets. The final packed gradient
    is a SUM, before window averaging, clipping, decay or momentum.
    """
    if steps not in (1, 2, 3, 10):
        raise ValueError('supported CUDA windows: 1, 2, 3, 10')
    magic = b'ATLN' if steps == 1 else b'ATLM'
    rng = np.random.RandomState(42)
    ref = AttnLSTMReference(rng)
    h0, c0 = (draw(rng, D_H, 0.5) for _ in range(2))
    h, c = h0, c0
    records, caches = [], []
    for t in range(steps):
        obs = draw(rng, (OBS_N, OBS_DIM), 0.5)
        obs[0] = 0.0
        obs[-1, -1] = 0.0  # Padding is defined by the final feature alone.
        if t == 1:
            obs[:, -1] = 0.0  # Also exercise no-winner pooling in BPTT.
        inner = draw(rng, INNER_DIM, 0.5)
        score, advantage = draw(rng, ACT_DIM, 1.0), draw(rng, 1, 1.0).item()
        mu, value, h, c, cache = ref.forward(obs, inner, h, c)
        records.append((obs, inner, mu, value, h, c, score, advantage))
        caches.append(cache)

    dh, dc = np.zeros(D_H), np.zeros(D_H)
    for record, (actor, critic) in zip(reversed(records), reversed(caches)):
        obs, *_, score, advantage = record
        dh, dc = ref.backward_actor(advantage * score, obs, actor, dh, dc)
        ref.backward_critic(advantage, obs, critic)

    with Path(out_path).open('wb') as f:
        f.write(struct.pack('<4s15i', magic, 3, OBS_N, OBS_DIM, INNER_DIM, ACT_DIM,
                            D_E, H_KV, H_Q, D_H, D_H1, D_H2, D_IN, D_C, WEIGHT_FLOATS, steps))

        def write_arr(arr):
            data = np.asarray(arr, dtype='<f4')
            f.write(struct.pack('<i', data.size))
            f.write(data.tobytes(order='C'))

        write_arr(pack_weights_col_major(ref))
        write_arr(h0)
        write_arr(c0)
        for record in records:
            for arr in record:
                write_arr(arr)
        write_arr(pack_weights_col_major(ref, gradients=True))
    print(f'{out_path}: v3, {steps} step(s), {Path(out_path).stat().st_size} bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_path', nargs='?')
    parser.add_argument('--steps', type=int, choices=(1, 2, 3, 10), default=1)
    args = parser.parse_args()
    default = f'golden_attnlstm_{args.steps}.bin'
    write_fixture(args.output_path or default, args.steps)
