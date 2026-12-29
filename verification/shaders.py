"""Runs the shaders of the decoders, without a GPU, on what the Lean models print.

usage: python shaders.py <folder with BeamVectors.txt and TransducerVectors.txt> beams|rnnt|rnnt-joint|tdt|tdt-joint
"""

import math
from pathlib import Path
import random
import re
import struct
import sys

from wgsl import Shader, Vec, bits

SHADERS = Path(__file__).resolve().parents[1] / "src/gpu/shaders"
NONE = 0xFFFFFFFF


def source(name):
    """A shader as `shader_source` of src/gpu/mod.rs makes it: after `common.wgsl` when it calls a function of that."""
    body = (SHADERS / name).read_text(encoding="utf-8")
    common = (SHADERS / "common.wgsl").read_text(encoding="utf-8")
    calls = [call for call in re.findall(r"^fn (\w+\()", common, re.M) if call in body]
    return common + body if calls else body


def shader(name):
    return Shader(source(name))


def cases(text):
    for line in text.splitlines():
        yield line, *([int(n) for n in part.split()] for part in line.split("|"))


def same(line, got, want):
    if got != want:
        raise SystemExit(f"A shader does not give what the model gives.\n  {line}\n  gives {got}")


def top_tokens(text, source=None):
    """`top_tokens.wgsl` against the best tokens of `BeamVectors.lean`."""
    run, ran = source or shader("decoder/top_tokens.wgsl"), 0
    for line, (vocab, count, seed, divisor), want in cases("\n".join(
            line[4:] for line in text.splitlines() if line.startswith("top "))):
        logits = [-float(seed * t * t % 11) for t in range(vocab)]
        blocked = [0] * (vocab // 32 + 1)
        for t in range(vocab):
            if divisor and (t + seed) % divisor == 0:
                blocked[t // 32] |= 1 << (t % 32)
        out = [NONE] * 16
        run.run(1, logits=logits, blocked=blocked, out=out, p=dict(vocab=vocab, count=count))
        same(line, [token for token in out[2:2 + 2 * count:2] if token != NONE], want)
        ran += 1
    return ran


def fold(seed, history):
    for token in history:
        seed = (seed * 31 + token + 7) % 65521
    return seed


def joint(run, best, duration, t, vocab, timed, streams=1):
    """The scores of a step from the joint shader `run`. Each frame has the logit 1 at its best token and duration, and at
    a later token, which loses. A banned token has 2. The state of the network is zero, and the matrix copies the frame."""
    ones, dh = {best(f) for f in range(t)}, (vocab + 5 + 7) // 8 * 8
    ban = min(set(range(vocab)) - ones)
    rows = [[0.0] * dh for _ in range(t)]
    for f, row in enumerate(rows):
        for at, value in ((min(best(f) + 3, vocab - 1), 1.0), (best(f), 1.0), (vocab + duration(f), 1.0), (ban, 2.0)):
            row[at] = value
    outputs = vocab + 5 * timed
    matrix = [Vec(0x3C00 << 16 * (r % 2) if c == r // 2 else 0 for c in range(4 * i, 4 * i + 4))
              for r in range(outputs) for i in range(dh // 8)]
    groups = -(-outputs // (16 if timed else 8))
    banned = [0] * (vocab // 32 + 1)
    banned[ban // 32] |= 1 << ban % 32
    buffers = dict(enc_proj=[Vec(row[i:i + 4]) for row in rows for i in range(0, dh, 4)], dec=[Vec([0.0] * 4)] * (streams * dh // 4),
                   w=matrix, bias=[0.0] * outputs, banned=banned)
    params = dict(dh=dh, vocab=vocab, has_banned=1, **({"joint_n": outputs} if timed else {"t": t}))

    def score(state):
        # TDT writes two of the four pairs. The buffer has zeros at first.
        partials = [0 if timed else None] * streams * groups * 8
        run.run((groups, streams), state_ctrl=state, partials=partials, p=params, **buffers)
        return partials

    return groups, score


def transducer(text, update=None, joints=None):
    """`step_update.wgsl`, step after step, against `TransducerVectors.lean`, for RNNT and for TDT. Where the
    tokens before do not matter, `rnnt_joint_batch.wgsl` and `tdt_joint_argmax.wgsl` make the scores. For the others they
    are made up here: the best tokens are in one of the groups, next to groups with worse, equal and no tokens."""
    update = update or shader("encoder/step_update.wgsl")
    joints = joints or [shader("encoder/rnnt_joint_batch.wgsl"), shader("encoder/tdt_joint_argmax.wgsl")]
    ran = 0
    for line, (timed, t, vocab, blanks, symbols, seed, mix), tokens, frames in cases(text):
        if t > 9 and (seed > 1 or symbols > 3 or not mix) or symbols > 3 and blanks < 8 and t > 5:
            continue  # Long texts take a second each. The Rust test has them.
        def mixed(seed, history, frame):
            x = fold(seed, history) * mix + seed * 13 + frame * 101
            return x * x % 65521 * 40503 % 65521

        def best(history, frame):
            h = mixed(seed, history, frame)
            return vocab - 1 if h % 10 < blanks else h // 10 % vocab

        def lasts(history, frame):
            return mixed(seed + 1, history, frame) // 7 % 5

        room, dh, groups, score = t * symbols, 8, 3 if t < 9 else 258, None
        if not mix:
            groups, score = joint(joints[timed], lambda f: best([], f), lambda f: lasts([], f), t, vocab, timed)
        state = [0, 0, 0, 0, 1, vocab - 1, 0, t]
        out, heard, steps = [NONE] * (2 * room), [], 0
        shared = dict(durations=[0, 1, 2, 3, 4] + [0] * 11, embed=[0.0] * (vocab * dh), h_state=[0.0] * dh,
                      state_ctrl=state, out_buf=out,
                      p=dict(num_wgs=groups, t=t, dh=dh, blank=vocab - 1, n_dur=5 * timed, max_symbols=symbols, start_zero=0,
                             max_out=room, frames=1 if timed else 4, layers=1))
        while not state[0]:
            # What a group gives for a frame: its best score and token. A token above the best one can have the same score.
            def group(g, token):
                if g == token % groups:
                    return [bits(1.0), token]
                return [[bits(1.0), token + 1 + g], [bits(-2.0), g % (token + 1)], [bits(float("-inf")), NONE]][(g + token) % 3]

            if timed:
                pairs = [best(heard, state[1]), lasts(heard, state[1]), 0, 0]
            else:
                pairs = [best(heard, min(state[1] + i, t - 1)) for i in range(4)]
            partials = score(state) if score else [word for g in range(groups) for token in pairs for word in group(g, token)]
            update.run(1, partials=partials, joined=[None] * (2 * dh), **shared)
            if state[4]:
                heard.append(state[5])
            steps += 1
            if steps > room:
                raise SystemExit(f"A shader does not end.\n  {line}")
        same(line, (out[:state[3]], out[room:room + state[3]], state[6]), (tokens, frames, 0))
        ran += 1
    return ran


def stream_predictor():
    """Two predictors with distinct inputs, one blank and one ended stream.
    A 144-value LSTM row uses every reduction lane and a second load by two lanes."""
    lstm = shader("encoder/tdt_lstm_fused.wgsl")
    project = shader("encoder/tdt_f16_gemv.wgsl")
    dh, streams = 72, 4
    active = (0, 3)
    state = [word for i in range(streams) for word in (int(i == 2), 0, 0, 0, int(i != 1), 0, 0, 1)]
    stride = 2 * dh
    hidden = list(map(float, range(streams * stride)))
    cell = [i / 8 for i in range(streams) for _ in range(stride)]
    joined = [-1.0] * (streams * stride)
    inputs = [Vec([(i - 1) / 256] * 4) for i in range(streams) for _ in range(stride // 4)]
    # The candidate gate sums all inputs. The other gates have zero logits.
    weights = [Vec([0x3C003C00 if gate == 2 else 0] * 4) for gate in range(4) for _ in range(dh * stride // 8)]
    lstm.run((dh // 8, streams), joined_in=inputs, w=weights, bias=[0.0] * (4 * dh), state_ctrl=state,
             h_state=hidden, c_state=cell, joined_out=joined, p=dict(dh=dh, layer=0, n_layers=2))
    # The projector must read only the first half of each stream's joined vector.
    identity = [Vec(0x3C00 << (16 * (r % 2)) if c == r // 2 else 0 for c in range(4 * q, 4 * q + 4))
                for r in range(dh) for q in range(dh // 8)]
    result = [None] * (streams * dh)
    project.run((dh // 8, streams), x=[Vec(joined[i:i + 4]) for i in range(0, len(joined), 4)], w=identity,
                bias=[0.0] * dh, state_ctrl=state, y=result, p=dict(n=dh, k=dh))
    for i in range(streams):
        at = i * stride
        h, c = list(map(float, range(at, at + stride))), [i / 8] * stride
        if i in active:
            c[:dh] = [0.5 * (i / 8 + math.tanh(stride * (i - 1) / 256))] * dh
            h[:dh] = [0.5 * math.tanh(c[0])] * dh
        same("hidden", hidden[at:at + stride], h)
        same("cell", cell[at:at + stride], c)
        same("joined", joined[at:at + stride], h if i in active else [-1.0] * stride)
        same("projection", result[i * dh:(i + 1) * dh], h[:dh] if i in active else [None] * dh)
    return streams


def stream_steps(timed):
    """Four clips, including an empty one. Output times are absolute encoder rows.
    The first clip ends in the middle of the joint network's lookahead."""
    init = shader("encoder/tdt_init.wgsl")
    update = shader("encoder/step_update.wgsl")
    network = shader("encoder/tdt_joint_argmax.wgsl" if timed else "encoder/rnnt_joint_batch.wgsl")
    starts, ends = [0, 1, 1, 6], [1, 1, 6, 9]
    count, t, dh, layers, blank = len(starts), ends[-1], 24, 2, 16
    winners = [4, blank, blank, 8, blank, 10, 11, 12, 13]
    groups, score = joint(network, winners.__getitem__, lambda f: 3 if f == 6 else 1, t, blank + 1, timed, count)
    state = [word for a, b in zip(starts, ends) for word in (NONE, a, NONE, NONE, NONE, NONE, NONE, b)]
    room = max(b - a for a, b in zip(starts, ends))
    out = [NONE] * (2 * room * count)
    hidden = [None] * (count * dh * layers)
    joined = [None] * (count * 2 * dh)
    embed = [float(token) for token in range(blank + 1) for _ in range(dh)]
    init.run((1, count), state_ctrl=state, h_state=hidden, c_state=[None] * len(hidden), joined=joined, embed=embed,
             p=dict(t=t, dh=dh, n_layers=layers, blank=blank, start_zero=1, streams=count))
    same("initial hidden state", hidden, [0.0] * len(hidden))
    same("initial decoder input", joined, [0.0] * len(joined))
    hidden[:] = list(map(float, range(len(hidden))))
    for step in range(room + 1):
        partials = score(state)
        if not timed and step == 0:
            # Token 4 wins the first group's logits in all four slots. A read
            # past the first stream would include blanks from the next one.
            same("RNNT lookahead", partials[1:8:2], [4] * 4)
        update.run((1, count), partials=partials, durations=list(range(16)), embed=embed, h_state=hidden,
                   state_ctrl=state, out_buf=out, joined=joined,
                   p=dict(num_wgs=groups, t=t, dh=dh, blank=blank, n_dur=5 * timed, max_symbols=1, start_zero=1,
                          max_out=room, frames=1 if timed else 4, layers=layers))
        for i in range(count):
            if state[8 * i + 4]:
                off = i * layers * dh
                same("predictor input", joined[2 * i * dh:2 * (i + 1) * dh],
                     [float(state[8 * i + 5])] * dh + hidden[off:off + dh])
    for i, frames in enumerate(([0], [], [3, 5], [6] if timed else [6, 7, 8])):
        at = 2 * i * room
        same("stream state", [state[8 * i + j] for j in (0, 3, 4, 6, 7)],
             [1, len(frames), 0, 0, ends[i]])
        same("stream tokens", out[at:at + len(frames)], [winners[f] for f in frames])
        same("stream timestamps", out[at + room:at + room + len(frames)], frames)
    return count


def cache(store=None, attention=None):
    """`store_kv.wgsl` and `self_attention.wgsl` for beams that split, end and change places, with the places of
    `Places.lean` (`extracted.py` finds their formulas in the Rust code): each beam attends to its own history."""
    store, attention = store or shader("decoder/store_kv.wgsl"), attention or shader("decoder/self_attention.wgsl")
    rows, heads, tokens, ran = 5, 2, 12, 0
    d, dice = 64 * heads, random.Random(3)
    f16 = lambda x: struct.unpack("<e", struct.pack("<e", x))[0]
    quads = lambda values: [Vec(values[i:i + 4]) for i in range(0, len(values), 4)]
    kv = [Vec([0, 0, 0, 0])] * (tokens * rows * (d // 4))
    params = dict(d=d, heads=heads, room=tokens, _pad=0)

    def attend(query, history):
        out = []
        for h in range(0, d, 64):
            scores = [sum(q * k for q, k in zip(query[h:h + 64], key[h:h + 64])) / 8 for key, _ in history]
            weights = [math.exp(score - max(scores)) for score in scores]
            out += [sum(w * value[c] for w, (_, value) in zip(weights, history)) / sum(weights) for c in range(h, h + 64)]
        return out

    def run(lists, histories, prompt):
        """One pass: all rows write, and then each one reads its list. A row of a prompt sees the rows before it."""
        nonlocal ran
        new = [[f16(dice.uniform(-1, 1)) for _ in range(3 * d)] for _ in lists]
        state, offset = [], 4 * len(lists)
        for places in lists:
            last = places[-1]
            state += [0, last % rows, last // rows, offset]
            offset += len(places)
        for places in lists:
            state += places
        out = [None] * (rows * d // 4)
        qkv = quads([value for row in new for value in row])
        store.run((-(-(d // 4) // 64), len(lists)), qkv=qkv, cache=kv, state=state, p=params)
        attention.run((heads, len(lists)), qkv=qkv, cache=kv, state=state, out=out, p=params)
        for i, (row, history) in enumerate(zip(new, histories)):
            history += [(new[r][d:2 * d], new[r][2 * d:]) for r in range(0 if prompt else i, i + 1)]
            want = attend(row[:d], history)
            got = [value for quad in out[i * d // 4:(i + 1) * d // 4] for value in quad]
            if not all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6) for a, b in zip(got, want, strict=True)):
                raise SystemExit(f"Row {i} of Whisper's cache does not attend to its own history: {lists}")
            ran += 1

    # A prompt of 7 tokens, in parts of 5 and 2, and then beams with any parents.
    places, history = [], []
    for part in (5, 2):
        start = len(places)
        places += [(start + r) * rows + r for r in range(part)]
        histories = [list(history) for _ in range(part)]
        run([places[:start + r + 1] for r in range(part)], histories, True)
        history = histories[-1]
    slots, histories = [places] * rows, [history] * rows
    for seen, parents in enumerate(([0, 0, 0, 0, 0], [4, 3, 2, 1, 0], [1, 1, 3, 1, 0], [2, 0], [1, 1, 0, 1, 0]), 7):
        slots = [slots[parent][:seen] + [seen * rows + i] for i, parent in enumerate(parents)]
        histories = [list(histories[parent]) for parent in parents]
        run(slots, histories, False)
    return ran


def subsampler(first=None, depthwise=None):
    """`sub_conv0_relu.wgsl` and `sub_dw2d.wgsl`: row `i` is a function of the rows `2 * i - pad`, the next one and the one
    after it, with zeros outside, as `conv` of `Passes.lean` has it."""
    first, depthwise = first or shader("encoder/sub_conv0_relu.wgsl"), depthwise or shader("encoder/sub_dw2d.wgsl")
    dice, channels, ran = random.Random(5), 3, 0
    for run, inputs in ((first, 1), (depthwise, channels)):
        for h, width, pad in ((9, 8, 1), (8, 8, 1), (9, 8, 2), (8, 13, 2), (1, 4, 1), (1, 4, 2)):
            x = [float(dice.randrange(-5, 6)) for _ in range(h * width * inputs)]
            w = [float(dice.randrange(-3, 4)) for _ in range(9 * channels)]
            rows, bins = ((n + pad - 2) // 2 + 1 for n in (h, width))
            y = [None] * (rows * bins * channels)
            params = dict(h=h, width=width, ch=channels, pad=pad, ow=bins)
            run.run(rows * -(-bins // 4), x=x, w=w, b=[1.0, 2.0, 3.0], y=y, p=params)

            def at(i, j, c):
                return x[(i * width + j) * inputs + c % inputs] if 0 <= i < h and 0 <= j < width else 0.0

            for i in range(rows):
                for j in range(bins):
                    for c in range(channels):
                        want = c + 1.0 + sum(at(2 * i - pad + a, 2 * j - pad + b, c) * w[(3 * a + b) * channels + c]
                                             for a in range(3) for b in range(3))
                        want = max(want, 0.0) if inputs == 1 else want
                        if y[(i * bins + j) * channels + c] != want:
                            raise SystemExit(f"Row {i} of a convolution over {h} rows with padding {pad} is not that of the model")
            ran += rows
    return ran


def only(text, timed, mix):
    """The texts of one of the two decoders, with scores of its joint network (`mix` 0) or made-up ones."""
    return "\n".join(line for line in text.splitlines() if (line[0], line.split(" |")[0][-1]) == (str(timed), str(mix)))


# What `check.py` runs next to each other: a name, and what it does with the vectors.
PARTS = {
    "beams": lambda read: top_tokens(read("BeamVectors")) + cache() + subsampler(),
    "rnnt": lambda read: transducer(only(read("TransducerVectors"), 0, 1)) + stream_predictor(),
    "rnnt-joint": lambda read: transducer(only(read("TransducerVectors"), 0, 0)) + stream_steps(0),
    "tdt": lambda read: transducer(only(read("TransducerVectors"), 1, 1)),
    "tdt-joint": lambda read: transducer(only(read("TransducerVectors"), 1, 0)) + stream_steps(1),
}

if __name__ == "__main__":
    folder, name = Path(sys.argv[1]), sys.argv[2]
    ran = PARTS[name](lambda file: (folder / f"{file}.txt").read_text(encoding="utf-8"))
    if ran < 100:
        raise SystemExit(f"{name}: only {ran} cases for the shaders")
    print(f"shaders: {ran} cases of {name} ... ok", flush=True)
