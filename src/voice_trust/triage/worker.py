"""The isolated inference worker. It runs from a private copy of Python, inside the container.

It knows nothing about calls, rules or findings. It receives a verified model and plain text pairs over
stdin and returns one integer per pair. It imports nothing from voice-trust.
"""

import hashlib
import json
import struct
import sys

MAX_HEADER = 32 * 1024 * 1024


def read(stream, size):
    """Exactly `size` bytes. A buffered read fills one allocation, so a large model is not held twice."""
    out = stream.read(size)
    if len(out) != size:
        raise SystemExit(0)
    return out


def receive(stream):
    (size,) = struct.unpack("<I", read(stream, 4))
    if size > MAX_HEADER:
        raise SystemExit(3)
    return json.loads(read(stream, size))


def send(stream, value):
    body = json.dumps(value, separators=(",", ":")).encode()
    stream.write(struct.pack("<I", len(body)) + body)
    stream.flush()


def verified(stream, spec):
    blob = read(stream, spec["size"])
    if hashlib.sha256(blob).hexdigest() != spec["sha256"]:
        raise SystemExit(4)
    return blob


def entailment(logits, index):
    """Softmax over every class the model has, neutral included, as an integer from 0 to 1000."""
    import numpy as np

    x = np.asarray(logits, dtype=np.float64)
    if not np.isfinite(x).all():
        raise SystemExit(5)
    x = np.exp(x - x.max())
    return int(np.rint(1000 * x[index] / x.sum()))


def main():
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    setup = receive(source)
    text = verified(source, setup["tokenizer"])
    model = verified(source, setup["model"])

    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    ort.disable_telemetry_events()
    tokenizer = Tokenizer.from_str(text.decode("utf-8"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = setup["threads"]
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.use_deterministic_compute = True
    options.enable_cpu_mem_arena = False
    session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    del model, text
    wanted = [i.name for i in session.get_inputs()]
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise SystemExit(6)
    if set(wanted) - {"input_ids", "attention_mask", "token_type_ids"}:
        raise SystemExit(6)
    send(sink, {"ready": True, "runtime": ort.__version__, "numpy": np.__version__})

    while True:
        job = receive(source)
        encoded = tokenizer.encode_batch([tuple(p) for p in job["pairs"]])
        scores = []
        for item in encoded:
            if len(item.ids) > setup["max_tokens"]:
                scores.append(None)  # never truncated: the caller must report the gap
                continue
            # One pair at a time, so that no other text in the run can influence a score.
            feed = {
                "input_ids": item.ids,
                "attention_mask": item.attention_mask,
                "token_type_ids": item.type_ids,
            }
            feed = {k: np.array([v], dtype=np.int64) for k, v in feed.items() if k in wanted}
            logits = session.run(None, feed)[0]
            if logits.shape != (1, setup["classes"]):
                raise SystemExit(5)
            scores.append(entailment(logits[0], setup["entailment"]))
        send(sink, {"id": job["id"], "scores": scores})


if __name__ == "__main__":
    main()
