"""Opt-in SM70 concurrent routed-expert execution with parent-stream joins."""

import torch


class ConcurrentMoEExperts:
    def __init__(self, count, use_parent=False):
        if count not in (2, 4):
            raise ValueError("Expected two or four expert streams")
        if use_parent and count != 2:
            raise ValueError("Parent-worker pilot requires two expert streams")
        self.count = count
        self.use_parent = use_parent
        self.workers = [torch.cuda.Stream() for _ in range(count - int(use_parent))]
        self.calls = 0

    def __call__(self, moe, permuted, unused, counts, expert_activation):
        if not moe.split_swiglu or expert_activation is None or any(bias is not None for bias in (*moe.fc1_biases, *moe.fc2_biases)):
            raise ValueError("Concurrent expert pilot requires unbiased split SwiGLU with native activation")
        fc1, gate, fc2 = moe.fc1_weights, moe.fc1_gate_weights, moe.fc2_weights
        result = torch.empty((permuted.shape[0], moe.output_size), dtype=permuted.dtype, device=permuted.device)
        sizes = counts.cpu().tolist()
        parent = torch.cuda.current_stream(permuted.device)
        workers = [parent, *self.workers] if self.use_parent else self.workers
        for worker in self.workers:
            worker.wait_stream(parent)
        start = 0
        try:
            for i, count in enumerate(sizes):
                end = start + count
                if count:
                    with torch.cuda.stream(workers[i % len(workers)]):
                        inp = permuted[start:end]
                        projected = torch.mm(inp, fc1[i].t())
                        g = torch.mm(inp, gate[i].t())
                        act = expert_activation(projected, g)
                        torch.mm(act, fc2[i].t(), out=result[start:end])
                        del projected, g, act
                start = end
        finally:
            # The caller owns the permuted input, output and staged weights.
            # Join before combine, block completion, or staging-slot reuse.
            for worker in self.workers:
                parent.wait_stream(worker)
        self.calls += 1
        return result
