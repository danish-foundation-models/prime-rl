"""Compare the SFT logprob-only head against the entropy-producing reference."""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tokens', type=int, default=32768)
    parser.add_argument('--chunk-size', type=int, default=8192)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU visible; run inside a Slurm GPU step with visibility preserved in the container")
    from prime_rl.trainer.models.layers.lm_head import FusedOutputLinear

    torch.manual_seed(731)
    torch.set_float32_matmul_precision('highest')
    head = FusedOutputLinear(4096, 131072, args.chunk_size).to(device='cuda', dtype=torch.bfloat16)
    hidden = torch.randn(1, args.tokens, 4096, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, 131072, (1, args.tokens), device='cuda')
    temperature = torch.ones_like(labels, dtype=torch.float32)
    mask = torch.arange(args.tokens, device='cuda') % 3 != 0
    def step(entropy):
        head.compute_entropy = entropy
        head.zero_grad(set_to_none=True)
        hidden.grad = None
        result = head(hidden, labels, temperature)
        loss = -result['logprobs'][0, mask].mean()
        loss.backward()
        return loss.detach()
    reference_loss = step(True)
    reference_hidden_grad = hidden.grad.clone()
    reference_weight_grad = head.weight.grad.clone()
    actual_loss = step(False)
    torch.testing.assert_close(actual_loss, reference_loss, rtol=0, atol=0)
    torch.testing.assert_close(hidden.grad, reference_hidden_grad, rtol=0, atol=0)
    torch.testing.assert_close(head.weight.grad, reference_weight_grad, rtol=0, atol=0)
    del reference_hidden_grad, reference_weight_grad
    results = {}
    for mode, entropy in [('reference', True), ('logprobs_only', False)]:
        elapsed = []
        torch.cuda.reset_peak_memory_stats()
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            start = time.perf_counter()
            step(entropy)
            torch.cuda.synchronize()
            elapsed.append(time.perf_counter() - start)
        results[mode] = dict(seconds=elapsed, median_seconds=statistics.median(elapsed),
                             peak_allocated_bytes=torch.cuda.max_memory_allocated())
    report = dict(device=torch.cuda.get_device_name(), tokens=args.tokens,
                  chunk_size=args.chunk_size, hidden_size=4096, vocab_size=131072,
                  loss_and_gradients_bitwise_equal=True, results=results,
                  speedup=results['reference']['median_seconds']/results['logprobs_only']['median_seconds'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
