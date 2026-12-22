"""Text-only demo (no window). Run:  python demo_cli.py"""
from benchmark import benchmark
from generator import generate_network

for (n, m) in [(6, 12), (10, 30), (15, 60), (20, 90)]:
    net = generate_network(n, m, seed=2, max_cap=8, tight=False)
    exact, rows = benchmark(net, runs=5)
    print(f"\nn={n} m={len(net.edges)}  true maximum flow={exact.value}")
    for r in rows:
        print("  {name:20s} best={best:.0f} mean={mean:.1f} gap={gap:.1f}% "
              "hit-max={hit:.0f}% valid={feasible:.0f}% time={time:.3f}s".format(**r))
