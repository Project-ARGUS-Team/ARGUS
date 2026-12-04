"""Benchmark locally installed Ollama models on a fixed ARGUS interaction.

Run from the repository root:
    python examples/benchmark_conversation.py --runs 3

The benchmark uses the same two agents and memory context for every model.
It reports wall-clock latency separately from Ollama's generation throughput.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from urllib import request

from argus.llm.conversation_llm import OllamaConversationProvider
from argus.simulation.scenario import create_interaction_scenario


def installed_models(base_url: str) -> list[str]:
    """Return model names reported by the local Ollama server."""
    req = request.Request(f"{base_url.rstrip('/')}/api/tags")
    with request.urlopen(req, timeout=3.0) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return sorted({
        str(item.get("name") or item.get("model"))
        for item in payload.get("models", [])
        if item.get("name") or item.get("model")
    })


def percentile_95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * 0.95) - 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", help="Installed Ollama model names to compare")
    parser.add_argument("--runs", type=int, default=3, help="Repeated runs per model (default: 3)")
    parser.add_argument("--timeout", type=float, default=90.0, help="Per-request timeout in seconds")
    parser.add_argument("--base-url", default="http://localhost:11434")
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")

    try:
        models = args.models or installed_models(args.base_url)
    except Exception as exc:
        raise SystemExit(f"Could not reach Ollama at {args.base_url}: {exc}") from exc

    if not models:
        raise SystemExit("Ollama reported no installed models. Pull a model first.")

    scenario = create_interaction_scenario()
    speaker, listener = list(scenario.simulation.agents.values())[:2]
    shared_history = (
        f"Talked with {listener.profile.name} about weekend plans: "
        f"{listener.profile.name} is considering a picnic.",
        f"Talked with {speaker.profile.name} about work: "
        f"{speaker.profile.name} recently changed their commute.",
    )

    print(f"ARGUS conversation benchmark | runs/model={args.runs}")
    print(f"Speaker: {speaker.profile.name} -> Listener: {listener.profile.name}")
    print()

    for model in models:
        provider = OllamaConversationProvider(
            model=model,
            base_url=args.base_url,
            timeout=args.timeout,
            max_attempts=1,
        )
        latencies: list[float] = []
        rates: list[float] = []
        loads: list[float] = []
        print(f"[{model}]")

        for run_index in range(args.runs):
            try:
                candidate = provider.generate(
                    speaker,
                    listener,
                    recent_topics=shared_history,
                )
            except Exception as exc:
                print(f"  Run {run_index + 1}: ERROR {type(exc).__name__}: {exc}")
                continue

            metrics = provider.last_debug
            latency = float(metrics.get("total_seconds", 0.0))
            latencies.append(latency)
            if metrics.get("tokens_per_second") is not None:
                rates.append(float(metrics["tokens_per_second"]))
            if metrics.get("load_seconds") is not None:
                loads.append(float(metrics["load_seconds"]))

            print(
                f"  Run {run_index + 1}: {latency:.2f}s | "
                f"{metrics.get('generation_tokens', '?')} output tokens | "
                f"{metrics.get('tokens_per_second', '?')} tok/s | "
                f"load {metrics.get('load_seconds', '?')}s"
            )
            print(f"    {candidate.summary}")

        if latencies:
            print(
                f"  Summary: mean {statistics.mean(latencies):.2f}s | "
                f"median {statistics.median(latencies):.2f}s | "
                f"P95 {percentile_95(latencies):.2f}s"
            )
            if rates:
                print(f"  Mean generation rate: {statistics.mean(rates):.2f} tok/s")
            if loads:
                print(f"  Mean reported model load: {statistics.mean(loads):.2f}s")
        else:
            print("  No successful runs.")
        print()


if __name__ == "__main__":
    main()
