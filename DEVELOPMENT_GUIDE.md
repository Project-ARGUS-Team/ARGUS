# ARGUS Development Guide

> Project: Adaptive Cognitive Resource Allocation for Large-Scale Agent Simulation  
> Repository: Project-ARGUS-Team/ARGUS  
> Audience: ARGUS developers and AI coding assistants  
> Status: Living development document

This document defines how the ARGUS team should develop, extend, test, and integrate the system.

## 1. Source of Truth

Use this hierarchy:

1. SRS — what the system must do.
2. SDD — how the system is architected.
3. This guide — how the team implements and integrates that architecture.
4. Source code and tests — the current implemented state.

Do not silently replace an SRS/SDD requirement with a more convenient implementation. Architectural changes should be discussed and documented.

## 2. Core Development Principles

### Keep simulation state authoritative

The simulation owns authoritative agent and world state.

Cognitive processing receives a read-only AgentContext and returns a structured StateDelta. Cognitive components must not directly mutate simulation state.

### Keep scheduling separate from simulation

Simulation.tick() should advance the simulation; it should not decide whether an agent receives cognition.

Scheduling belongs in the scheduling/controller layer so that ARGUS can compare:

- uniform full-frequency scheduling;
- simpler LOD/distance baselines;
- ARGUS adaptive scheduling.

### Keep LLM access behind LLMGateway

All external LLM API calls must go through LLMGateway. No simulation, scheduler, telemetry, dashboard, or Unity component should call a provider directly.

### Keep visualization separate

Unity and the dashboard are presentation/experiment interfaces. The simulation research core must work without Unity.

### Prefer measurable, reproducible behavior

Use deterministic seeds and mock providers in tests. Research behavior should be observable through telemetry.

## 3. Current Architecture

High-level flow:

    Simulation Core
          |
          v
    Scheduling Controller
          |
          +---- cognitive update ----> LLMGateway ----> Provider
          |
          +---- prediction ----------> Dead Reckoning
          |
          v
    Authoritative Simulation State
          |
          v
       Telemetry

Major subsystem boundaries:

- argus.simulation — world, agents, state, events, context, state application
- argus.scheduling — scheduling/controller logic
- argus.llm — gateway and provider implementations
- argus.telemetry — experiment/run persistence
- argus.config — configuration and run settings

## 4. Current Implementation State

The foundational simulation/cognitive loop is implemented, including:

- Vector2
- Goal
- ActionType and Action
- AgentState
- WorldEvent
- World
- SimulationState
- deterministic Simulation creation
- simulation ticking and movement
- AgentContext
- StateDelta
- explicit cognitive update requests
- LLMGateway
- deterministic MockLLMProvider
- unit tests for simulation, context, LLM behavior, and the cognitive loop

Important: Simulation.tick() does NOT automatically call the LLM. Cognitive updates are explicitly requested. This is intentional and must be preserved.

Immediate next step: implement the baseline cognitive scheduler/controller.

## 5. Development Stages

### Stage 1 — Baseline Core

Build a deliberately simple uniform full-frequency baseline.

- Every active agent receives a cognitive update every simulation tick.
- Use LLMGateway.
- Add minimal SQLite telemetry.
- Establish measurable baseline resource/cognitive-update behavior.

### Stage 2 — Relevance Scoring

Compute and record five relevance signals:

1. Spatial relevance
2. Interaction probability
3. Goal importance
4. Event participation
5. Social connectivity

At this stage, scoring must not change scheduling. This isolates scoring from adaptive behavior.

### Stage 3 — Adaptive Scheduling and Dead Reckoning

Introduce cognitive budgets, update intervals/frequencies, adaptive scheduling, reduced-frequency processing, and prediction/dead reckoning.

### Stage 4 — Divergence Monitoring

Introduce prediction-vs-authoritative-state comparison, divergence thresholds, emergency/unscheduled cognitive updates, and recovery behavior.

### Stage 5 — Visualization

Add Unity visualization and dashboard/telemetry views. Neither should become a dependency of the simulation core.

### Stage 6 — Evaluation

Compare full-frequency, simpler LOD, and ARGUS strategies on a common simulation-time axis.

Measure as applicable:

- cognitive/LLM update count
- update frequency
- CPU/resource cost
- memory usage
- population capacity
- behavioral fidelity
- goal completion
- prediction divergence
- emergency updates

## 6. Developer Ownership

### Simulation & Scheduling Lead

Owns:

- simulation core;
- agent/world state;
- AgentContext and StateDelta contracts;
- Scheduling Controller;
- baseline scheduler;
- relevance scoring;
- adaptive scheduling;
- dead reckoning;
- divergence monitoring;
- scheduling experiments and research logic.

This role owns the central ARGUS research mechanism.

### LLM & Infrastructure Lead

Owns:

- real LLM providers;
- provider configuration;
- request/response handling;
- timeouts, retries, and provider errors;
- gateway integration;
- telemetry repository/schema;
- experiment data export.

Build against the existing LLMGateway, AgentContext, and StateDelta contracts. Do not redesign the simulation around a particular provider.

### Visualization & Evaluation Lead

When the third developer is available, primarily owns:

- UnityBridge;
- Unity visualization;
- dashboard/UI;
- evaluation tooling;
- result visualization;
- baseline comparison presentation.

Ownership may change, but coordinate before modifying another developer's subsystem.

## 7. Parallel Development

Parallel work is encouraged when subsystem contracts already exist.

Good parallel work:

- one developer implements scheduling while another implements a provider;
- one developer implements telemetry against agreed data contracts;
- visualization work uses mocks/stubs rather than waiting for the simulation to be finished.

Coordinate before:

- changing a shared interface;
- changing authoritative state ownership;
- changing the SRS/SDD architecture;
- introducing incompatible representations of shared data.

Rule of thumb: share interfaces, isolate implementations.

## 8. Git Strategy

Do not use main for active development.

Use focused feature branches, for example:

    main
     |
     +-- feature/simulation-core
     +-- feature/llm-provider
     +-- feature/telemetry
     +-- feature/unity
     +-- feature/evaluation

Prefer small, focused commits.

Good examples:

- Add baseline cognitive scheduler
- Add SQLite telemetry repository
- Add real LLM provider
- Add relevance scoring
- Add divergence monitor

Avoid vague commits such as "stuff", "changes", or "final".

## 9. Pull Requests

Before opening a PR:

1. Run the complete test suite.
2. Run Ruff.
3. Review the diff.
4. Ensure only related changes are included.
5. Explain architectural changes.

A PR should state:

- what changed;
- why it changed;
- which SRS/SDD requirement it supports;
- tests added/changed;
- whether an interface changed;
- known limitations.

Never delete or weaken existing tests merely to make a new implementation pass.

## 10. Testing

Every new behavior requires tests.

Use:

- unit tests for classes/functions;
- integration tests for subsystem boundaries;
- regression tests for bug fixes.

Tests must not require a live external LLM. Use MockLLMProvider or another deterministic test double.

Important scheduler tests should verify measurable behavior, such as:

- baseline updates = active agents × ticks;
- inactive agents are not unnecessarily updated;
- cognitive output changes state only through StateDelta;
- adaptive scheduling reduces updates under controlled low-relevance conditions;
- emergency updates occur when divergence exceeds the configured threshold.

## 11. LLM Provider Rules

LLM providers are implementations behind LLMGateway.

Provider-specific code should handle:

- authentication/configuration;
- request construction;
- response parsing;
- timeouts;
- retries where appropriate;
- provider errors;
- conversion into StateDelta.

The simulation must not depend on a particular vendor.

Provider failure must not force provider-specific behavior into the simulation architecture.

## 12. State and Interface Rules

AgentContext is a read-only cognitive view, not authoritative agent state.

StateDelta is the structured result of cognitive processing. Do not turn it into an unrestricted mechanism for arbitrary state mutation.

LLMGateway is the only external-LLM boundary.

## 13. Scheduling Rules

Scheduling is part of the research contribution.

Do not put adaptive scheduling logic directly into:

- Simulation.tick();
- AgentState;
- an LLM provider;
- Unity code.

The scheduler should eventually determine whether an agent receives:

- a full cognitive update;
- a reduced-frequency update;
- prediction/dead reckoning;
- an emergency cognitive update.

Scheduling decisions must eventually be observable through telemetry.

## 14. Telemetry Rules

Telemetry should make experiments auditable.

Record information such as:

- simulation run;
- tick/time;
- agent;
- relevance score/signals;
- assigned cognitive interval;
- cognitive update events;
- prediction usage;
- divergence;
- emergency/unscheduled updates.

SQLite is the intended authoritative telemetry store for the current single-machine research implementation.

Telemetry is not the authoritative live simulation state.

## 15. AI-Assisted Development

Any AI coding assistant working on ARGUS should:

1. Read this guide before architectural changes.
2. Inspect existing code before creating files.
3. Preserve the existing project structure.
4. Avoid recreating existing components.
5. Follow the SRS and SDD.
6. Avoid silently changing public interfaces.
7. Add tests for new behavior.
8. Run tests after changes.
9. Run Ruff after changes.
10. Never bypass LLMGateway for external LLM calls.
11. Never put adaptive scheduling directly into the simulation tick loop.
12. Never delete existing tests just to make an implementation pass.
13. Prefer small, reviewable changes over large rewrites.

When uncertain about architecture, ask the project developers rather than inventing a new architecture.

## 16. Avoid Premature Complexity

Do not introduce these unless explicitly required:

- complex physics;
- sophisticated pathfinding;
- elaborate personality systems;
- unrestricted memory architectures;
- distributed multi-machine simulation;
- unnecessary microservices;
- a custom LLM;
- a learned scheduler before the rule-based research baseline is validated;
- Unity dependencies in the simulation core;
- dashboard dependencies in the simulation core.

The first objective is a small, measurable research system.

## 17. Definition of Done

A feature is ready when:

- it is consistent with the architecture;
- relevant tests exist;
- existing tests still pass;
- Ruff passes;
- necessary interfaces are documented;
- telemetry is added when experimental behavior changes;
- the implementation can be explained in terms of the research objective.

## 18. Immediate Work Queue

### Simulation & Scheduling

1. Baseline cognitive scheduler/controller.
2. Tests proving uniform full-frequency behavior.
3. Minimal telemetry integration.
4. Stage 2 relevance scoring.
5. Adaptive scheduling.
6. Dead reckoning.
7. Divergence monitoring.

### LLM & Infrastructure

1. Real provider behind LLMGateway.
2. Provider configuration through project configuration/environment variables.
3. Robust timeout/error handling.
4. Telemetry persistence/query support.
5. Experiment data export.

### Later

1. UnityBridge.
2. Dashboard/telemetry views.
3. Baseline comparison tooling.
4. Experiment result visualization.

## 19. Final Rule

When choosing between implementations, prefer the one that makes ARGUS:

- easier to measure;
- easier to reproduce;
- easier to compare against baselines;
- easier to test;
- easier to replace components in;
- clearer as a research contribution.

The goal is not to build the largest simulation. The goal is to build a controlled, measurable demonstration that adaptive cognitive allocation can reduce computational work while maintaining acceptable agent behavior.


## Hosted conversation inference

ARGUS supports local Ollama inference and hosted APIs that implement the
OpenAI-compatible `/chat/completions` interface. The simulation viewer's
**Conversation Provider** selector switches between these backends. The local
Ollama model list is discovered from the running Ollama server; the hosted
model name can be entered in the viewer.

Configure hosted inference before launching the viewer:

PowerShell:

```powershell
$env:ARGUS_LLM_API_KEY = "your-provider-api-key"
$env:ARGUS_LLM_API_MODEL = "provider-model-name"
# Optional; defaults to https://api.openai.com/v1
$env:ARGUS_LLM_API_BASE_URL = "https://api.openai.com/v1"
python examples/run_viewer.py
```

For another OpenAI-compatible service, set `ARGUS_LLM_API_BASE_URL` to its
API base URL and `ARGUS_LLM_API_MODEL` to a model available to that account.
The API key is read from the environment and is never displayed in the viewer,
written to simulation telemetry, or included in provider diagnostics. Do not
commit API keys or put them in source files.

The current hosted adapter uses chat completions with JSON-object output and a
128-token completion ceiling. It is intended for OpenAI-compatible endpoints;
providers requiring a proprietary authentication scheme or request format
need a dedicated adapter. API usage is billed by the provider, and requests
send the conversation prompt and selected shared-memory context outside the
local machine. Avoid including personal or sensitive data in agent memories.

Hosted inference requires an internet connection. It removes local model
inference from the laptop, but end-to-end latency still includes network
round-trip time and the provider's queueing and generation time.

### Diagnosing a hosted conversation endpoint

If cloud conversations fall back with a parsing or provider error, run the
standalone diagnostic from the repository root in the same PowerShell session
used to launch ARGUS:

```powershell
python examples/diagnose_cloud_api.py
```

The script reads the same `ARGUS_LLM_API_KEY`, `ARGUS_LLM_API_BASE_URL`,
and `ARGUS_LLM_API_MODEL` environment variables and sends one small request
to `/chat/completions` using the same `max_completion_tokens` and
`response_format` parameters as the hosted conversation provider. It reports
the HTTP status, response body, completion finish reason, message content,
and token usage. It never prints request headers or the API key; it also
redacts the key if the endpoint unexpectedly echoes it in the response.
Review the output for confidential information before sharing it.

### Everyday cognition in the village viewer

The local Ollama backend is used for one bounded choice at each meal or
discretionary routine window. Work, study, sleep and ordinary movement continue
through the deterministic executor. The model chooses from named map locations
and returns a brief reason; a committed destination is followed using the
existing road navigator until the routine window ends (fair attendance ends when
the fair closes). At most two compact memories are supplied, with a recent
explicit intention about an available location preferred at a flexible window.
This is not an autonomous calendar or guaranteed execution of a remembered plan.

The **Village events** buttons inject real, time-bounded scenario events:

- **Rain** (90 simulated minutes): slows walking by 25%; triggers a new choice
  for residents traveling or in flexible time.
- **Park fair** (120 simulated minutes): offers attendance as an optional
  leisure/social choice. Essential commitments can continue.
- **Market closed** (180 simulated minutes): excludes the market from available
  choices and triggers reassessment for relevant planned or flexible visits.

Events are evaluated once per relevant resident, not polled every tick. If a
free-time boundary and event coincide, they share the same model request.
A queued resident gets the next available cognition slot; the viewer keeps the
clock synchronous with the model call. Pause before injecting an event if a
cognition tick is in flight, then Step or Play to observe its effects.

The timeline distinguishes scheduling triggers, memory context, real LLM
choices, executed plans and explicitly labeled fallbacks. The allocation card
counts successful everyday decisions separately from requests and conversations.
The existing forced social-initiation demo policy is still clearly labeled; it
does not choose everyday destinations on the model's behalf.


Events are manual-only: neither scenario creation nor simulation ticks generate
random world events. The event buttons activate a preset explicitly, and the
viewer displays rain status. Routine and conversation providers receive the
authoritative active event list (including explicit no-rain status). Memories
about inactive events are retained as history but excluded from current
decision prompts. Event-specific claims referencing inactive events are
rejected by a conservative vocabulary check before application/storage; the
scheduler falls back without a retry. Weather-dependent shelter plans expire
when the actual rain ends. Ordinary free-time decisions and social encounters
still occur without any active world events.
