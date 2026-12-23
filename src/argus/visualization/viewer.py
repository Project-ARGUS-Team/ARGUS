"""Interactive Tkinter viewer for the ARGUS town simulation."""

from __future__ import annotations

import json
import math
import os
import threading
import tkinter as tk
from tkinter import ttk
from urllib import request
from pathlib import Path

from argus.llm.demo import ScenarioLLMProvider
from argus.scheduling.adaptive import AdaptiveScheduler
from argus.simulation.agent import ActionType
from argus.simulation.scenario import BaselineScenario
from argus.llm.conversation_llm import OllamaConversationProvider
from argus.llm.providers.openai_compatible import OpenAICompatibleConversationProvider
from argus.llm.routine_cognition import (
    OllamaRoutineCognitionProvider,
    OpenAICompatibleRoutineCognitionProvider,
)


class SimulationViewer:
    """Inspectable town-scale viewer for adaptive daily cognition."""

    def __init__(
        self,
        scenario: BaselineScenario,
        pixels_per_unit: float = 6.0,
    ) -> None:
        self.scale = pixels_per_unit
        self.paused = True
        self.running = False
        self.speed = 1.0
        self.selected_agent_id: str | None = None
        self._step_in_progress = False
        self._install_scenario(scenario)

        self.root = tk.Tk()
        self.root.title("ARGUS — Adaptive Daily Cognition")
        self.root.minsize(900, 600)
        self.root.configure(bg="#0b1220")
        for pattern, value in (
            ("*Background", "#111827"), ("*Foreground", "#e2e8f0"),
            ("*activeBackground", "#334155"), ("*activeForeground", "#ffffff"),
            ("*selectBackground", "#2563eb"), ("*insertBackground", "#e2e8f0"),
            ("*highlightBackground", "#334155"), ("*Button.relief", "flat"),
            ("*Button.padY", 6), ("*Font", "{Segoe UI} 10"),
        ):
            self.root.option_add(pattern, value)
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TNotebook", background="#0b1220", borderwidth=0)
        style.configure("TNotebook.Tab", background="#1e293b", foreground="#94a3b8", padding=(9, 8))
        style.map("TNotebook.Tab", background=[("selected", "#334155")], foreground=[("selected", "#ffffff")])

        main = tk.PanedWindow(
            self.root,
            orient=tk.HORIZONTAL,
            sashrelief=tk.RAISED,
            sashwidth=6,
        )
        main.pack(fill=tk.BOTH, expand=True)

        map_frame = tk.Frame(main)

        width = int(self.simulation.world.width * self.scale)
        height = int(self.simulation.world.height * self.scale)
        self.canvas = tk.Canvas(
            map_frame,
            width=width,
            height=height,
            background="#111827",
            highlightthickness=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        inspector = tk.Frame(main, width=390)
        inspector.pack_propagate(False)
        main.add(map_frame, stretch="always", minsize=500)
        main.add(inspector, minsize=280)

        tk.Label(inspector, text="ARGUS  /  LIVE SIMULATION", fg="#93c5fd",
                 font=("Segoe UI", 12, "bold"), padx=12, pady=12).pack(anchor=tk.W)
        controls = tk.Frame(inspector, padx=10, pady=6)
        controls.pack(side=tk.BOTTOM, fill=tk.X)
        notebook = ttk.Notebook(inspector)
        notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)
        simulation_tab = tk.Frame(notebook, padx=12, pady=12)
        agent_tab = tk.Frame(notebook, padx=12, pady=12)
        timeline_tab = tk.Frame(notebook, padx=12, pady=12)
        settings_tab = tk.Frame(notebook, padx=12, pady=12)
        for tab, name in ((simulation_tab, "Overview"), (agent_tab, "Agent"),
                          (timeline_tab, "Timeline"), (settings_tab, "Settings")):
            notebook.add(tab, text=name)
        inspector_content = agent_tab

        tk.Label(
            inspector_content,
            text="AGENT INSPECTOR",
            font=("TkDefaultFont", 12, "bold"),
        ).pack(anchor=tk.W)

        self.agent_info = tk.Label(
            inspector_content,
            text="Click an agent to inspect it.",
            justify=tk.LEFT,
            anchor=tk.NW,
            wraplength=310,
        )
        self.agent_info.pack(fill=tk.X, pady=(10, 12))

        inspector_content = timeline_tab
        tk.Label(
            inspector_content,
            text="AGENT ACTIVITY LOG",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(anchor=tk.W)

        thoughts_frame = tk.Frame(inspector_content)
        thoughts_frame.pack(fill=tk.BOTH, expand=True, pady=(6, 12))

        self.thoughts_box = tk.Text(
            thoughts_frame,
            height=16,
            wrap=tk.WORD,
            state=tk.DISABLED,
            relief=tk.FLAT,
            borderwidth=0,
            padx=10,
            pady=8,
            background="#0b1220",
            foreground="#cbd5e1",
        )
        thoughts_scroll = tk.Scrollbar(
            thoughts_frame,
            orient=tk.VERTICAL,
            command=self.thoughts_box.yview,
        )
        self.thoughts_box.configure(yscrollcommand=thoughts_scroll.set)
        self.thoughts_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        thoughts_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        inspector_content = simulation_tab
        tk.Label(
            inspector_content,
            text="SIMULATION OVERVIEW",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(anchor=tk.W)

        self.status = tk.Label(
            inspector_content,
            text="",
            justify=tk.LEFT,
            anchor=tk.NW,
            wraplength=310,
        )
        self.status.pack(fill=tk.X, pady=(8, 12))

        inspector_content = settings_tab
        tk.Label(
            inspector_content,
            text="COGNITION PROVIDER",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(anchor=tk.W)

        self.provider_mode_var = tk.StringVar(value=self._provider_mode)
        provider_mode_menu = tk.OptionMenu(
            inspector_content,
            self.provider_mode_var,
            "Local Ollama",
            "Cloud API",
            command=self._set_provider_mode,
        )
        provider_mode_menu.config(anchor=tk.W)
        provider_mode_menu.pack(fill=tk.X, pady=(6, 4))

        tk.Label(inspector_content, text="Local model").pack(anchor=tk.W)
        model_controls = tk.Frame(inspector_content)
        model_controls.pack(fill=tk.X, pady=(2, 6))
        self.model_var = tk.StringVar(value=self.ollama_provider.model)
        self.model_menu = tk.OptionMenu(
            model_controls,
            self.model_var,
            self.ollama_provider.model,
            command=self._set_model,
        )
        self.model_menu.config(anchor=tk.W)
        self.model_menu.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(
            model_controls,
            text="Refresh",
            command=self._refresh_ollama_models,
        ).pack(side=tk.RIGHT, padx=(4, 0))

        tk.Label(inspector_content, text="Cloud API model").pack(anchor=tk.W)
        api_model_controls = tk.Frame(inspector_content)
        api_model_controls.pack(fill=tk.X, pady=(2, 4))
        self.api_model_var = tk.StringVar(
            value=os.getenv("ARGUS_LLM_API_MODEL", "")
        )
        self.api_model_entry = tk.Entry(
            api_model_controls,
            textvariable=self.api_model_var,
        )
        self.api_model_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(
            api_model_controls,
            text="Apply",
            command=self._apply_api_model,
        ).pack(side=tk.RIGHT, padx=(4, 0))

        self.model_status = tk.Label(
            inspector_content,
            text="Daily cognition and social conversations use this provider. Cloud credentials are read from environment variables.",
            justify=tk.LEFT,
            anchor=tk.W,
            wraplength=310,
        )
        self.model_status.pack(fill=tk.X, pady=(0, 12))

        tk.Label(
            inspector_content,
            text="SPEED",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(anchor=tk.W)

        self.speed_label = tk.Label(inspector_content, text="1.00×")
        self.speed_label.pack(anchor=tk.W)

        self.speed_scale = tk.Scale(
            inspector_content,
            from_=0.25,
            to=4.0,
            resolution=0.25,
            orient=tk.HORIZONTAL,
            command=self._set_speed,
        )
        self.speed_scale.set(self.speed)
        self.speed_scale.pack(fill=tk.X)

        tk.Button(controls, text="Play", command=self.play).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        tk.Button(controls, text="Pause", command=self.pause).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        tk.Button(controls, text="Step", command=self.step).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        tk.Button(
            controls,
            text="Reset",
            command=self.reset,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.map_image = tk.PhotoImage(file=Path(__file__).with_name("village_map.png"))

        self._draw()
        self.root.after(0, self._refresh_ollama_models)

    def _install_scenario(self, scenario: BaselineScenario) -> None:
        selected_model = getattr(
            getattr(self, "ollama_provider", None),
            "model",
            "qwen2.5-coder:7b-instruct",
        )
        # Start with the local model unless the user explicitly switches providers.
        default_mode = "Local Ollama"
        self._provider_mode = getattr(self, "_provider_mode", default_mode)
        self._api_model = getattr(
            self,
            "_api_model",
            os.getenv("ARGUS_LLM_API_MODEL", ""),
        )
        self.scenario = scenario
        self.simulation = scenario.simulation
        route_points = tuple(landmark.position for landmark in scenario.landmarks)
        # Routine execution is cheap; selected situations use the inference backend.
        self.fallback_gateway = ScenarioLLMProvider(route_points, roads=scenario.roads)
        self.gateway = self._build_routine_provider()
        self.ollama_provider = OllamaConversationProvider(model=selected_model)
        self.conversation_provider = self._build_conversation_provider()
        self.scheduler = AdaptiveScheduler(
            self.simulation,
            self.gateway,
            fallback_gateway=self.fallback_gateway,
            routine_executor=ScenarioLLMProvider(route_points, roads=scenario.roads, allow_social=False),
            max_updates_per_tick=1,
            conversation_provider=self.conversation_provider,
        )

    def _build_conversation_provider(self):
        if self._provider_mode == "Cloud API":
            return OpenAICompatibleConversationProvider(model=self._api_model)
        return self.ollama_provider

    def _build_routine_provider(self):
        if self._provider_mode == "Cloud API":
            return OpenAICompatibleRoutineCognitionProvider(model=self._api_model)
        return OllamaRoutineCognitionProvider(
            model=getattr(
                getattr(self, "ollama_provider", None),
                "model",
                "qwen2.5-coder:7b-instruct",
            )
        )

    def _screen(self, x: float, y: float) -> tuple[float, float]:
        return x * self.scale, y * self.scale

    def _set_provider_mode(self, mode: str) -> None:
        """Switch future interactions between local and hosted inference."""
        self._provider_mode = mode
        self.conversation_provider = self._build_conversation_provider()
        self.gateway = self._build_routine_provider()
        self.scheduler.gateway = self.gateway
        self.scheduler.conversation_provider = self.conversation_provider
        if mode == "Cloud API":
            configured = bool(
                os.getenv("ARGUS_LLM_API_KEY")
                and self._api_model
            )
            message = (
                f"Cloud API selected: {self._api_model}. Applies to the next interaction."
                if configured
                else "Cloud API selected. Set ARGUS_LLM_API_KEY and configure a model name."
            )
        else:
            message = f"Local Ollama selected: {self.ollama_provider.model}."
        self.model_status.config(text=message)

    def _set_model(self, model: str) -> None:
        """Apply a locally installed Ollama model to future interactions."""
        selected = model.strip()
        if not selected:
            return
        self.ollama_provider.model = selected
        self.model_var.set(selected)
        if self._provider_mode == "Local Ollama":
            self.gateway = self._build_routine_provider()
            self.scheduler.gateway = self.gateway
            self.model_status.config(text=f"Selected {selected}. Applies to the next cognitive update.")

    def _apply_api_model(self) -> None:
        """Apply the configured hosted model without exposing API credentials."""
        selected = self.api_model_var.get().strip()
        if not selected:
            self.model_status.config(text="Enter a cloud API model name first.")
            return
        self._api_model = selected
        if self._provider_mode == "Cloud API":
            self.conversation_provider = self._build_conversation_provider()
            self.gateway = self._build_routine_provider()
            self.scheduler.gateway = self.gateway
            self.scheduler.conversation_provider = self.conversation_provider
        self.model_status.config(
            text=f"Cloud API model set to {selected}. Applies to the next interaction."
        )

    def _refresh_ollama_models(self) -> None:
        """Discover installed Ollama models without blocking the Tk event loop."""
        self.model_status.config(text="Checking locally installed Ollama models...")

        def fetch_models() -> None:
            models: list[str] = []
            error = None
            try:
                req = request.Request("http://localhost:11434/api/tags")
                with request.urlopen(req, timeout=3.0) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                models = sorted({
                    str(item.get("name") or item.get("model"))
                    for item in payload.get("models", [])
                    if item.get("name") or item.get("model")
                })
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

            try:
                self.root.after(
                    0,
                    lambda: self._update_model_options(models, error),
                )
            except (RuntimeError, tk.TclError):
                # The window may have been closed while discovery was running.
                pass

        threading.Thread(target=fetch_models, daemon=True).start()

    def _update_model_options(
        self,
        models: list[str],
        error: str | None,
    ) -> None:
        """Refresh the model dropdown while retaining the active selection."""
        current = self.ollama_provider.model
        options = list(models)
        if current not in options:
            options.insert(0, current)

        menu = self.model_menu["menu"]
        menu.delete(0, "end")
        for model in options:
            menu.add_command(
                label=model,
                command=lambda selected=model: self._select_model(selected),
            )

        if error:
            self.model_status.config(
                text=f"Could not query Ollama ({error}). Showing the current model."
            )
        elif models:
            self.model_status.config(
                text=f"{len(models)} installed model(s) found. Changes apply to the next interaction."
            )
        else:
            self.model_status.config(
                text="No installed models were reported by Ollama."
            )

    def _select_model(self, model: str) -> None:
        self.model_var.set(model)
        self._set_model(model)

    def _set_speed(self, value: str) -> None:
        self.speed = max(0.25, float(value))
        self.speed_label.config(text=f"{self.speed:.2f}×")

    def _on_canvas_click(self, event: tk.Event) -> None:
        world_x = event.x / self.scale
        world_y = event.y / self.scale
        nearest_id = None
        nearest_distance = float("inf")

        for agent in self.simulation.agents.values():
            dx = agent.position.x - world_x
            dy = agent.position.y - world_y
            distance = (dx * dx + dy * dy) ** 0.5
            if distance < nearest_distance:
                nearest_id = agent.agent_id
                nearest_distance = distance

        if nearest_id is not None and nearest_distance <= 7.0:
            self.selected_agent_id = nearest_id
        else:
            self.selected_agent_id = None
        self._draw()

    def _landmark_name(self, position) -> str:
        if position is None:
            return "None"
        nearest = min(
            self.scenario.landmarks,
            key=lambda landmark: (
                (landmark.position.x - position.x) ** 2
                + (landmark.position.y - position.y) ** 2
            ),
        )
        distance = (
            (nearest.position.x - position.x) ** 2
            + (nearest.position.y - position.y) ** 2
        ) ** 0.5
        return nearest.name if distance <= nearest.radius * 1.5 else (
            f"({position.x:.1f}, {position.y:.1f})"
        )

    def _action_label(self, action) -> str:
        if action is None:
            return "None"
        return action.action_type.value.upper()

    def _agent_draw_positions(self) -> dict[str, tuple[float, float]]:
        """Return visually separated positions without changing simulation state."""
        agents = [agent for agent in self.simulation.agents.values() if agent.active]
        positions: dict[str, tuple[float, float]] = {}
        groups: dict[tuple[int, int], list] = {}
        cell_size = 10.0

        for agent in agents:
            sx, sy = self._screen(agent.position.x, agent.position.y)
            key = (int(sx // cell_size), int(sy // cell_size))
            groups.setdefault(key, []).append(agent)

        for group in groups.values():
            group.sort(key=lambda agent: agent.agent_id)

            if len(group) == 1:
                for agent in group:
                    positions[agent.agent_id] = self._screen(
                        agent.position.x, agent.position.y
                    )
                continue

            screen_positions = [
                self._screen(agent.position.x, agent.position.y)
                for agent in group
            ]
            center_x = sum(point[0] for point in screen_positions) / len(group)
            center_y = sum(point[1] for point in screen_positions) / len(group)
            radius = min(18.0, 7.0 + len(group) * 1.5)

            for index, agent in enumerate(group):
                angle = (2.0 * math.pi * index / len(group)) - math.pi / 2.0
                positions[agent.agent_id] = (
                    center_x + math.cos(angle) * radius,
                    center_y + math.sin(angle) * radius,
                )

        return positions

    def _draw_agent_inspector(self) -> None:
        if self.selected_agent_id is None:
            self.agent_info.config(text="Click an agent to inspect it.")
            self._set_thoughts(["Select an agent to see its timeline."])
            return

        agent = self.simulation.agents.get(self.selected_agent_id)
        if agent is None:
            self.agent_info.config(text="Agent no longer exists.")
            self._set_thoughts(["Agent no longer exists."])
            return

        action = agent.current_action
        nearby_count = 0
        for other in self.simulation.agents.values():
            if other.agent_id == agent.agent_id or not other.active:
                continue
            dx = other.position.x - agent.position.x
            dy = other.position.y - agent.position.y
            if (dx * dx + dy * dy) ** 0.5 <= 10.0:
                nearby_count += 1

        display_name = agent.profile.name if agent.profile else agent.agent_id
        occupation = agent.profile.occupation if agent.profile else "No occupation"

        work_destination = (
            self._landmark_name(agent.profile.work_position)
            if agent.profile is not None and agent.profile.work_position is not None
            else "None"
        )
        current_destination = self._landmark_name(
            agent.travel_destination
            if agent.travel_destination is not None
            else agent.goal.target_position
        )

        text = (
            f"{display_name}\n"
            f"{occupation}\n\n"
            f"WORKPLACE\n"
            f"  {work_destination}\n\n"
            f"POSITION\n"
            f"  ({agent.position.x:.1f}, {agent.position.y:.1f})\n"
            f"  velocity ({agent.velocity.x:.1f}, {agent.velocity.y:.1f})\n\n"
            f"ACTION\n"
            f"  {self._action_label(action)}\n"
            f"  target: {current_destination}\n\n"
            f"ACTIVITY\n"
            f"  {agent.current_activity.value.upper()}\n\n"
            f"GOAL\n"
            f"  {agent.goal.description}\n"
            f"  importance: {agent.goal.importance:.2f}\n\n"
            f"SOCIAL\n"
            f"  connections: {len(agent.social_connections)}\n"
            f"  nearby: {nearby_count}"
        )
        decision = self.scheduler.last_decisions.get(agent.agent_id, {})
        score = decision.get("score", 0.0)
        interval = decision.get("interval", 120)
        priority = "LOW" if score < .25 else "MODERATE" if score < .5 else "HIGH" if score < .75 else "CRITICAL"
        last = decision.get("last_update_tick", -1)
        last_label = str(last) if last >= 0 else "None yet"
        reasons = ", ".join(reason.replace("_", " ") for reason in decision.get("reasons", []))
        text += (
            f"\n\nADAPTIVE SCHEDULER\n"
            f"  Relevance: {score:.3f} ({priority})\n"
            f"  Decision: {decision.get('decision', 'not evaluated')}\n"
            f"  Reason: {reasons or 'none'}\n"
            f"  Eligibility interval: {interval} ticks\n"
            f"  Last cognitive update: {last_label}\n"
            f"  Next eligible tick: {decision.get('next_due_tick', 'n/a')}\n"
            f"  Provider: {decision.get('provider', 'routine / none')}"
        )
        self.agent_info.config(text=text)

        thought_lines = []
        for thought in reversed(agent.thoughts):
            minutes = (6 * 60 + (thought.tick % 720) * 2) % (24 * 60)
            day = thought.tick // 720
            timestamp = f"D{day + 1} {minutes // 60:02d}:{minutes % 60:02d}"
            thought_lines.append(f"{timestamp}  {thought.summary}")
        self._set_thoughts(thought_lines or ["No decisions recorded yet."])

    def _set_thoughts(self, lines: list[str]) -> None:
        """Replace the wrapped thought history without allowing edits."""
        self.thoughts_box.config(state=tk.NORMAL)
        self.thoughts_box.delete("1.0", tk.END)
        for tag, color in (("routine", "#94a3b8"), ("social", "#c4b5fd"),
                           ("scheduler", "#60a5fa"), ("decision", "#86efac"),
                           ("fallback", "#fbbf24")):
            self.thoughts_box.tag_configure(tag, foreground=color, spacing3=8)
        for line in lines:
            tag = ("social" if any(marker in line for marker in ("[Encounter]", "[Interaction]", "[Social decision]", "[LLM conversation]"))
                   else "scheduler" if "[Scheduler]" in line
                   else "fallback" if "fallback" in line.lower()
                   else "decision" if "[PRIMARY" in line or "[Override]" in line
                   else "routine")
            self.thoughts_box.insert(tk.END, line + "\n", tag)
        self.thoughts_box.config(state=tk.DISABLED)

    def _time_of_day(self) -> str:
        """Convert the 720-tick simulation day into a readable clock."""
        minutes = (6 * 60 + (self.simulation.current_tick % 720) * 2) % (24 * 60)
        return f"{minutes // 60:02d}:{minutes % 60:02d}"

    def _draw(self) -> None:
        self.canvas.delete("all")
        current_tick = self.simulation.current_tick

        self.canvas.create_image(0, 0, image=self.map_image, anchor=tk.NW)
        
        for landmark in self.scenario.landmarks:
            x, y = self._screen(landmark.position.x, landmark.position.y)
            label = self.canvas.create_text(x, y + 24, text=landmark.name, fill="#202030")
            box = self.canvas.create_rectangle(
                self.canvas.bbox(label), fill="#f8f8f0", outline="#303040"
            )
            self.canvas.tag_lower(box, label)

        for event in self.simulation.state.events.values():
            if not event.is_active(current_tick):
                continue
            x, y = self._screen(event.position.x, event.position.y)
            self.canvas.create_polygon(
                x,
                y - 10,
                x + 10,
                y,
                x,
                y + 10,
                x - 10,
                y,
                outline="#f59e0b",
                fill="",
                width=2,
            )
            self.canvas.create_text(
                x,
                y - 18,
                text=event.event_type,
                fill="#fbbf24",
            )

            if event.event_type == "road_closure":
                for road in self.scenario.roads:
                    if road.road_id not in event.affected_road_ids:
                        continue
                    x1, y1 = self._screen(road.start.x, road.start.y)
                    x2, y2 = self._screen(road.end.x, road.end.y)
                    self.canvas.create_line(
                        x1, y1, x2, y2,
                        fill="#ef4444",
                        width=5,
                    )
                    self.canvas.create_text(
                        (x1 + x2) / 2,
                        (y1 + y2) / 2,
                        text="X",
                        fill="#fee2e2",
                        font=("TkDefaultFont", 12, "bold"),
                    )

        agent_draw_positions = self._agent_draw_positions()

        for agent in self.simulation.agents.values():
            if not agent.active:
                continue

            x, y = agent_draw_positions[agent.agent_id]
            radius = 6.0
            selected = agent.agent_id == self.selected_agent_id
            decision = self.scheduler.last_decisions.get(agent.agent_id, {})
            score = decision.get("score", 0.0)
            ring = "#22c55e" if score < .25 else "#eab308" if score < .5 else "#f97316" if score < .75 else "#ef4444"
            if decision.get("decision") == "updated":
                ring = "#c084fc"
            self.canvas.create_oval(x-11, y-11, x+11, y+11, outline=ring, width=2)
            if agent.transport_mode.value == "car":
                self.canvas.create_rectangle(
                    x - 5,
                    y - 3,
                    x + 5,
                    y + 3,
                    fill="#f97316",
                    outline="#f8fafc" if selected else "",
                    width=4 if selected else 1,
                )
            else:
                self.canvas.create_oval(
                    x - radius,
                    y - radius,
                    x + radius,
                    y + radius,
                    fill="#60a5fa",
                    outline="#f8fafc" if selected else "",
                    width=4 if selected else 1,
                )

            action = agent.current_action
            if action is not None and action.action_type == ActionType.INTERACT:
                if action.target_agent_id in self.simulation.agents:
                    target = self.simulation.agents[action.target_agent_id]
                    tx, ty = agent_draw_positions.get(
                        target.agent_id,
                        self._screen(target.position.x, target.position.y),
                    )
                    self.canvas.create_line(
                        x,
                        y,
                        tx,
                        ty,
                        fill="#c084fc",
                        width=2,
                    )

        self._draw_agent_inspector()

        debug = getattr(self.scheduler, "last_conversation_debug", {})
        debug_line = ""
        if debug:
            debug_line = (
                f"\nConversation: {debug.get('status', 'unknown')} "
                f"({debug.get('speaker', '?')} -> {debug.get('listener', '?')})"
            )
            if debug.get("error"):
                debug_line += f"\nError: {debug['error']}"

            provider_debug = debug.get("provider_debug", {})
            if (isinstance(provider_debug, dict) and provider_debug.get("total_seconds") is not None and provider_debug.get("model") == self.conversation_provider.model):
                elapsed = provider_debug["total_seconds"]
                rate = provider_debug.get("tokens_per_second")
                model = provider_debug.get("model", self.conversation_provider.model)
                metric_text = f"Last: {model} · {elapsed:.2f}s"
                prompt_tokens = provider_debug.get("prompt_tokens")
                output_tokens = provider_debug.get("generation_tokens")
                if prompt_tokens is not None or output_tokens is not None:
                    metric_text += f" · {prompt_tokens or 0} in / {output_tokens or 0} out"
                if rate is not None:
                    metric_text += f" · {rate} tok/s"
                load_seconds = provider_debug.get("load_seconds")
                if load_seconds is not None:
                    metric_text += f" · load {load_seconds}s"
                self.model_status.config(text=metric_text)

        self.status.config(
            text=(
                f"DAY {current_tick // 720 + 1}   ·   {self._time_of_day()}\n"
                f"Tick {current_tick}\n\nCOGNITIVE ALLOCATION\n"
                f"Simulation {self.simulation.simulation_time:.0f}s\n"
                f"Agents {len(self.simulation.agents)}\n"
                f"Cognitive updates {self.scheduler.total_cognitive_updates}\n"
                f"Decision requests {self.scheduler.total_primary_requests}\n"
                f"Conversation requests {self.scheduler.total_conversation_requests}\n"
                f"\nMAP LEGEND\nGreen / yellow / orange / red: relevance\nPurple: cognitive update\n\n"
                f"Deferred decisions {self.scheduler.total_deferred}\n"
                f"Routine steps {self.scheduler.total_routine_steps}\n"
                f"Fallback updates {self.scheduler.total_fallbacks}"
                f"{debug_line}"
            )
        )


    def step(self) -> None:
        """Run one scheduling tick off the UI thread and redraw on completion."""
        if self._step_in_progress:
            return
        self._step_in_progress = True
        from time import perf_counter
        started = perf_counter()

        def run_scheduler() -> None:
            error = None
            updates = 0
            try:
                updates = self.scheduler.step()
            except Exception as exc:
                error = exc
            elapsed = perf_counter() - started

            def finish_on_ui_thread() -> None:
                self._step_in_progress = False
                if error is not None:
                    print(
                        f"[ARGUS ERROR] tick={self.simulation.current_tick} "
                        f"{type(error).__name__}: {error}",
                        flush=True,
                    )
                    self.model_status.config(
                        text=f"Simulation step failed: {type(error).__name__}: {error}"
                    )
                else:
                    decisions = self.scheduler.last_decisions
                    counts = {
                        name: sum(item.get("decision") == name for item in decisions.values())
                        for name in ("updated", "deferred", "queued", "error")
                    }
                    print(
                        f"[ARGUS TICK] tick={self.simulation.current_tick} "
                        f"updates={updates} deferred={counts['deferred']} "
                        f"queued={counts['queued']} errors={counts['error']} "
                        f"fallback_total={self.scheduler.total_fallbacks} "
                        f"step_seconds={elapsed:.2f}",
                        flush=True,
                    )
                    for agent_id, decision in decisions.items():
                        if decision.get("decision") in {"updated", "error"}:
                            agent = self.simulation.agents.get(agent_id)
                            action = agent.current_action if agent else None
                            action_name = action.action_type.value if action else "none"
                            print(
                                f"[ARGUS AGENT] {agent_id} "
                                f"decision={decision.get('decision')} "
                                f"provider={decision.get('provider', 'n/a')} "
                                f"action={action_name} "
                                f"activity={agent.current_activity.value if agent else 'n/a'} "
                                f"goal={agent.goal.description if agent else 'n/a'} "
                                f"reasons={','.join(decision.get('reasons', []))} "
                                f"primary_error={decision.get('primary_error', '')} "
                                f"error={decision.get('error', '')}",
                                flush=True,
                            )
                self._draw()
                if self.running and not self.paused:
                    delay = max(40, int(500 / self.speed))
                    self.root.after(delay, self._run_frame)

            try:
                self.root.after(0, finish_on_ui_thread)
            except (RuntimeError, tk.TclError):
                self._step_in_progress = False

        threading.Thread(target=run_scheduler, daemon=True).start()

    def play(self) -> None:
        """Start continuous simulation playback."""
        if self.running and not self.paused:
            return
        self.running = True
        self.paused = False
        self._run_frame()

    def pause(self) -> None:
        """Pause continuous simulation playback."""
        self.paused = True
        self.running = False

    def reset(self) -> None:
        """Reset by rebuilding the deterministic scenario."""
        if self._step_in_progress:
            self.model_status.config(
                text="Wait for the current cognitive update to finish before resetting."
            )
            return
        self.running = False
        self.paused = True
        self.selected_agent_id = None
        self._install_scenario(
            create_interaction_scenario()
        )
        self._draw()

    def _run_frame(self) -> None:
        if not self.running or self.paused or self._step_in_progress:
            return
        self.step()

    def run(self) -> None:
        """Start the viewer event loop."""
        self.root.mainloop()
