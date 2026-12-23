"""Interactive Tkinter viewer for the ARGUS town simulation."""

from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import threading
import tkinter as tk
from tkinter import ttk
from urllib import request
from pathlib import Path

from PIL import Image, ImageDraw, ImageTk

from argus.llm.demo import ScenarioLLMProvider
from argus.scheduling.adaptive import AdaptiveScheduler
from argus.scheduling.everyday import EVENT_PRESETS, activate_village_event
from argus.simulation.agent import ActionType
from argus.simulation.scenario import BaselineScenario, create_interaction_scenario
from argus.llm.conversation_llm import OllamaConversationProvider
from argus.llm.providers.openai_compatible import OpenAICompatibleConversationProvider
from argus.llm.routine_cognition import (
    OllamaRoutineCognitionProvider,
    OpenAICompatibleRoutineCognitionProvider,
)


BG, CARD, INK, MUTED, LINE = "#eef1ee", "#ffffff", "#1d2b30", "#66767a", "#dbe2de"
ACCENT, ACCENT_DARK, VIOLET, GRASS = "#1f7069", "#175751", "#7c4dce", "#86cc62"
FONT = "Segoe UI"


def relevance_style(score: float) -> tuple[str, str]:
    """Return the colour and priority word for a relevance score."""
    if score < .25:
        return "#2e8b57", "Low"
    if score < .5:
        return "#b7860b", "Moderate"
    if score < .75:
        return "#d9661f", "High"
    return "#c93a3a", "Critical"


def enable_high_dpi() -> None:
    """Stop Windows from bitmap-stretching (blurring) the window."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass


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

        enable_high_dpi()
        self.root = tk.Tk()
        self.root.title("ARGUS — Adaptive Daily Cognition")
        self.ui = max(1.0, self.root.winfo_fpixels("1i") / 96.0)
        self.root.minsize(self._px(1000), self._px(650))
        self.root.geometry(f"{self._px(1280)}x{self._px(760)}")
        self.root.configure(bg=BG)
        self.root.option_add("*Font", f"{{{FONT}}} 10")
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("Vertical.TScrollbar", background=LINE, troughcolor=BG,
                        bordercolor=BG, arrowcolor=MUTED, lightcolor=LINE, darkcolor=LINE)

        self._map_source = Image.open(
            Path(__file__).with_name("village_map.png")
        ).convert("RGB")
        self._map_size: tuple[int, int] | None = None
        self._map_photo = None
        self._sprites: dict[tuple, ImageTk.PhotoImage] = {}
        self._offset = (0.0, 0.0)

        inspector = tk.Frame(self.root, bg=BG, width=self._px(440))
        inspector.pack(side=tk.RIGHT, fill=tk.Y)
        inspector.pack_propagate(False)

        self.canvas = tk.Canvas(
            self.root,
            width=int(self.simulation.world.width * self.scale),
            height=int(self.simulation.world.height * self.scale),
            background=GRASS,
            highlightthickness=0,
        )
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<Configure>", lambda _event: self._draw())

        self._build_panel(inspector)
        self._maximize()
        self._draw()
        self.root.after(0, self._refresh_ollama_models)

    def _px(self, value: float) -> int:
        return int(round(value * self.ui))

    def _maximize(self) -> None:
        try:
            self.root.state("zoomed")  # Windows
        except tk.TclError:
            try:
                self.root.attributes("-zoomed", True)  # Linux
            except tk.TclError:
                self.root.geometry(
                    f"{self.root.winfo_screenwidth()}x{self.root.winfo_screenheight()}+0+0"
                )

    def _label(self, parent, text="", size=10, color=INK, bold=False, **kwargs) -> tk.Label:
        font = (FONT, size, "bold") if bold else (FONT, size)
        kwargs.setdefault("anchor", tk.W)
        kwargs.setdefault("justify", tk.LEFT)
        return tk.Label(parent, text=text, font=font, fg=color, bg=parent["bg"], **kwargs)

    def _card(self, parent, title: str | None = None) -> tk.Frame:
        card = tk.Frame(parent, bg=CARD, padx=self._px(16), pady=self._px(14),
                        highlightthickness=1, highlightbackground=LINE)
        card.pack(fill=tk.X, padx=(self._px(12), self._px(6)), pady=(0, self._px(10)))
        if title:
            self._label(card, title, 12, bold=True).pack(fill=tk.X, pady=(0, self._px(8)))
        return card

    def _button(self, parent, text, command, primary=False) -> tk.Button:
        bg, hover, fg = (ACCENT, ACCENT_DARK, "#ffffff") if primary else (CARD, LINE, INK)
        button = tk.Button(
            parent, text=text, command=command, bg=bg, fg=fg, activebackground=hover,
            activeforeground=fg, relief=tk.FLAT, borderwidth=0, cursor="hand2",
            padx=self._px(10), pady=self._px(7), font=(FONT, 10, "bold"),
            highlightthickness=1, highlightbackground=LINE,
        )
        button.bind("<Enter>", lambda _e: button.config(bg=hover))
        button.bind("<Leave>", lambda _e: button.config(bg=bg))
        return button

    def _fields(self, parent, names, size=10) -> dict[str, tk.Label]:
        grid = tk.Frame(parent, bg=CARD)
        grid.pack(fill=tk.X)
        grid.columnconfigure(1, weight=1)
        values = {}
        for row, name in enumerate(names):
            self._label(grid, name, size, MUTED).grid(
                row=row, column=0, sticky="nw", padx=(0, self._px(12)), pady=1)
            values[name] = self._label(grid, "", size, wraplength=self._px(255))
            values[name].grid(row=row, column=1, sticky="ew", pady=1)
        return values

    def _build_panel(self, inspector: tk.Frame) -> None:
        controls = tk.Frame(inspector, bg=BG, padx=self._px(12), pady=self._px(10))
        controls.pack(side=tk.BOTTOM, fill=tk.X)
        for text, command in (("Play", self.play), ("Pause", self.pause),
                              ("Step", self.step), ("Reset", self.reset)):
            self._button(controls, text, command, primary=text == "Play").pack(
                side=tk.LEFT, fill=tk.X, expand=True, padx=2)

        # One scrollable column holds every section.
        scroller = tk.Canvas(inspector, bg=BG, highlightthickness=0)
        bar = ttk.Scrollbar(inspector, orient=tk.VERTICAL, command=scroller.yview)
        scroller.configure(yscrollcommand=bar.set)
        bar.pack(side=tk.RIGHT, fill=tk.Y)
        scroller.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        body = tk.Frame(scroller, bg=BG)
        window = scroller.create_window(0, 0, window=body, anchor=tk.NW)
        body.bind("<Configure>",
                  lambda _e: scroller.configure(scrollregion=scroller.bbox("all")))
        scroller.bind("<Configure>",
                      lambda e: scroller.itemconfigure(window, width=e.width))

        def on_wheel(event) -> None:
            widget = str(event.widget)
            if not widget.startswith(str(inspector)) or isinstance(event.widget, tk.Text):
                return
            up = event.num == 4 or getattr(event, "delta", 0) > 0
            scroller.yview_scroll(-3 if up else 3, "units")

        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.root.bind_all(sequence, on_wheel)
        scroller.configure(yscrollincrement=self._px(16))
        tk.Frame(body, bg=BG, height=self._px(12)).pack()

        # Clock and run state
        card = self._card(body)
        top = tk.Frame(card, bg=CARD)
        top.pack(fill=tk.X)
        self.clock_label = self._label(top, "", 30, bold=True)
        self.clock_label.pack(side=tk.LEFT)
        self.state_pill = tk.Label(top, font=(FONT, 10, "bold"), fg="#ffffff",
                                   padx=self._px(10), pady=self._px(3))
        self.state_pill.pack(side=tk.RIGHT)
        self.day_label = self._label(card, "", 10, MUTED)
        self.day_label.pack(fill=tk.X)

        # Manual scenario controls: inject actual world events, not model answers.
        card = self._card(body, "Village events · manual only")
        row = tk.Frame(card, bg=CARD)
        row.pack(fill=tk.X)
        for event_type, (label, _, _) in EVENT_PRESETS.items():
            self._button(row, label, lambda key=event_type: self._inject_event(key)).pack(
                side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        self.event_status = self._label(card, "No active events · No rain", 9, MUTED, wraplength=self._px(370))
        self.event_status.pack(fill=tk.X, pady=(self._px(6), 0))

        # Selected resident
        card = self._card(body)
        chips = tk.Frame(card, bg=CARD)
        chips.pack(fill=tk.X, pady=(0, self._px(10)))
        self.agent_chips = {}
        for agent in self.simulation.agents.values():
            name = agent.profile.name if agent.profile else agent.agent_id
            chip = tk.Button(chips, text=name, relief=tk.FLAT, borderwidth=0, cursor="hand2",
                             padx=self._px(12), pady=self._px(3),
                             command=lambda key=agent.agent_id: self._select_agent(key))
            chip.pack(side=tk.LEFT, padx=(0, self._px(6)))
            self.agent_chips[agent.agent_id] = chip
        self.agent_name = self._label(card, "", 18, bold=True)
        self.agent_name.pack(fill=tk.X)
        self.agent_subtitle = self._label(card, "", 10, MUTED, wraplength=self._px(370))
        self.agent_subtitle.pack(fill=tk.X)

        self.agent_details = tk.Frame(card, bg=CARD)
        score_row = tk.Frame(self.agent_details, bg=CARD)
        score_row.pack(fill=tk.X, pady=(self._px(10), 0))
        self.score_label = self._label(score_row, "", 28, bold=True)
        self.score_label.pack(side=tk.LEFT)
        self.priority_label = self._label(score_row, "", 11, bold=True)
        self.priority_label.pack(side=tk.LEFT, padx=self._px(10))
        self.decision_pill = tk.Label(score_row, font=(FONT, 10, "bold"),
                                      padx=self._px(10), pady=self._px(3))
        self.decision_pill.pack(side=tk.RIGHT)
        self.score_bar = tk.Canvas(self.agent_details, height=self._px(8), bg=LINE,
                                   highlightthickness=0)
        self.score_bar.pack(fill=tk.X, pady=(self._px(2), self._px(12)))
        self.main_fields = self._fields(
            self.agent_details, ("Doing", "Heading to", "Goal", "Why"), 11)
        tk.Frame(self.agent_details, bg=LINE, height=1).pack(fill=tk.X, pady=self._px(10))
        self.detail_fields = self._fields(
            self.agent_details,
            ("Workplace", "Position", "Social", "Scheduling", "Provider"), 9)

        # Population-wide numbers
        card = self._card(body, "Cognitive allocation")
        tiles = tk.Frame(card, bg=CARD)
        tiles.pack(fill=tk.X)
        self.stat_values = {}
        for column, (key, title, color) in enumerate((
            ("updates", "Updates", VIOLET), ("deferred", "Deferred", INK),
            ("talks", "Conversations", INK), ("fallbacks", "Fallbacks", INK),
        )):
            tiles.columnconfigure(column, weight=1, uniform="tile")
            self.stat_values[key] = self._label(tiles, "0", 22, color, bold=True,
                                                anchor=tk.CENTER)
            self.stat_values[key].grid(row=0, column=column, sticky="ew")
            self._label(tiles, title, 9, MUTED, anchor=tk.CENTER).grid(
                row=1, column=column, sticky="ew")
        self.status = self._label(card, "", 9, MUTED, wraplength=self._px(370))
        self.status.pack(fill=tk.X, pady=(self._px(10), 0))

        # Timeline of the selected resident
        card = self._card(body, "Activity log")
        frame = tk.Frame(card, bg=CARD)
        frame.pack(fill=tk.X)
        self.thoughts_box = tk.Text(
            frame, height=12, width=10, wrap=tk.WORD, state=tk.DISABLED, relief=tk.FLAT,
            borderwidth=0, background=CARD, foreground=INK, font=(FONT, 9),
            highlightthickness=0)
        scroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=self.thoughts_box.yview)
        self.thoughts_box.configure(yscrollcommand=scroll.set)
        self.thoughts_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self._shown_thoughts: list[str] | None = None

        self._build_settings(self._card(body, "Settings"))

    def _build_settings(self, card: tk.Frame) -> None:
        def style_menu(menu: tk.OptionMenu) -> None:
            menu.config(anchor=tk.W, bg=BG, fg=INK, activebackground=LINE, relief=tk.FLAT,
                        highlightthickness=0, padx=self._px(8), pady=self._px(4))

        def heading(text: str) -> None:
            self._label(card, text, 9, MUTED).pack(fill=tk.X, pady=(self._px(6), 2))

        heading("Cognition provider")
        self.provider_mode_var = tk.StringVar(value=self._provider_mode)
        menu = tk.OptionMenu(card, self.provider_mode_var, "Local Ollama", "Cloud API",
                             command=self._set_provider_mode)
        style_menu(menu)
        menu.pack(fill=tk.X)

        heading("Local model")
        row = tk.Frame(card, bg=CARD)
        row.pack(fill=tk.X)
        self.model_var = tk.StringVar(value=self.ollama_provider.model)
        self.model_menu = tk.OptionMenu(row, self.model_var, self.ollama_provider.model,
                                        command=self._set_model)
        style_menu(self.model_menu)
        self.model_menu.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._button(row, "Refresh", self._refresh_ollama_models).pack(
            side=tk.RIGHT, padx=(self._px(6), 0))

        heading("Cloud API model")
        row = tk.Frame(card, bg=CARD)
        row.pack(fill=tk.X)
        self.api_model_var = tk.StringVar(value=os.getenv("ARGUS_LLM_API_MODEL", ""))
        self.api_model_entry = tk.Entry(
            row, textvariable=self.api_model_var, relief=tk.FLAT, bg=BG, fg=INK,
            insertbackground=INK)
        self.api_model_entry.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._button(row, "Apply", self._apply_api_model).pack(
            side=tk.RIGHT, padx=(self._px(6), 0))

        self.model_status = self._label(
            card,
            "Daily cognition and social conversations use this provider. "
            "Cloud credentials are read from environment variables.",
            9, MUTED, wraplength=self._px(370))
        self.model_status.pack(fill=tk.X, pady=self._px(6))

        heading("Simulation speed")
        self.speed_label = self._label(card, "1.00×", 11, bold=True)
        self.speed_label.pack(fill=tk.X)
        self.speed_scale = tk.Scale(
            card, from_=0.25, to=4.0, resolution=0.25, orient=tk.HORIZONTAL,
            showvalue=False, command=self._set_speed, bg=ACCENT, troughcolor=LINE,
            activebackground=ACCENT_DARK, highlightthickness=0, borderwidth=0,
            sliderrelief=tk.FLAT, width=self._px(10))
        self.speed_scale.set(self.speed)
        self.speed_scale.pack(fill=tk.X)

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
            demo_social=True,  # Demo policy: initiate every eligible encounter.
            decision_landmarks=scenario.landmarks,
            conversation_provider=self.conversation_provider,
        )

    def _inject_event(self, event_type: str) -> None:
        """Only mutate the world when the synchronous inference step is idle."""
        if self._step_in_progress:
            self.event_status.config(text="Wait for the current decision, then try again.")
            return
        event = activate_village_event(self.simulation, event_type, self.scenario.landmarks)
        if event is None:
            self.event_status.config(text="That event is already active.")
            return
        print(f"[ARGUS WORLD EVENT] {event.event_type} start={event.start_tick} end={event.end_tick}", flush=True)
        self._draw()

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
        return (x * self.scale + self._offset[0],
                y * self.scale + self._offset[1])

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
        positions = self._agent_draw_positions()
        nearest_id = min(
            positions,
            key=lambda key: math.hypot(positions[key][0] - event.x,
                                       positions[key][1] - event.y),
            default=None,
        )
        if nearest_id is not None:
            x, y = positions[nearest_id]
            if math.hypot(x - event.x, y - event.y) > self._px(24):
                nearest_id = None
        self.selected_agent_id = nearest_id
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
            radius = self._px(min(26.0, 12.0 + len(group) * 2.0))

            for index, agent in enumerate(group):
                angle = (2.0 * math.pi * index / len(group)) - math.pi / 2.0
                positions[agent.agent_id] = (
                    center_x + math.cos(angle) * radius,
                    center_y + math.sin(angle) * radius,
                )

        return positions

    def _time_of_day(self) -> str:
        """Convert the 720-tick simulation day into a readable clock."""
        minutes = (6 * 60 + (self.simulation.current_tick % 720) * 2) % (24 * 60)
        return f"{minutes // 60:02d}:{minutes % 60:02d}"

    def _fit_map(self) -> None:
        """Scale the map to the canvas, keeping its proportions and centring it."""
        world = self.simulation.world
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if width < 50 or height < 50:  # not laid out yet
            width = int(self.canvas["width"])
            height = int(self.canvas["height"])
        self.scale = min(width / world.width, height / world.height)
        size = (int(world.width * self.scale), int(world.height * self.scale))
        self._offset = ((width - size[0]) / 2, (height - size[1]) / 2)
        if size != self._map_size:
            self._map_size = size
            self._map_photo = ImageTk.PhotoImage(
                self._map_source.resize(size, Image.LANCZOS))

    def _sprite(self, ring: str, selected: bool, car: bool) -> ImageTk.PhotoImage:
        """Anti-aliased agent marker, drawn at 4x and downsampled."""
        size = self._px(38)
        key = (ring, selected, car, size)
        if key not in self._sprites:
            n = size * 4
            image = Image.new("RGBA", (n, n), (0, 0, 0, 0))
            draw = ImageDraw.Draw(image)

            def box(inset: float, dy: float = 0) -> list[float]:
                return [n * inset, n * (inset + dy), n * (1 - inset), n * (1 - inset + dy)]

            draw.ellipse(box(.08, .05), fill=(0, 0, 0, 60))
            if selected:
                draw.ellipse(box(.01), fill=INK)
            draw.ellipse(box(.08), fill=ring)
            draw.ellipse(box(.19), fill="#ffffff")
            fill = "#e8772e" if car else "#2f6fdb"
            if car:
                draw.rounded_rectangle(
                    [n * .28, n * .38, n * .72, n * .62], radius=n * .07, fill=fill)
            else:
                draw.ellipse(box(.25), fill=fill)
            self._sprites[key] = ImageTk.PhotoImage(
                image.resize((size, size), Image.LANCZOS))
        return self._sprites[key]

    def _tag(self, x: float, y: float, text: str, fill=CARD, color=INK, size=10) -> None:
        """Draw a rounded name tag centred on (x, y)."""
        item = self.canvas.create_text(x, y, text=text, fill=color, font=(FONT, size, "bold"))
        x1, y1, x2, y2 = self.canvas.bbox(item)
        x1, x2, y1, y2 = x1 - self._px(8), x2 + self._px(8), y1 - self._px(2), y2 + self._px(2)
        r = (y2 - y1) / 2
        points = (x1 + r, y1, x1 + r, y1, x2 - r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
                  x2, y2 - r, x2, y2, x2 - r, y2, x2 - r, y2, x1 + r, y2, x1 + r, y2,
                  x1, y2, x1, y2 - r, x1, y1 + r, x1, y1)
        self.canvas.create_polygon(points, smooth=True, fill=fill, outline="")
        self.canvas.tag_raise(item)

    def _draw(self) -> None:
        self._fit_map()
        self.canvas.delete("all")
        current_tick = self.simulation.current_tick
        self.canvas.create_image(*self._offset, image=self._map_photo, anchor=tk.NW)

        for landmark in self.scenario.landmarks:
            x, y = self._screen(landmark.position.x, landmark.position.y)
            # The two houses are close together, so shorten their tags.
            name = landmark.name.replace(" House", "")
            self._tag(x, y + self.scale * 5, name, size=9)

        for event in self.simulation.state.events.values():
            if not event.is_active(current_tick):
                continue
            x, y = self._screen(event.position.x, event.position.y)
            if event.event_type == "road_closure":
                for road in self.scenario.roads:
                    if road.road_id not in event.affected_road_ids:
                        continue
                    self.canvas.create_line(
                        *self._screen(road.start.x, road.start.y),
                        *self._screen(road.end.x, road.end.y),
                        fill="#c93a3a", width=self._px(6), dash=(10, 6))
            if event.event_type == "rain":
                x, y = self._screen(self.simulation.world.width / 2, 4)
            else:
                y -= self._px(26)
            label = EVENT_PRESETS.get(event.event_type, (event.event_type.replace("_", " ").capitalize(),))[0]
            self._tag(x, y, label, fill="#2f6fdb" if event.event_type == "rain" else "#a05a16",
                      color="#ffffff")

        positions = self._agent_draw_positions()
        # Only show a link for a conversation that was actually recorded.
        # Keep it visible briefly after the synchronous inference tick.
        for (first, second), until in tuple(self.scheduler.recent_conversations.items()):
            if current_tick >= until or first not in positions or second not in positions:
                continue
            x1, y1 = positions[first]
            x2, y2 = positions[second]
            self.canvas.create_line(x1, y1, x2, y2, fill=VIOLET,
                                    width=self._px(3), dash=(6, 4))
            self._tag((x1 + x2) / 2, (y1 + y2) / 2 - self._px(28),
                      "Conversation recorded", fill=VIOLET, color="#ffffff", size=9)

        for agent in self.simulation.agents.values():
            if not agent.active:
                continue
            x, y = positions[agent.agent_id]
            decision = self.scheduler.last_decisions.get(agent.agent_id, {})
            ring = relevance_style(decision.get("score", 0.0))[0]
            if decision.get("decision") == "updated":
                ring = VIOLET
            selected = agent.agent_id == self.selected_agent_id
            self.canvas.create_image(x, y, image=self._sprite(
                ring, selected, agent.transport_mode.value == "car"))
            if selected:
                name = agent.profile.name if agent.profile else agent.agent_id
                self._tag(x, y - self._px(30), name, fill=INK, color="#ffffff")

        self._draw_legend()
        self._draw_overview()
        self._draw_agent_inspector()

    def _draw_legend(self) -> None:
        x = self._px(20)
        y = self.canvas.winfo_height() - self._px(22)
        if y < 0:
            return
        items = (("#2e8b57", "Low"), ("#b7860b", "Moderate"), ("#d9661f", "High"),
                 ("#c93a3a", "Critical"), (VIOLET, "Updated"))
        self.canvas.create_rectangle(
            x - self._px(10), y - self._px(14), x + self._px(405), y + self._px(14),
            fill=CARD, outline=LINE)
        for color, text in items:
            r = self._px(5)
            self.canvas.create_oval(x, y - r, x + 2 * r, y + r, fill=color, outline="")
            item = self.canvas.create_text(
                x + self._px(15), y, text=text, anchor=tk.W, fill=INK, font=(FONT, 9))
            x = self.canvas.bbox(item)[2] + self._px(16)

    def _draw_overview(self) -> None:
        tick = self.simulation.current_tick
        scheduler = self.scheduler
        active_events = [f"{EVENT_PRESETS.get(e.event_type, (e.event_type,))[0]} "
                         f"({(e.end_tick - tick + 1) * 2} min left)"
                         for e in self.simulation.state.events.values() if e.is_active(tick)]
        if active_events and not any(e.event_type == "rain" and e.is_active(tick)
                                     for e in self.simulation.state.events.values()):
            active_events.insert(0, "No rain")
        self.event_status.config(text=" · ".join(active_events) or "No active events · No rain")
        self.clock_label.config(text=self._time_of_day())
        self.day_label.config(text=(
            f"Day {tick // 720 + 1}, tick {tick}, "
            f"{self.simulation.simulation_time:.0f} s simulated"))
        running = self.running and not self.paused
        self.state_pill.config(text="Thinking" if self._step_in_progress else "Running" if running else "Paused",
                               bg=ACCENT if running else MUTED)
        for key, value in (("updates", scheduler.total_cognitive_updates),
                           ("deferred", scheduler.total_deferred),
                           ("talks", scheduler.total_conversations),
                           ("fallbacks", scheduler.total_fallbacks)):
            self.stat_values[key].config(text=str(value))
        self.stat_values["fallbacks"].config(
            fg="#d9661f" if scheduler.total_fallbacks else INK)

        text = (f"{len(self.simulation.agents)} agents, "
                f"{scheduler.total_primary_requests} decision requests, "
                f"{scheduler.total_routine_steps} routine steps, "
                f"{scheduler.total_conversation_requests} conversation requests"
                f"\nEveryday reasoning: {scheduler.total_daily_choices} choices / "
                f"{scheduler.total_daily_requests} requests"
                f"\nSocial initiation: {'demo policy (100% eligible encounters)' if scheduler.demo_social else 'LLM decision'}")
        if scheduler.last_daily_choice:
            text += f"\nLast daily choice: {scheduler.last_daily_choice}"
        debug = getattr(scheduler, "last_conversation_debug", {})
        if debug:
            text += (f"\nLast conversation: {debug.get('status', 'unknown')} "
                     f"({debug.get('speaker', '?')} to {debug.get('listener', '?')})")
            if debug.get("error"):
                text += f"\nError: {debug['error']}"
            info = debug.get("provider_debug", {})
            if (isinstance(info, dict) and info.get("total_seconds") is not None
                    and info.get("model") == self.conversation_provider.model):
                text += f"\n{info['model']}: {info['total_seconds']:.2f} s"
                if info.get("prompt_tokens") is not None or info.get("generation_tokens") is not None:
                    text += (f", {info.get('prompt_tokens') or 0} tokens in, "
                             f"{info.get('generation_tokens') or 0} out")
                if info.get("tokens_per_second") is not None:
                    text += f", {info['tokens_per_second']} tok/s"
                if info.get("load_seconds") is not None:
                    text += f", load {info['load_seconds']} s"
        self.status.config(text=text)

    def _select_agent(self, agent_id: str) -> None:
        self.selected_agent_id = agent_id
        self._draw()

    def _draw_agent_inspector(self) -> None:
        for agent_id, chip in self.agent_chips.items():
            active = agent_id == self.selected_agent_id
            chip.config(bg=INK if active else BG, fg="#ffffff" if active else INK,
                        activebackground=ACCENT, activeforeground="#ffffff")

        agent = self.simulation.agents.get(self.selected_agent_id)
        if agent is None:
            self.agent_name.config(text="No resident selected")
            self.agent_subtitle.config(text="Pick a name above or click a marker on the map.")
            self.agent_details.pack_forget()
            self._set_thoughts(["Select a resident to see their timeline."])
            return

        profile = agent.profile
        self.agent_name.config(text=profile.name if profile else agent.agent_id)
        self.agent_subtitle.config(text=profile.occupation if profile else "No occupation")
        self.agent_details.pack(fill=tk.X)

        decision = self.scheduler.last_decisions.get(agent.agent_id, {})
        score = decision.get("score", 0.0)
        color, priority = relevance_style(score)
        self.score_label.config(text=f"{score:.2f}", fg=color)
        self.priority_label.config(text=f"{priority}\nrelevance", fg=color)
        outcome = decision.get("decision", "not evaluated")
        updated = outcome == "updated"
        self.decision_pill.config(text=outcome.capitalize(),
                                  bg=VIOLET if updated else BG,
                                  fg="#ffffff" if updated else INK)
        self.score_bar.delete("all")
        self.score_bar.update_idletasks()
        self.score_bar.create_rectangle(
            0, 0, self.score_bar.winfo_width() * min(score, 1.0), self._px(8),
            fill=color, outline="")

        destination = self._landmark_name(
            agent.travel_destination if agent.travel_destination is not None
            else agent.goal.target_position)
        reasons = ", ".join(r.replace("_", " ") for r in decision.get("reasons", []))
        action = (agent.current_action.action_type.value.capitalize()
                  if agent.current_action else "No action")
        for name, value in (
            ("Doing", f"{action} ({agent.current_activity.value})"),
            ("Heading to", destination),
            ("Goal", f"{agent.goal.description} (importance {agent.goal.importance:.2f})"),
            ("Why", reasons or "No trigger"),
        ):
            self.main_fields[name].config(text=value)

        nearby = sum(
            1 for other in self.simulation.agents.values()
            if other.agent_id != agent.agent_id and other.active
            and math.hypot(other.position.x - agent.position.x,
                           other.position.y - agent.position.y) <= 10.0)
        work = (self._landmark_name(profile.work_position)
                if profile and profile.work_position is not None else "None")
        last = decision.get("last_update_tick", -1)
        for name, value in (
            ("Workplace", work),
            ("Position", f"({agent.position.x:.1f}, {agent.position.y:.1f}), velocity "
                         f"({agent.velocity.x:.1f}, {agent.velocity.y:.1f})"),
            ("Social", f"{len(agent.social_connections)} connections, {nearby} nearby"),
            ("Scheduling", f"Cooldown: {decision.get('interval', 120)} ticks; urgent triggers bypass. Last: "
                           f"{last if last >= 0 else 'none yet'}. "
                           f"Next: {decision.get('next_due_tick', 'n/a')}"),
            ("Provider", str(decision.get("provider", "routine / none"))),
        ):
            self.detail_fields[name].config(text=value)

        lines = []
        conversation_ticks = {
            thought.tick for thought in agent.thoughts
            if thought.summary.startswith(("[LLM conversation]", "[Fallback conversation]"))
        }
        for thought in reversed(agent.thoughts):
            summary = thought.summary
            if thought.tick in conversation_ticks:
                if summary.startswith(("[Encounter]", "[Memory stored]",
                                       "[DEMO_POLICY decision]")):
                    continue
                if summary.startswith("[Interaction] Started conversation"):
                    continue
                if summary.startswith("[Social decision]") and (
                    "initiated a conversation" in summary or "chose to interact" in summary
                ):
                    continue
                if summary.startswith("[PRIMARY decision]") and summary.endswith("chooses to interact."):
                    continue
            summary = summary.replace("[Memory retrieval]", "[Memory recall]", 1)
            minutes = (6 * 60 + (thought.tick % 720) * 2) % (24 * 60)
            lines.append(f"D{thought.tick // 720 + 1} {minutes // 60:02d}:{minutes % 60:02d}  "
                         f"{summary}")
        self._set_thoughts(lines or ["No decisions recorded yet."])

    def _set_thoughts(self, lines: list[str]) -> None:
        """Replace the thought history, keeping the scroll position when unchanged."""
        if lines == self._shown_thoughts:
            return
        self._shown_thoughts = list(lines)
        self.thoughts_box.config(state=tk.NORMAL)
        self.thoughts_box.delete("1.0", tk.END)
        for tag, color in (("routine", MUTED), ("social", VIOLET), ("scheduler", "#2f6fdb"),
                           ("decision", "#2e8b57"), ("fallback", "#b7600b")):
            self.thoughts_box.tag_configure(tag, foreground=color, spacing3=self._px(7))
        for line in lines:
            tag = ("fallback" if "fallback" in line.lower()
                   else "social" if any(m in line for m in (
                       "[Encounter]", "[Interaction]", "[Social decision]", "[LLM conversation]", "[Memory recall]", "[Memory context]"))
                   else "scheduler" if "[Scheduler]" in line
                   else "decision" if any(m in line for m in ("[PRIMARY", "[Override]", "[LLM choice]", "[Plan]"))
                   else "routine")
            self.thoughts_box.insert(tk.END, line + "\n", tag)
        self.thoughts_box.config(state=tk.DISABLED)

    def step(self) -> None:
        """Run one scheduling tick off the UI thread and redraw on completion."""
        if self._step_in_progress:
            return
        self._step_in_progress = True
        self.state_pill.config(text="Stepping", bg=VIOLET)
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
        self._draw()
        self._run_frame()

    def pause(self) -> None:
        """Pause continuous simulation playback."""
        self.paused = True
        self.running = False
        self._draw()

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
