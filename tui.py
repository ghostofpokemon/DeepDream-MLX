from textual.app import App, ComposeResult
from textual.containers import Container, VerticalScroll, Horizontal
from textual.widgets import Header, Footer, Button, Input, Select, SelectionList, Label, RichLog, Static, Checkbox
from textual.worker import Worker, WorkerState
from textual import on
from textual.binding import Binding

import os
import subprocess
import sys
import glob

# Try to import deepdream to get model list
try:
    from deepdream import list_models, MODEL_REGISTRY
    MODELS = list_models()
except ImportError:
    MODELS = ["vgg16", "googlenet", "resnet50"] # Fallback
    MODEL_REGISTRY = {}

class DeepDreamApp(App):
    CSS = """
    Screen {
        layout: grid;
        grid-size: 2;
        grid-columns: 1fr 2fr;
    }

    #sidebar {
        height: 100%;
        dock: left;
        border-right: solid $primary;
        padding: 1;
        width: 100%;
        row-span: 2;
    }

    #main_content {
        height: 100%;
        padding: 1;
        width: 100%;
    }

    #log_container {
        height: 1fr;
        border: solid $secondary;
        margin-top: 1;
    }

    .group {
        margin-bottom: 2;
        border: solid $accent;
        padding: 1;
    }

    Label {
        margin-bottom: 1;
    }

    Button {
        width: 100%;
        margin-top: 1;
    }
    """

    BINDINGS = [
        Binding("q", "quit", "Quit"),
    ]

    def compose(self) -> ComposeResult:
        yield Header()
        yield Footer()

        # Sidebar with controls
        with VerticalScroll(id="sidebar"):
            yield Label("[bold]Input Image Path:[/bold]")
            yield Input(placeholder="assets/example_googlenet.jpg", id="input_path", value="assets/example_googlenet.jpg")

            yield Label("[bold]Model:[/bold]")
            yield Select.from_values(MODELS + ["clip (Text Guided)"], allow_blank=False, value=MODELS[0] if MODELS else "googlenet", id="model_select")

            with Container(classes="group", id="layer_group"):
                yield Label("[bold]Layers to Dream (CNN Only):[/bold]")
                yield Label("[dim]Select layers to maximize:[/dim]")
                yield SelectionList(id="layer_select")

            with Container(classes="group", id="clip_group"):
                yield Label("[bold]Text Prompt (CLIP Only):[/bold]")
                yield Input(placeholder="A psychedelic dream of a cyberpunk city", id="text_prompt")

            with Container(classes="group", id="neuron_group"):
                yield Label("[bold]Neuron Viz Channel (Optional):[/bold]")
                yield Input(placeholder="Channel ID (e.g. 15)", id="channel_id")

            yield Button("Start Dreaming", variant="primary", id="dream_btn")

        # Main content area for logs/output
        with VerticalScroll(id="main_content"):
            yield Label("[bold]Dream Log:[/bold]")
            with Container(id="log_container"):
                yield RichLog(id="log", wrap=True, highlight=True, markup=True)

    def on_mount(self) -> None:
        self.query_one("#clip_group").display = False
        self.update_layers_list(self.query_one("#model_select").value)

    @on(Select.Changed, "#model_select")
    def on_model_changed(self, event: Select.Changed) -> None:
        model = str(event.value)
        if model.startswith("clip"):
            self.query_one("#layer_group").display = False
            self.query_one("#neuron_group").display = False
            self.query_one("#clip_group").display = True
        else:
            self.query_one("#layer_group").display = True
            self.query_one("#neuron_group").display = True
            self.query_one("#clip_group").display = False
            self.update_layers_list(model)

    def update_layers_list(self, model_name: str) -> None:
        layer_list = self.query_one("#layer_select")
        layer_list.clear_options()

        if model_name in MODEL_REGISTRY:
            defaults = MODEL_REGISTRY[model_name]["default_layers"]
            # We only know defaults. To get all, we'd need to inspect model.
            # For now, just add defaults as selected options.
            # And maybe add a few common ones if known?
            # Or just list defaults.
            for layer in defaults:
                layer_list.add_option((layer, layer))
                layer_list.select(layer)
        else:
            # Unknown model?
            pass

    @on(Button.Pressed, "#dream_btn")
    def on_dream_pressed(self) -> None:
        self.run_dream()

    def run_dream(self) -> None:
        log = self.query_one(RichLog)
        log.write("[bold yellow]Starting Dream Process...[/bold yellow]")

        # Build command
        input_path = self.query_one("#input_path").value
        model = self.query_one("#model_select").value

        cmd = [sys.executable, "dream.py", "--input", input_path]

        if str(model).startswith("clip"):
            prompt = self.query_one("#text_prompt").value
            if not prompt:
                log.write("[bold red]Error: Text prompt required for CLIP.[/bold red]")
                return
            cmd.extend(["--text", prompt])
        else:
            cmd.extend(["--model", str(model)])

            # Layers
            selected_layers = self.query_one("#layer_select").selected
            if selected_layers:
                cmd.append("--layers")
                cmd.extend(selected_layers)

            # Channel
            channel = self.query_one("#channel_id").value
            if channel:
                cmd.extend(["--channel", channel])

        log.write(f"[dim]Command: {' '.join(cmd)}[/dim]")

        self.run_worker(self.dream_worker(cmd), exclusive=True, group="dream")

    async def dream_worker(self, cmd: list) -> None:
        log = self.query_one(RichLog)

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=os.environ.copy()
        )

        while True:
            line = process.stdout.readline()
            if not line:
                break
            log.write(line.strip())

        process.wait()
        if process.returncode == 0:
            log.write("[bold green]Dream Complete![/bold green]")
        else:
            log.write(f"[bold red]Dream Failed with code {process.returncode}[/bold red]")

if __name__ == "__main__":
    app = DeepDreamApp()
    app.run()
