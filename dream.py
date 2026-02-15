import argparse
import os
import sys
import time
from datetime import datetime

from PIL import Image
import numpy as np

# Need to import CLIP stuff
try:
    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from deepdream.models.clip import CLIPModel, CLIPTokenizer
    from deepdream import resize_bilinear
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False
    # If MLX is missing, deepdream import below might fail too, but we handle it gracefully

from deepdream import list_models, load_image, run_dream, deepdream, MODEL_REGISTRY, VGG_PRESETS
from deepdream.term_image import print_image
from rich.console import Console
from rich.theme import Theme

custom_theme = Theme({
    "info": "cyan",
    "warning": "magenta",
    "danger": "bold red",
    "success": "bold green",
    "title": "bold purple",
    "highlight": "bold pink1",
})
console = Console(theme=custom_theme)


def parse_args():
    p = argparse.ArgumentParser(description="DeepDream with MLX (Compiled)")
    p.add_argument("--input", required=True, help="Input image path")
    p.add_argument("--output", help="Output image path (optional)")
    p.add_argument("--guide", help="Guide image for guided dreaming")
    p.add_argument("--text", help="Text prompt for CLIP-guided dreaming")
    p.add_argument("--channel", help="Channel index (or layer:channel) for neuron visualization")

    p.add_argument(
        "--width",
        type=int,
        default=None,
        help="Resize input to width (maintains aspect ratio)",
    )
    p.add_argument(
        "--img_width", type=int, help="Alias for --width", dest="width"
    )  # Alias

    model_choices = list_models()
    p.add_argument(
        "--model",
        choices=model_choices + ["all"],
        default=model_choices[0],
        help="Model to use. 'all' runs all models.",
    )
    p.add_argument("--preset", choices=["nb14", "nb20", "nb28"], help="VGG16 presets")

    p.add_argument("--layers", nargs="+", help="Layers to maximize")
    p.add_argument(
        "--steps", type=int, default=10, help="Gradient ascent steps per octave"
    )
    p.add_argument("--lr", type=float, default=0.09, help="Learning rate (step size)")

    p.add_argument("--octaves", type=int, default=4, help="Number of image octaves")
    p.add_argument(
        "--pyramid_size", type=int, dest="octaves", help="Alias for --octaves"
    )  # Alias

    p.add_argument("--scale", type=float, default=1.8, help="Octave scale factor")
    p.add_argument(
        "--pyramid_ratio", type=float, dest="scale", help="Alias for --scale"
    )  # Alias
    p.add_argument(
        "--octave_scale", type=float, dest="scale", help="Alias for --scale"
    )  # Alias

    p.add_argument("--jitter", type=int, default=32, help="Jitter amount (pixels)")

    p.add_argument(
        "--smoothing", type=float, default=0.5, help="Gradient smoothing strength"
    )
    p.add_argument(
        "--smoothing_coefficient",
        type=float,
        dest="smoothing",
        help="Alias for --smoothing",
    )  # Alias

    p.add_argument("--weights", help="Custom weights path")

    return p.parse_args()


def save_result(dreamed, args, model_name, start_timestamp, start_time):
    elapsed = time.time() - start_time
    if args.output:
        out_path = args.output
    else:
        base_name = os.path.splitext(os.path.basename(args.input))[0]
        formatted_time = f"{elapsed:.2f}s"
        formatted_date = start_timestamp.strftime("%m%d")
        formatted_timestamp = start_timestamp.strftime("%H%M%S")
        out_path = f"{base_name}_dream_{model_name}_{formatted_time}_{formatted_date}_{formatted_timestamp}.jpg"

    Image.fromarray(dreamed).save(out_path)
    console.print(f"[success]Saved {out_path}[/success]")

    # Print inline image if compatible terminal
    if sys.stdout.isatty():
        print_image(out_path)


def run_dream_clip(args, img_np):
    if not CLIP_AVAILABLE:
        console.print("[bold red]Error: CLIP dependencies missing or MLX not found.[/bold red]")
        sys.exit(1)

    console.print(f"[bold cyan]--- Running CLIP Dream with prompt: [white]'{args.text}'[/white] ---[/bold cyan]")

    model_id = "mlx-community/clip-vit-base-patch32"
    console.print(f"[dim]Loading {model_id}...[/dim]")
    try:
        model_dir = snapshot_download(repo_id=model_id)
        model = CLIPModel.from_pretrained(model_dir)
        tokenizer = CLIPTokenizer.from_pretrained(model_dir)
    except Exception as e:
        console.print(f"[bold red]Failed to load CLIP model: {e}[/bold red]")
        sys.exit(1)

    # Tokenize text
    console.print("[dim]Computing text embeddings...[/dim]")
    tokens = tokenizer([args.text])
    text_features = model.get_text_features(tokens)
    # Normalize text features
    text_features = text_features / (mx.linalg.norm(text_features, axis=-1, keepdims=True) + 1e-6)

    start_time = time.time()
    start_timestamp = datetime.now()

    # Define loss function
    def clip_loss_func(mdl, x):
        # Resize to 224x224 for CLIP
        x_resized = resize_bilinear(x, 224, 224)

        # Compute image features
        image_features = mdl.get_image_features(x_resized)
        image_features = image_features / (mx.linalg.norm(image_features, axis=-1, keepdims=True) + 1e-6)

        # Cosine similarity
        similarity = mx.sum(image_features * text_features, axis=-1)
        return mx.mean(similarity)

    # Run DeepDream
    dreamed = deepdream(
        model, # Pass CLIP model
        img_np,
        layers=None,
        steps=args.steps,
        lr=args.lr,
        num_octaves=args.octaves,
        scale=args.scale,
        jitter=args.jitter,
        smoothing=args.smoothing,
        guide_img_np=None,
        custom_loss_func=clip_loss_func
    )

    save_result(dreamed, args, "clip", start_timestamp, start_time)


def run_dream_for_model(model_name, args, img_np):
    console.print(f"[bold cyan]--- Running DeepDream with [white]{model_name}[/white] ---[/bold cyan]")
    if args.preset and model_name not in ("vgg16", "vgg19"):
        raise ValueError(f"Presets only supported for VGG models, not '{model_name}'")

    guide_np = load_image(args.guide, args.width) if args.guide else None
    if args.guide:
        console.print(f"[italic]Using guide image: {args.guide}[/italic]")

    custom_loss = None
    if args.channel:
        try:
            channel_idx = int(args.channel)
        except ValueError:
            console.print("[bold red]Invalid channel index. Must be integer.[/bold red]")
            sys.exit(1)

        # Resolve layers for custom loss
        info = MODEL_REGISTRY[model_name]
        if args.preset:
            layers = VGG_PRESETS[args.preset]["layers"]
        else:
            layers = args.layers or info["default_layers"]

        console.print(f"[bold cyan]--- Neuron Viz: Maximizing Channel {channel_idx} on {layers} ---[/bold cyan]")

        def neuron_loss(model, x):
            endpoints = model.forward_with_endpoints(x)[1]
            loss = mx.zeros(())
            for name in layers:
                act = endpoints[name]
                loss = loss + mx.mean(act[..., channel_idx])
            return loss / len(layers)

        custom_loss = neuron_loss

    start_time = time.time()
    start_timestamp = datetime.now()

    dreamed, meta = run_dream(
        model_name,
        image_np=img_np,
        layers=args.layers,
        steps=args.steps,
        lr=args.lr,
        octaves=args.octaves,
        scale=args.scale,
        jitter=args.jitter,
        smoothing=args.smoothing,
        guide_image_np=guide_np,
        preset=args.preset,
        weights=args.weights,
        custom_loss_func=custom_loss,
    )
    
    console.print(f"[dim]Layers: {meta['layers']} | Weights: {meta['weights']}[/dim]\n")
    save_result(dreamed, args, model_name, start_timestamp, start_time)


def main():
    console.print("[bold pink1]╔══════════════════════════════════════════════╗[/bold pink1]")
    console.print("[bold pink1]║             [cyan]DEEP DREAM MLX[/cyan]                   ║[/bold pink1]")
    console.print("[bold pink1]╚══════════════════════════════════════════════╝[/bold pink1]")
    
    args = parse_args()
    img_np = load_image(args.input, args.width)

    if args.text:
        run_dream_clip(args, img_np)
        return

    if args.model == "all":
        models = list_models()
        if args.output:
            console.print("[warning]Warning: --output ignored when --model=all; generating unique names instead.[/warning]")
            args.output = None
        for m in models:
            run_dream_for_model(m, args, img_np)
    else:
        run_dream_for_model(args.model, args, img_np)


if __name__ == "__main__":
    main()
