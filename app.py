"""Entry point:  python app.py  [--port 7860] [--share] [--models-dir models]"""
import argparse

from mammo_app.ui import build_ui


def main() -> None:
    parser = argparse.ArgumentParser(description="Mammography analysis app (Gradio)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="create a temporary public Gradio link")
    parser.add_argument("--models-dir", default=None, help="folder with the .pt checkpoints (default: ./models)")
    args = parser.parse_args()
    build_ui(args.models_dir).launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()