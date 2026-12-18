from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smoke-train")
    commands = parser.add_subparsers(dest="command", required=True)

    inspect = commands.add_parser("inspect", help="validate and summarize a dataset manifest")
    inspect.add_argument("--manifest", required=True)
    inspect.add_argument("--verify-checksums", action="store_true")

    split = commands.add_parser("split", help="create the chronological development split")
    split.add_argument("--manifest", required=True)
    split.add_argument("--output", required=True)
    split.add_argument("--purge-frames", type=int, default=20)
    split.add_argument(
        "--source-domain",
        action="append",
        dest="source_domains",
        help="include only this source domain; repeat to include more than one",
    )
    split.add_argument("--verify-checksums", action="store_true")

    train = commands.add_parser("train", help="train and package a configured smoke model")
    train.add_argument("--config", required=True)
    train.add_argument("--run-name")
    train.add_argument(
        "--resume-run",
        help="existing run directory whose last.pt checkpoint should be resumed",
    )
    train.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        help="override the training device from the configuration",
    )
    train.add_argument("--max-train-frames", type=int)
    train.add_argument("--max-eval-frames", type=int)
    train.add_argument(
        "--max-epochs",
        type=int,
        help="cap epochs for a diagnostic run; the resolved run config records the cap",
    )

    evaluate = commands.add_parser("evaluate", help="evaluate a bundle on a saved split")
    evaluate.add_argument("--bundle", required=True)
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument("--split", required=True)
    evaluate.add_argument("--partition", choices=("selection", "calibration", "test"), default="test")
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--device", default="auto")
    evaluate.add_argument("--max-frames", type=int)
    evaluate.add_argument("--transfer-strata", action="store_true",
                          help="report range, reflectivity and voxel occupancy on single scans")

    predict = commands.add_parser("predict", help="predict and benchmark one dataset frame")
    predict.add_argument("--bundle", required=True)
    predict.add_argument("--manifest", required=True)
    predict.add_argument("--chunk", type=int, required=True)
    predict.add_argument("--frame", type=int, required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--device", default="auto")
    predict.add_argument("--repeats", type=int, default=20)
    return parser


def _inspect(args: argparse.Namespace) -> None:
    from .data import UnifiedDataset

    dataset = UnifiedDataset(args.manifest, verify_checksums=args.verify_checksums)
    result = {
        "manifest": str(dataset.manifest_path),
        "manifest_sha256": dataset.manifest_sha256,
        "chunks": len(dataset.chunks),
        "frames": sum(chunk.frames for chunk in dataset.chunks),
        "points": sum(chunk.points for chunk in dataset.chunks),
        "streams": sorted({chunk.stream_id for chunk in dataset.chunks}),
    }
    print(json.dumps(result, indent=2))


def _split(args: argparse.Namespace) -> None:
    from .data import UnifiedDataset, create_split_plan

    dataset = UnifiedDataset(args.manifest, verify_checksums=args.verify_checksums)
    plan = create_split_plan(
        dataset,
        args.output,
        purge_frames=args.purge_frames,
        source_domains=args.source_domains,
    )
    print(json.dumps({"output": str(Path(args.output).resolve()), "summary": plan["summary"]}, indent=2))


def _train(args: argparse.Namespace) -> None:
    from .config import load_config
    from .train import train_model

    config = load_config(args.config)
    if args.device is not None:
        config["training"]["device"] = args.device
    if args.max_epochs is not None:
        if args.max_epochs <= 0:
            raise ValueError("--max-epochs must be positive")
        config["training"]["epochs"] = min(
            int(config["training"]["epochs"]), args.max_epochs
        )
    run_dir = train_model(
        config,
        run_name=args.run_name,
        resume_run=args.resume_run,
        max_train_frames=args.max_train_frames,
        max_eval_frames=args.max_eval_frames,
    )
    print(json.dumps({"run_directory": str(run_dir), "bundle": str(run_dir / "bundle.pt")}, indent=2))


def _evaluate(args: argparse.Namespace) -> None:
    from .adapters import GlobalTemporalAdapter
    from .data import UnifiedDataset, iter_frames, iter_temporal_windows, load_split_plan
    from .evaluate import (
        collect_predictions,
        collect_temporal_predictions,
        evaluation_report,
        save_report,
    )
    from .predict import SmokePredictor
    from .strata import TransferStrata

    predictor = SmokePredictor.load(args.bundle, device=args.device)
    strata = TransferStrata(predictor.threshold) if args.transfer_strata else None
    dataset = UnifiedDataset(args.manifest)
    split = load_split_plan(dataset, args.split)
    if isinstance(predictor.adapter, GlobalTemporalAdapter):
        if strata is not None:
            raise ValueError("Transfer strata require a single-scan model")
        predictions = collect_temporal_predictions(
            predictor.model,
            iter_temporal_windows(
                dataset,
                split,
                args.partition,
                history_length=int(predictor.preprocessing["history_length"]),
                maximum_time_gap_s=float(predictor.preprocessing["maximum_time_gap_s"]),
                max_windows=args.max_frames,
            ),
            predictor.normalizer,
            predictor.adapter,
            predictor.preprocessing,
            predictor.device,
        )
    else:
        predictions = collect_predictions(
            predictor.model,
            iter_frames(dataset, split, args.partition, max_frames=args.max_frames),
            predictor.normalizer,
            predictor.adapter,
            predictor.preprocessing,
            predictor.device,
            observe=(lambda frame, logits, valid: strata.update(frame, predictor.calibration.apply(logits), valid))
                    if strata is not None else None,
        )
    report = evaluation_report(predictions, predictor.calibration, predictor.threshold)
    if strata is not None:
        report["transfer_strata"] = strata.report()
    report["partition"] = args.partition
    save_report(report, args.output)
    print(json.dumps(report, indent=2))


def _predict(args: argparse.Namespace) -> None:
    from .data import UnifiedDataset
    from .predict import GlobalTemporalPredictor, SmokePredictor

    predictor = SmokePredictor.load(args.bundle, device=args.device)
    dataset = UnifiedDataset(args.manifest)
    chunk = dataset.chunks[args.chunk]
    arrays = dataset.load_chunk(args.chunk)
    frame = dataset.frame(chunk, arrays, args.frame)
    if isinstance(predictor, GlobalTemporalPredictor):
        # The CLI has random-access input, but GT is a streaming model. Warm its
        # bounded cache from the immediately preceding frames in this chunk so a
        # one-frame request matches normal online operation where possible.
        start = max(0, args.frame - predictor.temporal_model.history_length + 1)
        for index in range(start, args.frame + 1):
            candidate = dataset.frame(chunk, arrays, index)
            probabilities, valid = predictor.predict(candidate)
    else:
        probabilities, valid = predictor.predict(frame)
    benchmark = predictor.benchmark(frame, repeats=args.repeats)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        xyz=frame.xyz,
        smoke_probability=probabilities,
        reliability_probability=1.0 - probabilities,
        predicted_label=(probabilities >= predictor.threshold).astype(np.uint8),
        valid=valid,
        source_label=frame.label,
    )
    result = {"output": str(output), "benchmark": benchmark}
    if isinstance(predictor, GlobalTemporalPredictor):
        result["temporal_history_scans"] = predictor.last_history_length
    print(json.dumps(result, indent=2))


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    handlers = {
        "inspect": _inspect,
        "split": _split,
        "train": _train,
        "evaluate": _evaluate,
        "predict": _predict,
    }
    handlers[args.command](args)


if __name__ == "__main__":
    main()
