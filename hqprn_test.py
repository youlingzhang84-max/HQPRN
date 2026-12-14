"""Run a full-model smoke check or evaluate an HQPRN checkpoint."""

import argparse
import inspect
import json
import sys
from pathlib import Path


def load_model(args, torch, device):
    root = args.hqprn_root.expanduser().resolve()
    implementation = root / "models" / "MPRe.py"
    if not implementation.is_file():
        raise ValueError("--hqprn-root must point to an HQPRN checkout containing models/MPRe.py")

    sys.path.insert(0, str(root))
    from models import MPRe

    if Path(MPRe.__file__).resolve() != implementation:
        raise RuntimeError("The imported HQPRN model differs from the selected checkout")
    model = MPRe.MSFR(
        way=args.way, shots=[args.shot, args.queries],
        resnet=args.backbone == "resnet12",
    )
    if args.mode == "evaluate":
        load_options = {"map_location": "cpu"}
        if "weights_only" in inspect.signature(torch.load).parameters:
            load_options["weights_only"] = True
        state = torch.load(str(args.checkpoint), **load_options)
        model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def smoke_test(args, model, torch, device):
    torch.manual_seed(args.seed)
    image_count = args.way * (args.shot + args.queries)
    images = torch.randn(image_count, 3, 84, 84, device=device)
    expected_shape = (args.way * args.queries, args.way)

    with torch.no_grad():
        high, mid = model.get_neg_l2_dist(images, args.way, args.shot, args.queries)
        predictions = model.meta_test(images, args.way, args.shot, args.queries)
    if high.shape != expected_shape or mid.shape != expected_shape:
        raise RuntimeError(f"Unexpected distance shapes: {high.shape}, {mid.shape}")
    if not torch.isfinite(high).all() or not torch.isfinite(mid).all():
        raise RuntimeError("The model returned non-finite distances")
    if not torch.equal(predictions, (high + mid).argmax(dim=1)):
        raise RuntimeError("Predictions differ from the combined branch distances")
    print(f"HQPRN {args.backbone}: forward pass OK on {device}, distances {expected_shape}")


class BalancedEpisodes:
    """Create class-balanced, disjoint support and query sets."""

    def __init__(self, targets, way, shot, queries, episodes, seed, numpy):
        self.numpy = numpy
        self.way = way
        self.shot = shot
        self.queries = queries
        self.episodes = episodes
        self.seed = seed

        labels = numpy.asarray(targets)
        self.members = [numpy.flatnonzero(labels == category) for category in numpy.unique(labels)]
        if len(self.members) < way:
            raise ValueError(f"The test split has fewer than {way} classes")
        if any(len(group) < shot + queries for group in self.members):
            raise ValueError("Each class needs at least shot + queries distinct images")

    def __len__(self):
        return self.episodes

    def __iter__(self):
        rng = self.numpy.random.default_rng(self.seed)
        for _ in range(self.episodes):
            chosen = rng.choice(len(self.members), size=self.way, replace=False)
            images = self.numpy.stack([
                rng.choice(self.members[category], size=self.shot + self.queries, replace=False)
                for category in chosen
            ])
            yield self.numpy.concatenate((
                images[:, :self.shot].reshape(-1), images[:, self.shot:].reshape(-1)
            )).tolist()


def evaluate(args, model, torch, device):
    import numpy as np
    from datasets.dataloaders import get_dataset

    data = get_dataset(
        str(args.test_dir), is_training=False,
        transform_type=None if args.preprocessed else args.transform_type,
        pre=args.preprocessed,
    )
    sampler = BalancedEpisodes(
        data.targets, args.way, args.shot, args.queries, args.episodes, args.seed, np
    )
    loader = torch.utils.data.DataLoader(
        data, batch_sampler=sampler, num_workers=args.workers, pin_memory=device.type == "cuda"
    )
    labels = torch.arange(args.way, device=device).repeat_interleave(args.queries)
    accuracies = []
    with torch.no_grad():
        for images, _ in loader:
            predictions = model.meta_test(images.to(device), args.way, args.shot, args.queries)
            if predictions.shape != labels.shape:
                raise RuntimeError(f"Unexpected prediction shape: {predictions.shape}")
            correct = (predictions == labels).sum().item()
            accuracies.append(100.0 * correct / labels.numel())

    scores = np.asarray(accuracies)
    print(json.dumps({
        "backbone": args.backbone,
        "way": args.way,
        "shot": args.shot,
        "queries_per_class": args.queries,
        "episodes": len(scores),
        "seed": args.seed,
        "mean_accuracy_pct": float(scores.mean()),
        "ci95_half_width_pp": float(1.96 * scores.std(ddof=1) / np.sqrt(len(scores))),
    }, indent=2))


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--hqprn-root", type=Path, required=True)
    common.add_argument("--backbone", choices=("conv4", "resnet12"), default="conv4")
    common.add_argument("--way", type=int, default=5)
    common.add_argument("--shot", type=int, choices=(1, 5), default=1)
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("--device", default="cpu")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    smoke = commands.add_parser("smoke", parents=[common])
    smoke.add_argument("--queries", type=int, default=2)
    test = commands.add_parser("evaluate", parents=[common])
    test.add_argument("--queries", type=int, default=16)
    test.add_argument("--checkpoint", type=Path, required=True)
    test.add_argument("--test-dir", type=Path, required=True)
    test.add_argument("--episodes", type=int, default=10000)
    test.add_argument("--workers", type=int, default=0)
    test.add_argument("--preprocessed", action="store_true")
    test.add_argument("--transform-type", choices=(0, 1, 2), type=int, default=0)
    args = parser.parse_args()
    if args.way < 2 or args.queries < 1 or args.seed < 0:
        parser.error("way must be at least 2, queries must be positive, and seed must be nonnegative")
    if args.mode == "evaluate" and (args.episodes < 2 or args.workers < 0):
        parser.error("evaluate requires at least 2 episodes and a nonnegative worker count")

    import torch

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in the current environment")
    model = load_model(args, torch, device)
    if args.mode == "smoke":
        smoke_test(args, model, torch, device)
    else:
        evaluate(args, model, torch, device)


if __name__ == "__main__":
    main()
