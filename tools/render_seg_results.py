import argparse
import copy
import os

import mmcv
from mmcv import Config

from torchpack.utils.config import configs

from mmdet3d.core.utils import visualize_map
from mmdet3d.datasets import build_dataset


def recursive_eval(obj, globals=None):
    if globals is None:
        globals = copy.deepcopy(obj)

    if isinstance(obj, dict):
        for key in obj:
            obj[key] = recursive_eval(obj[key], globals)
    elif isinstance(obj, list):
        for k, val in enumerate(obj):
            obj[k] = recursive_eval(val, globals)
    elif isinstance(obj, str) and obj.startswith("${") and obj.endswith("}"):
        obj = eval(obj[2:-1], globals)
        obj = recursive_eval(obj, globals)

    return obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=str)
    parser.add_argument('result', type=str)
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--map-score', type=float, default=0.45)
    parser.add_argument('--out-dir', type=str, default='viz_pred')
    args, opts = parser.parse_known_args()

    configs.load(args.config, recursive=True)
    configs.update(opts)
    cfg = Config(recursive_eval(configs), filename=args.config)

    dataset = build_dataset(cfg.data[args.split])
    results = mmcv.load(args.result)

    if len(results) != len(dataset):
        raise ValueError(f'result count {len(results)} != dataset count {len(dataset)}')

    out_map_dir = os.path.join(args.out_dir, 'map')
    mmcv.mkdir_or_exist(out_map_dir)

    for info, result in zip(dataset.data_infos, results):
        name = f"{info['timestamp']}-{info['token']}"
        masks = result['masks_bev'].cpu().numpy() >= args.map_score
        visualize_map(
            os.path.join(out_map_dir, f'{name}.png'),
            masks,
            classes=cfg.map_classes,
        )

    print(f'rendered {len(results)} prediction maps to {out_map_dir}')


if __name__ == '__main__':
    main()
