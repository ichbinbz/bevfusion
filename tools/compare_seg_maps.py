import argparse
import os
from typing import List

import cv2
import mmcv
import numpy as np


def add_title(image: np.ndarray, title: str, height: int = 36) -> np.ndarray:
    banner = np.full((height, image.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(
        banner,
        title,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    return np.vstack([banner, image])


def list_pngs(path: str) -> List[str]:
    return sorted(name for name in os.listdir(path) if name.lower().endswith('.png'))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt-dir', type=str, default='viz_gt/map')
    parser.add_argument('--pred-dir', type=str, default='viz_pred/map')
    parser.add_argument('--out-dir', type=str, default='viz_compare/map')
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()

    mmcv.mkdir_or_exist(args.out_dir)

    gt_files = set(list_pngs(args.gt_dir))
    pred_files = set(list_pngs(args.pred_dir))
    common = sorted(gt_files & pred_files)

    if args.limit > 0:
        common = common[:args.limit]

    if not common:
        raise FileNotFoundError('No matching PNG files found between GT and prediction directories.')

    for name in common:
        gt = cv2.imread(os.path.join(args.gt_dir, name))
        pred = cv2.imread(os.path.join(args.pred_dir, name))

        if gt is None or pred is None:
            continue

        if gt.shape[:2] != pred.shape[:2]:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)

        gt = add_title(gt, 'GT')
        pred = add_title(pred, 'Prediction')
        gap = np.full((gt.shape[0], 16, 3), 255, dtype=np.uint8)
        canvas = np.hstack([gt, gap, pred])

        out_path = os.path.join(args.out_dir, name)
        cv2.imwrite(out_path, canvas)

    print(f'generated {len(common)} comparison images in {args.out_dir}')


if __name__ == '__main__':
    main()
