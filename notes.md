python tools/create_data.py nuscenes --root-path ./data/nuscenes --version v1.0-mini --out-dir ./data/nuscenes --extra-tag nuscenes_infos_mini_locfix --max-sweeps 10

torchpack dist-run -np 1 python tools/test.py configs/nuscenes/seg/fusion-bev256d2-lss.yaml pretrained/bevfusion-seg.pth --eval map --cfg-options data.test.ann_file=data/nuscenes/nuscenes_infos_val_regen_mini_locfix.pkl 2>&1 | tee /tmp/bevfusion_eval_map_locfix.log

torchpack dist-run -np 1 python tools/visualize.py   configs/nuscenes/seg/fusion-bev256d2-lss.yaml   --mode gt   --split val   --out-dir viz_gt

