# PAMSRec 下一阶段运行说明

## 覆盖到项目目录
把下列文件复制到项目根目录对应位置：
- `src/train/train_pamsrec.py`
- `scripts/10_run_pamsrec_base.py`
- `scripts/11_run_pamsrec_full.py`
- `scripts/12_run_ablations.py`
- `configs/model/pamsrec_base_real.yaml`
- `configs/model/pamsrec_full_real.yaml`
- `configs/ablation/w_o_text_real.yaml`
- `configs/ablation/w_o_image_real.yaml`
- `configs/ablation/w_o_gate_real.yaml`
- `configs/ablation/w_o_graph_real.yaml`

## 先跑 PAMSRec-Base
```bash
python scripts/10_run_pamsrec_base.py --config configs/model/pamsrec_base_real.yaml
```

## 再跑 PAMSRec-Full
```bash
python scripts/11_run_pamsrec_full.py --config configs/model/pamsrec_full_real.yaml
```

## 再跑 4 个 ablation
```bash
python scripts/12_run_ablations.py
```

或者单独跑：
```bash
python scripts/10_run_pamsrec_base.py --config configs/ablation/w_o_text_real.yaml
python scripts/10_run_pamsrec_base.py --config configs/ablation/w_o_image_real.yaml
python scripts/10_run_pamsrec_base.py --config configs/ablation/w_o_gate_real.yaml
python scripts/10_run_pamsrec_base.py --config configs/ablation/w_o_graph_real.yaml
```

## 结果目录
- `outputs/video_games_dev/logs/`
- `outputs/video_games_dev/checkpoints/`
- `outputs/video_games_dev/metrics/`
