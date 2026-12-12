# RefCOCOg-UMD val 推理记录

执行时间：2026-12-12
任务：用未微调的公开 checkpoint 直接推理，跑完整个 RefCOCOg-UMD validation（4,896 句）。

## 1. 数据

| 项 | 值 |
| --- | --- |
| 来源 | `huuthientran/RefCOCOg-wImages`（dataset） |
| revision | `110ae9fe3219819c750d9c68a997b2bf28191790`（固定） |
| 标注上游 | `jxu124/refcocog` rev `55319436ad54b9480cefda6b9d64397de92456dd`（UMD 划分） |
| 下载通道 | `HF_ENDPOINT=https://hf-mirror.com`，17 个文件，耗时 6 分 35 秒 |
| 数据集根 | `/farm/zyx/refcocog-umd`（8.2 GB） |
| 图像 | `coco/train2014/`，25,799 张 JPEG（9 个 tar.zst 解压） |
| val 规模 | 2,573 refs → **4,896 句**；覆盖 1,300 张图 |
| 缺图 | 0 |

样本字段：`image_id` / `ref_id` / `sent_id` / `expression`（`sentences[].raw`，保留原始大小写与标点）/`gt_bbox`（原图像素 xyxy）/`image_path`。

## 2. 模型

| 项 | 值 |
| --- | --- |
| checkpoint | `Qwen/Qwen3-VL-4B-Instruct` |
| revision | `ebb281ec70b05090aa6165b016eac8ec08e71b17`（与冒烟轮同一快照） |
| 本地路径 | `/home/zyx/rec-qwen3vl/models/Qwen3-VL-4B-Instruct` |
| 权重精度 | BF16（原样，未量化、未合并 LoRA） |

## 3. 实际推理配置

| 参数 | 值 |
| --- | --- |
| 框架 | transformers 4.57.6，`Qwen3VLForConditionalGeneration` |
| 精度 | `torch_dtype=bfloat16` |
| attention | `attn_implementation="sdpa"`（未编译 FlashAttention） |
| 解码 | `do_sample=False`（贪心），`max_new_tokens=64` |
| 视觉分辨率 | `image_processor.size={"shortest_edge": 4096, "longest_edge": 1048576}`，即 ≈1024 视觉 token 上限（`MAX_PIXELS=1048576`） |
| 实测视觉 token | 80 / 260 / 400（min / median / max），**未触发缩放截断** |
| 每卡 batch | 8（`padding_side="left"`，按图像面积排序以减少 padding） |
| 并行 | 4 卡数据并行，`idx % 4` 分片，每卡 1,224 条 |
| 续跑 | 每条 append + fsync；启动时按 `image_id|ref_id|sent_id` 跳过已完成 |
| 吞吐 | 3.41 sample/s/卡，全量约 6 分钟 |

提示词模板（单轮，无 system）：

```
<image>Locate the {expression} in the image. Output its bbox_2d.
```

解析：优先 `"bbox_2d": [x1,y1,x2,y2]`（0–1000 归一化），兼容裸 4 元组与 legacy `<|box_start|>(x1,y1),(x2,y2)<|box_end|>`；随后 `x/1000*W`、`y/1000*H` 分别还原为像素。

## 4. 执行命令

```bash
# 1) 下载（固定 revision）
cd /home/zyx/rec-qwen3vl
~/miniforge3/envs/rec-qwen3vl/bin/python scripts/rec/20_fetch_refcocog_umd.py

# 2) 解压图像（幂等，可续跑）
~/miniforge3/envs/rec-qwen3vl/bin/python scripts/rec/21_extract_images.py

# 3) 展开 val 样本
~/miniforge3/envs/rec-qwen3vl/bin/python scripts/rec/22_prepare_val.py

# 4) 真实图叠框自检（6 条，GT 绿 / 预测红）
GPU=0 N_SAMPLES=6 ~/miniforge3/envs/rec-qwen3vl/bin/python scripts/rec/23_validate_overlay.py

# 5) 四卡全量 + 合并评测
BATCH=8 bash scripts/rec/25_run_val.sh
```

## 5. 叠框自检（先于全量）

6 条跨 val 分布的真实样本，解析成功 6/6，平均 IoU **0.942**，预测框均在图像范围内，红绿框目视重合。
产物：`overlay/idx{00000,00979,01958,02937,03916,04895}.png` + `overlay/summary.json`。

## 6. 全量结果

| 指标 | 值 |
| --- | --- |
| 总样本数 | **4,896** |
| 实际记录数 | 4,896（缺失 0，重复 0） |
| 有效预测数（解析成功） | **4,775** |
| 解析失败数 / **解析失败率** | 121 / **2.47%** |
| **Acc@0.5**（失败计未命中） | **86.42%** |
| Acc@0.5（仅解析成功） | 88.61% |
| 平均 IoU（解析成功） | 0.821 |

解析成功样本的 IoU 分布：≥0.9 有 2,902；0.7–0.9 有 1,018；0.5–0.7 有 311；0.3–0.5 有 215；<0.3 有 329。

121 条解析失败全部是模型**未输出坐标框**的拒答，例如 `There are none.`、`There is no object that matches the description ...`，不是解析器漏掉的合法框。

## 7. 产物清单（全部在 `/home/zyx/rec_qwen3vl_val/`）

| 文件 | 内容 |
| --- | --- |
| `val_samples.jsonl` | 4,896 条输入样本（idx/image_id/ref_id/sent_id/expression/gt_bbox/image_path/宽高） |
| `shards/shard{0..3}.jsonl` | 四个分片的逐条记录（可续跑单元） |
| **`predictions.jsonl`** | **合并后的完整预测，4,896 行**，字段见下 |
| `report.json` / `report.md` | 指标汇总 |
| `overlay/` | 叠框自检图与 summary |
| `logs/` | 下载、解压、4 个分片、合并的完整日志 |

`predictions.jsonl` 每行字段：
`idx, image_id, ref_id, sent_id, expression, image_path, width, height, visual_tokens, raw_output, parse_status, pred_bbox_norm, pred_bbox, gt_bbox, iou`

## 8. 说明

- 本轮为**未微调 checkpoint 的 zero-shot 推理**，未做任何坐标后处理、未见过的提示词工程或多尺度重试。
- 视觉 token 上限设为 1024，实测中位数 260，绝大多数图未因上限而降采样，因此该指标基本等价于原始分辨率推理。
- 解析失败按未命中计入 Acc@0.5，与交付口径一致。
