#!/usr/bin/env python
"""29 把 26 张单图复核的人工判定写回 review_samples.json。

verdict 取值：
  wrong-instance        确认框住/框向另一个实例
  correct-instance-bad-extent  确认选对实例，只是范围偏
  ambiguous             表达本身有歧义或标注可疑，无法判定模型对错
verdict_basis: image（目视）/ geometry-only（仅凭几何量）
plausible_alternative: False / True / "uncertain"
"""
import json
from pathlib import Path

OUT_DIR = Path("/home/zyx/rec_qwen3vl_val/analysis")
P = OUT_DIR / "review_samples.json"

V = {
    # ---- B 桶 8 张 ----
    3163: ("correct-instance-bad-extent", "too-large", False),
    497:  ("correct-instance-bad-extent", "too-large", False),
    313:  ("wrong-instance", "same-category", False),
    4394: ("wrong-instance", "same-category+too-large", False),
    338:  ("wrong-instance", "same-category", False),
    1312: ("wrong-instance", "same-category", False),
    411:  ("wrong-instance", "same-category", "uncertain"),
    3121: ("wrong-instance", "same-category", False),
    # ---- C 桶 8 张 ----
    1244: ("correct-instance-bad-extent", "too-large", False),
    1033: ("ambiguous", "same-category", "uncertain"),
    4012: ("correct-instance-bad-extent", "partial", False),
    3736: ("correct-instance-bad-extent", "too-large", False),
    986:  ("correct-instance-bad-extent", "offset", False),
    1532: ("correct-instance-bad-extent", "partial", False),
    1562: ("correct-instance-bad-extent", "too-large", False),
    2722: ("correct-instance-bad-extent", "partial", False),
    # ---- D-high-coverage 5 张 ----
    4170: ("correct-instance-bad-extent", "too-large", False),
    2670: ("correct-instance-bad-extent", "too-large", False),
    1285: ("correct-instance-bad-extent", "too-large", False),
    2285: ("correct-instance-bad-extent", "too-large", False),
    2773: ("correct-instance-bad-extent", "too-large", False),
    # ---- D-low-coverage 5 张 ----
    432:  ("wrong-instance", "same-category-unannotated", False),
    2208: ("ambiguous", "word-sense", True),
    3127: ("wrong-instance", "same-category", "uncertain"),
    397:  ("wrong-instance", "same-category", "uncertain"),
    751:  ("wrong-instance", "adjacent-object", False),
}


def main() -> None:
    samples = json.loads(P.read_text(encoding="utf-8"))
    n = 0
    for s in samples:
        if s.get("slot") != "verdict":
            continue
        item = V.get(s["idx"])
        s["verdict"], s["extent_or_type"], s["plausible_alternative"] = item
        s["verdict_basis"] = "image"
        n += 1
    P.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")

    from collections import Counter
    c = Counter((s["review_group"], s["verdict"]) for s in samples if s["slot"] == "verdict")
    for k in sorted(c):
        print(f"  {k[0]:<18} {k[1]:<30} {c[k]}")
    print(f"[done] 写入 {n} 条判定 -> {P}")


if __name__ == "__main__":
    main()
