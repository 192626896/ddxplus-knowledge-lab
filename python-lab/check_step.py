"""对照教程检查点逐项验收。运行：python3 -B python-lab/check_step.py"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bayes import estimate_network, evidence_likelihood, infer  # noqa: E402
from data import load_dataset  # noqa: E402
from tree import build_tree, entropy, predict, rules, tree_size  # noqa: E402

train, test, features, labels = load_dataset()
fkeys = list(features)
lkeys = list(labels)

# ① 数据读取
assert (len(train), len(test), len(features), len(labels)) == (4000, 1000, 16, 5)
assert test[156]["label"] == "urti" and test[156]["x"]["age"] == "18–39"
print("① 数据：4000 / 1000 / 16 / 5，test-156 为上呼吸道感染")

# ② CPT 归一
bn = estimate_network(train, fkeys, lkeys, alpha=1.0)
assert len(bn) == 17
for label in lkeys:
    assert math.isclose(sum(bn["Disease"]["cpt"][(label,)] for label in lkeys), 1.0, abs_tol=1e-12)
    for feature in fkeys:
        assert math.isclose(bn[feature]["cpt"][(label, 0)] + bn[feature]["cpt"][(label, 1)], 1.0, abs_tol=1e-12)
print("② CPT：17 个节点，每行概率和为 1")

# ③ 变量消元
posterior, normalizer, trace = infer(bn, "Disease", {"E_201": 1, "E_123": 0})
assert math.isclose(sum(p for _, p in posterior), 1.0, abs_tol=1e-12)
assert len(trace) == 14 and len(trace[0]["result_scope"]) == 1
assert math.isclose(evidence_likelihood(bn, {"E_201": 1, "E_123": 0}), normalizer, rel_tol=1e-9)
print(f"③ 变量消元：{len(trace)} 步，后验 {posterior[0][0]} {posterior[0][1]:.4f}")

# 手算例子：20 条 A / 80 条 B，A 中 16 人咳嗽，B 中 8 人咳嗽
toy = [{"label": "A", "x": {"c": 1}} for _ in range(16)] + \
      [{"label": "A", "x": {"c": 0}} for _ in range(4)] + \
      [{"label": "B", "x": {"c": 1}} for _ in range(8)] + \
      [{"label": "B", "x": {"c": 0}} for _ in range(72)]
toy_net = estimate_network(toy, ["c"], ["A", "B"], alpha=1e-12)
toy_post = dict(infer(toy_net, "Disease", {"c": 1})[0])
assert abs(toy_post["A"] - 16 / 24) < 1e-9 and abs(toy_post["B"] - 8 / 24) < 1e-9
print("③′ 手算校验：P(A|咳嗽)=16/24，平滑不改变大样本结果")

# ④ ID3
assert entropy([train[0]]) == 0
tree = build_tree(train, fkeys + ["age", "sex"], max_depth=4, min_leaf=8)
assert tree["feature"] == "E_123" and math.isclose(tree["gain"], 0.577, abs_tol=0.001)
print(f"④ ID3：根节点 {tree['feature']}，信息增益 {tree['gain']:.4f} bit")

# ⑤ 规则与规模
all_rules = rules(tree)
assert sum(rule["n"] for rule in all_rules) == len(train)
assert predict(tree, {})["fallback"] is True
assert tree_size(tree) == {"nodes": 17, "leaves": 9, "depth": 4}
assert predict(tree, test[156]["x"])["label"] == "urti"
print(f"⑤ 规则：{len(all_rules)} 条覆盖 {sum(r['n'] for r in all_rules)} 例；树 17 节点 / 9 叶")

print("\n全部检查点通过。")
