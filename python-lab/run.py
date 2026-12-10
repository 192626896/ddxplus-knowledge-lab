"""训练两种模型，运行一份病例，并可生成浏览器报告。"""
import argparse
from collections import Counter

from bayes import estimate_network, infer
from data import load_dataset
from tree import build_tree, predict, rules, tree_size

NOTICE = "仅用于教学，不构成医疗建议或临床决策依据。"
BAR = "█"


def ascii_bar(probability, width=28):
    filled = round(probability * width)
    return BAR * filled + "·" * (width - filled)


def pct(probability):
    if probability >= 0.99995:
        return ">99.99%"
    if probability < 0.0001:
        return "<0.01%"
    return f"{probability * 100:.2f}%"


def print_case(row, features, labels):
    print(f"\n病例 {row['id']}  ·  {row['x']['age']} 岁  ·  {row['x']['sex']}")
    positive = [features[key] for key in features if row["x"][key] == 1]
    negative = [features[key] for key in features if row["x"][key] == 0]
    print(f"  阳性（{len(positive)}）：{'、'.join(positive) if positive else '无'}")
    print(f"  阴性（{len(negative)}）：{'、'.join(negative) if negative else '无'}")
    print(f"  金标准：{labels[row['label']]}（只用于核对，不参与推理）")


def print_posterior(posterior, labels, normalizer=None):
    print("\n贝叶斯后验")
    for label, probability in posterior:
        print(f"  {labels[label]:<8s}{ascii_bar(probability)} {pct(probability):>7s}")
    if normalizer is not None:
        print(f"  P(证据) = {normalizer:.6g}  ·  后验和 = {sum(p for _, p in posterior):.12f}")


def print_trace(trace, labels):
    if not trace:
        print("\n变量消元：16 项证据全部观测，没有隐藏变量；只需归一化，消元表为空。")
        return
    print(f"\n变量消元：{len(trace)} 个隐藏变量，峰值因子 {max(t['product_rows'] for t in trace)} 行")
    for index, step in enumerate(trace[:3], 1):
        print(f"  {index:02d} 消去 {step['variable']:<6s} 输入因子 {len(step['input_scopes'])} 个 → "
              f"{step['product_rows']} 行 → {len(step['result'])} 行")


def print_tree(tree, row, features):
    result = predict(tree, row["x"])
    print("\n决策树路径")
    for step in result["path"]:
        name = features.get(step["feature"], step["feature"])
        answer = step["value"] if step["value"] is not None else "未知"
        suffix = "  ← 无对应分支，回退多数类" if step["fallback"] else ""
        print(f"  {name} = {answer}{suffix}")
    summary = "、".join(f"{labels_map.get(k, k)} {v}" for k, v in
                       sorted(result["counts"].items(), key=lambda item: -item[1]))
    print(f"  → {labels_map.get(result['label'], result['label'])}"
          f"（叶内 {result['n']} 例：{summary}；置信度 {result['confidence'] * 100:.1f}%）")


def run_evaluation(train, test, features, labels):
    keys = list(features)
    label_keys = list(labels)
    bn = estimate_network(train, keys, label_keys)
    tree = build_tree(train, keys + ["age", "sex"], max_depth=4, min_leaf=8)
    print("\n留出测试集评估（1000 例）")
    for name, classifier in (
        ("贝叶斯网络", lambda x: infer(bn, "Disease", {k: v for k, v in x.items() if k in features})[0][0][0]),
        ("预剪枝决策树", lambda x: predict(tree, x)["label"]),
    ):
        pairs = Counter((row["label"], classifier(row["x"])) for row in test)
        matrix = [[pairs[actual, guessed] for guessed in label_keys] for actual in label_keys]
        accuracy = sum(matrix[i][i] for i in range(len(labels))) / len(test)
        print(f"\n{name}  accuracy = {accuracy:.1%}")
        print("          " + "".join(f"{labels[k]:>8s}" for k in label_keys))
        for i, key in enumerate(label_keys):
            print(f"  {labels[key]:<8s}" + "".join(f"{value:8d}" for value in matrix[i]))
    size = tree_size(tree)
    print(f"\n树规模：{size['nodes']} 节点 / {size['leaves']} 叶 / 深度 {size['depth']}")
    print(f"规则数：{len(rules(tree))}")
    return bn, tree


def main():
    parser = argparse.ArgumentParser(description="DDXPlus 五类呼吸道知识表达实验")
    parser.add_argument("--case", type=int, default=156, help="测试集行号，默认 156")
    parser.add_argument("--depth", type=int, default=4, help="决策树最大深度")
    parser.add_argument("--min-leaf", type=int, default=8, help="叶节点最小训练样本数")
    parser.add_argument("--hide", action="append", default=[], help="把某特征改为未观测，可重复")
    parser.add_argument("--evaluate", action="store_true", help="在测试集上评估两种模型")
    parser.add_argument("--compare", action="store_true", help="打印贝叶斯与决策树的差异")
    args = parser.parse_args()

    train, test, features, labels = load_dataset()
    global labels_map
    labels_map = labels
    print(f"训练 {len(train)} · 测试 {len(test)} · 特征 {len(features)} · 类别 {len(labels)}")
    print(NOTICE)

    bn = estimate_network(train, list(features), list(labels), alpha=1.0)
    tree = build_tree(train, list(features) + ["age", "sex"], max_depth=args.depth, min_leaf=args.min_leaf)
    row = test[args.case]
    print_case(row, features, labels)

    evidence = {key: row["x"][key] for key in features}
    for key in args.hide:
        evidence.pop(key, None)
    missing = [features[key] for key in args.hide if key in features]
    if missing:
        print(f"  设为未观测：{'、'.join(missing)}（从证据字典删除，而不是改成 0）")

    posterior, normalizer, trace = infer(bn, "Disease", evidence)
    print_posterior([(label, p) for label, p in posterior], labels, normalizer)
    print_trace(trace, labels)
    print_tree(tree, row, features)

    if args.compare:
        print("\n同一病例，两种输出")
        for label, probability in posterior[:2]:
            print(f"  贝叶斯 {labels[label]:<8s}{pct(probability):>7s}")
        print(f"  决策树 {labels[predict(tree, row['x'])['label']]:<8s}"
              f"{predict(tree, row['x'])['confidence'] * 100:6.2f}%（叶内多数类）")
    if args.evaluate:
        run_evaluation(train, test, features, labels)


labels_map = {}
if __name__ == "__main__":
    main()
