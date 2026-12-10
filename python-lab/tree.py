from collections import Counter, defaultdict
from math import log2


def entropy(rows):
    counts = Counter(row["label"] for row in rows)
    # 只对出现过的类别求和，天然避开 log2(0) 的问题，不用写 if p>0。
    # 全同类的时候 p=1、log2(1)=0，熵正好是 0。
    proportions = (count / len(rows) for count in counts.values())
    return -sum(p * log2(p) for p in proportions)


def score_split(rows, feature):
    groups = defaultdict(list)
    for row in rows:
        groups[row["x"][feature]].append(row)
    # 分出来的组大小不一样，直接平均会被小样本的组带偏，
    # 所以按组的样本占比加权，再拿原来的熵减掉。
    remaining = sum(len(group) / len(rows) * entropy(group) for group in groups.values())
    return entropy(rows) - remaining, dict(groups)


# max_depth=None 表示不限制。min_leaf 是预剪枝的门槛：所有子集都得够这个样本数。
# 调参的时候发现深度卡到 4 以后 min_leaf 基本不起作用（子集早就小于 8 了），
# 真正起作用的是深度，这个在报告消融表里能看出来。
# TODO: 想试一下后剪枝，用验证集剪，时间不够没做。
def build_tree(rows, features, max_depth=4, min_leaf=8):
    if not rows or min_leaf < 1 or (max_depth is not None and max_depth < 0):
        raise ValueError("检查训练集、深度和最小叶样本数")

    def grow(subset, available, depth):
        counts = Counter(row["label"] for row in subset)
        # 内部节点也记下多数类，测试时遇到没见过的取值就退到它。
        # 用 -count 是为了能用 min 找最大；平票时按代码字典序取第一个，
        # 五类各 800 例时根节点就是平票，所以根上的“多数类”是拍出来的。
        label = min(counts, key=lambda key: (-counts[key], key))
        node = {"label": label, "counts": dict(counts), "n": len(subset)}
        # 已经纯了，或者不让再往下分了，就当叶子。
        if len(counts) == 1 or (max_depth is not None and depth >= max_depth):
            return node
        # 1e-9 是防浮点误差的，不然熵相减可能剩个 1e-16 也被当成正增益。
        best_gain = 1e-9
        best = None
        for feature in available:
            gain, groups = score_split(subset, feature)
            if len(groups) > 1 and min(map(len, groups.values())) >= min_leaf and gain > best_gain:
                best_gain = gain
                best = feature, groups
        if best is None:
            return node
        feature, groups = best
        # 用过一次的特征在下面每个分支里都已经是固定值了，再分也没用，直接去掉。
        remaining = [key for key in available if key != feature]
        node.update(
            feature=feature, gain=best_gain,
            children={value: grow(group, remaining, depth + 1) for value, group in groups.items()},
        )
        return node

    return grow(rows, list(features), 0)


def predict(node, evidence):
    path = []
    # 只有内部节点有 children。到达叶子时停止并返回它的多数类。
    while "children" in node:
        feature = node["feature"]
        value = evidence.get(feature)
        child = node["children"].get(value)
        # 缺失特征的 get 返回 None，训练中没见过的取值也没有子分支。
        # 把停止位置记在路径里，再回退到当前节点的多数类。
        path.append({"feature": feature, "value": value, "fallback": child is None})
        if child is None:
            break
        node = child
    return {
        "label": node["label"], "path": path, "counts": node["counts"],
        "n": node["n"], "confidence": node["counts"][node["label"]] / node["n"],
        "fallback": bool(path and path[-1]["fallback"]),
    }


# 每到一个叶子就输出一条规则。沿边追加 (特征, 取值)，
# 用新元组保存条件，避免一个分支的路径污染另一个分支。
# 到叶子就吐一条规则。条件是元组，别用 list 默认参数——
# 一开始用 list 累加，结果两个分支的条件互相污染，规则全乱了。
def rules(node, conditions=()):
    if "children" not in node:
        return [{
            "conditions": conditions, "label": node["label"], "n": node["n"],
            "counts": dict(node["counts"]),
            "confidence": node["counts"][node["label"]] / node["n"],
        }]
    return [
        rule for value, child in node["children"].items()
        for rule in rules(child, conditions + ((node["feature"], value),))
    ]


def tree_size(node):
    if "children" not in node:
        return {"nodes": 1, "leaves": 1, "depth": 0}
    # 深度取最长的那条子路径。
    children = [tree_size(child) for child in node["children"].values()]
    return {
        "nodes": 1 + sum(child["nodes"] for child in children),
        "leaves": sum(child["leaves"] for child in children),
        "depth": 1 + max(child["depth"] for child in children),
    }
