from collections import Counter, defaultdict
from functools import reduce


# 图结构是写死的：Disease 指向每一个证据，没有从数据里学边。
# 所以估计参数只要按类别数计数就行，不用管父节点组合。
# 一个节点的 cpt 用元组做键，键的顺序 = parents + 自己。
def estimate_network(rows, features, labels, alpha=1.0):
    if not rows or not alpha > 0:
        raise ValueError("需要非空训练集和正的平滑系数")
    # Counter 对没出现过的键返回 0，所以零观测也能直接代进平滑公式，
    # 不用先判断“这个类有没有出现过这个症状”。
    totals = Counter(row["label"] for row in rows)
    positive = Counter(
        (row["label"], feature) for row in rows
        for feature in features if row["x"][feature] == 1
    )
    # 平滑：分子加 alpha，分母就得加 alpha×类别数，不然加起来不等于 1。
    prior = {
        (label,): (totals[label] + alpha) / (len(rows) + alpha * len(labels))
        for label in labels
    }
    # 键的顺序等于变量顺序：先父节点，再当前节点。
    network = {"Disease": {"parents": (), "domain": tuple(labels), "cpt": prior}}
    for feature in features:
        cpt = {}
        for label in labels:
            # 二值节点加的是 2×alpha，先算出“是”，再用 1-p 得“否”。
            p = (positive[label, feature] + alpha) / (totals[label] + 2 * alpha)
            cpt[label, 0] = 1 - p
            cpt[label, 1] = p
        network[feature] = {"parents": ("Disease",), "domain": (0, 1), "cpt": cpt}
    return network


def restrict(scope, table, evidence):
    # 因子写成 (scope, table)：scope 是列名顺序，table 的键按同样顺序给取值。
    # 观测到的列只留下符合的那一行，然后把这一列从 scope 里删掉；
    # 没观测的列原样留着，等 sum_out 去处理。
    fixed = [(i, evidence[key]) for i, key in enumerate(scope) if key in evidence]
    remaining = [i for i, key in enumerate(scope) if key not in evidence]
    return tuple(scope[i] for i in remaining), {
        tuple(values[i] for i in remaining): p
        for values, p in table.items()
        if all(values[i] == value for i, value in fixed)
    }


def multiply(left, right):
    # 这一整个函数是照着教程的伪代码翻译的，common 和 extra 两个下标表
    # 当时看了挺久才想明白：共享变量在两张表里列号不同，得先配对。
    scope_a, table_a = left
    scope_b, table_b = right
    common = [(i, scope_b.index(key)) for i, key in enumerate(scope_a) if key in scope_b]
    extra = [i for i, key in enumerate(scope_b) if key not in scope_a]
    scope = scope_a + tuple(scope_b[i] for i in extra)
    table = {}
    # 两表没有共享变量时 common 是空表，all() 恒真，等于做笛卡尔积，
    # 这正好是独立变量该有的行为，不用特判。
    for a, pa in table_a.items():
        for b, pb in table_b.items():
            if all(a[i] == b[j] for i, j in common):
                table[a + tuple(b[i] for i in extra)] = pa * pb
    return scope, table


def sum_out(factor, variable):
    # 边缘化就是“把这一列的值抹掉，键撞一起的权重相加”。
    scope, table = factor
    index = scope.index(variable)
    result = defaultdict(float)
    for values, p in table.items():
        result[values[:index] + values[index + 1:]] += p
    return scope[:index] + scope[index + 1:], dict(result)


# evidence 里只放观测到的证据，未知的直接不要写这个键（Python 版靠 del，
# 网页版一开始用 undefined 踩过坑，见 docs/过程记录.md）。
# 返回：排序后的后验、归一化分母、每一步的消元记录。
def infer(network, query, evidence, order=None):
    if query not in network or query in evidence:
        raise ValueError("查询变量必须存在且未被观测")
    for key, value in evidence.items():
        if key not in network or value not in network[key]["domain"]:
            raise ValueError(f"非法证据：{key}={value}")
    # 需要消掉的只有“不是查询、也没被观测”的变量。
    # 顺序可以自己指定，顺序不同因子大小差很多，但结果必须一样。
    hidden = [key for key in network if key != query and key not in evidence]
    order = hidden if order is None else list(order)
    if len(order) != len(hidden) or set(order) != set(hidden):
        raise ValueError("消元顺序须恰好包含全部隐藏变量")

    # 把各 CPT 转为已代入证据的因子。父节点在前，当前节点在最后。
    factors = [
        restrict(node["parents"] + (key,), node["cpt"], evidence)
        for key, node in network.items()
    ]
    trace = []
    for variable in order:
        # 只挑含当前变量的因子相乘。第一版我是把所有因子一起乘的，
        # 等价于展开整张联合表，17 个变量直接卡死，这段是重写的地方。
        bucket = [factor for factor in factors if variable in factor[0]]
        product = reduce(multiply, bucket)
        scope, table = sum_out(product, variable)
        # 把这一步的输入/输出都记下来，报告里的消元表就是从这里导出的。
        trace.append({
            "variable": variable, "input_scopes": [factor[0] for factor in bucket],
            "product_rows": len(product[1]), "result_scope": scope,
            "result": [{"values": values, "weight": p} for values, p in table.items()],
        })
        # 用过的因子扔掉，求和结果放回池子。
        factors = [factor for factor in factors if variable not in factor[0]]
        factors.append((scope, table))

    _, final = reduce(multiply, factors)
    # 相乘后只剩查询变量。每行是 P(查询取值, 证据)，
    # 求和得到 P(证据)，再让每行除以它，得到条件后验。
    normalizer = sum(final.values())
    if normalizer <= 0:
        raise ValueError("证据联合概率为零，后验无定义")
    posterior = [(value, final.get((value,), 0) / normalizer) for value in network[query]["domain"]]
    return sorted(posterior, key=lambda item: -item[1]), normalizer, trace


def evidence_likelihood(network, evidence):
    # 星形网络下 P(E) 可以直接按疾病求和，拿来跟消元算出的分母对一下，
    # 两个数不一致说明因子运算写错了（这个方法救过我一次）。
    # TODO: 现在只支持二值证据，完整数据集里的 categorical 类型还没处理。
    total = 0.0
    for label in network["Disease"]["domain"]:
        weight = network["Disease"]["cpt"][(label,)]
        for key, value in evidence.items():
            if key == "Disease":
                continue
            weight *= network[key]["cpt"][(label, value)]
        total += weight
    return total
