"""从 DDXPlus 官方 CSV 构建课程子集与扩展模型，并导出前端所需的 model.json。

用法（项目根目录）：
    python3 scripts/build_data.py

输出：
    data/ddxplus.js   5 类呼吸道子集（4000 训练 / 1000 测试）
    data/model.json   贝叶斯 CPT、ID3 树、测试病例、评估指标、完整数据 10 类模型
"""
from __future__ import annotations

import csv
import io
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python-lab"))

from bayes import estimate_network  # noqa: E402
from data import load_dataset  # noqa: E402
from tree import build_tree, predict, rules, tree_size  # noqa: E402

RAW = ROOT.parent / "ddxplus-raw"
DATA = ROOT / "data"
SEED = 20260901

# ---------------------------------------------------------------- 课程子集
DISEASES5 = [
    ("URTI", "上呼吸道感染", "urti"),
    ("Bronchitis", "支气管炎", "bron"),
    ("Pneumonia", "肺炎", "pneu"),
    ("Influenza", "流感", "flu"),
    ("Allergic sinusitis", "过敏性鼻窦炎", "sinu"),
]

FEATURES5 = [
    ("E_181", "鼻塞/流涕", "symptom"),
    ("E_97", "咽痛", "symptom"),
    ("E_201", "咳嗽", "symptom"),
    ("E_77", "咳痰", "symptom"),
    ("E_66", "呼吸困难", "symptom"),
    ("E_94", "寒战", "symptom"),
    ("E_50", "多汗", "symptom"),
    ("E_144", "肌肉酸痛", "symptom"),
    ("E_161", "食欲下降", "symptom"),
    ("E_88", "乏力", "symptom"),
    ("E_219", "夜间加重", "symptom"),
    ("E_214", "喘鸣", "symptom"),
    ("E_79", "吸烟", "risk"),
    ("E_123", "COPD 史", "risk"),
    ("E_222", "二手烟", "risk"),
    ("E_41", "接触史", "risk"),
]

# ---------------------------------------------------------------- 完整数据 10 类
FULL_DISEASES = [
    ("URTI", "上呼吸道感染", "urti"),
    ("Viral pharyngitis", "病毒性咽炎", "phar"),
    ("Bronchitis", "急性支气管炎", "bron"),
    ("Pneumonia", "肺炎", "pneu"),
    ("Influenza", "流感", "flu"),
    ("Allergic sinusitis", "过敏性鼻窦炎", "sinu"),
    ("Tuberculosis", "肺结核", "tbc"),
    ("Bronchiectasis", "支气管扩张", "bch"),
    ("Bronchospasm / acute asthma exacerbation", "哮喘急性发作", "asth"),
    ("Acute COPD exacerbation / infection", "慢阻肺急性加重", "copd"),
]

FULL_FEATURES = [
    ("E_91", "发热", "symptom"),
    ("E_201", "咳嗽", "symptom"),
    ("E_77", "咳痰", "symptom"),
    ("E_66", "呼吸困难", "symptom"),
    ("E_45", "咯血", "symptom"),
    ("E_50", "多汗", "symptom"),
    ("E_144", "肌肉酸痛", "symptom"),
    ("E_161", "食欲下降", "symptom"),
    ("E_162", "体重下降", "symptom"),
    ("E_88", "乏力", "symptom"),
    ("E_214", "喘鸣", "symptom"),
    ("E_220", "深呼吸胸痛", "symptom"),
    ("E_97", "咽痛", "symptom"),
    ("E_181", "鼻塞/流涕", "symptom"),
    ("E_116", "近期感冒", "symptom"),
    ("E_79", "吸烟", "risk"),
    ("E_123", "COPD 史", "risk"),
    ("E_222", "二手烟", "risk"),
    ("E_41", "接触史", "risk"),
    ("E_118", "肺炎史", "risk"),
    ("E_124", "哮喘史", "risk"),
    ("E_208", "体重过低", "risk"),
    ("E_227", "免疫抑制", "risk"),
]


def parse_evidences(text: str):
    """EVIDENCES 是 Python 列表字符串，只取正例编码，不执行任何代码。"""
    text = text.strip()
    if not text.startswith("['"):
        return []
    return text[2:-2].split("', '")


def sample_split(path: Path, per: int):
    """每种疾病先收集 2×per 条，再打乱取 per 条，避免只取到文件头部。"""
    idx = {en: i for i, (en, _, _) in enumerate(DISEASES5)}
    codes = [code for code, _, _ in FEATURES5]
    buckets = {en: [] for en, _, _ in DISEASES5}
    with io.open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name = row["PATHOLOGY"]
            if name not in buckets or len(buckets[name]) >= per * 2:
                continue
            if all(len(bucket) >= per * 2 for bucket in buckets.values()):
                break
            present = set(parse_evidences(row["EVIDENCES"]))
            mask = 0
            for bit, code in enumerate(codes):
                if code in present:
                    mask |= 1 << bit
            try:
                age = int(round(float(row["AGE"])))
            except ValueError:
                age = 40
            age = max(0, min(110, age))
            sex = 1 if row["SEX"] == "M" else 0
            buckets[name].append([age, sex, idx[name], mask])
    rnd = random.Random(SEED)
    rows = []
    for bucket in buckets.values():
        rnd.shuffle(bucket)
        if len(bucket) < per:
            raise ValueError(f"可用样本不足：{len(bucket)} < {per}")
        rows.extend(bucket[:per])
    rnd.shuffle(rows)
    return rows


def write_course_subset():
    train = sample_split(RAW / "train.csv", 800)
    test = sample_split(RAW / "test.csv", 200)
    payload = {
        "meta": {
            "name": "DDXPlus · 呼吸道五类子集",
            "source": "DDXPlus 官方 train.csv / test.csv",
            "seed": SEED,
            "trainRows": len(train),
            "testRows": len(test),
            "perDisease": 800,
            "note": "16 个二元证据 + 年龄 + 性别；类别等量抽样，不能代表真实发病率",
        },
        "features": [{"k": k, "n": n, "type": t} for k, n, t in FEATURES5],
        "diseases": [{"en": en, "n": n, "k": k} for en, n, k in DISEASES5],
        "train": train,
        "test": test,
    }
    DATA.mkdir(exist_ok=True)
    path = DATA / "ddxplus.js"
    with io.open(path, "w", encoding="utf-8") as handle:
        handle.write("/* DDXPlus 呼吸道子集 —— 由 scripts/build_data.py 生成，勿手工编辑 */\n")
        handle.write("window.DDXPLUS = ")
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write(";\n")
    print(f"[course] train={len(train)} test={len(test)} -> {path}")
    return payload


def evaluate(rows, labels, classifier):
    pairs = Counter((row["label"], classifier(row["x"])) for row in rows)
    matrix = [[pairs[actual, predicted] for predicted in labels] for actual in labels]
    correct = sum(matrix[i][i] for i in range(len(labels)))
    return {"accuracy": correct / len(rows), "matrix": matrix}


def posterior(network, evidence):
    """星形网络的精确后验，等价于一次变量消元后的归一化。"""
    labels = network["Disease"]["domain"]
    weights = {}
    for label in labels:
        value = network["Disease"]["cpt"][(label,)]
        for key, observed in evidence.items():
            if key != "Disease" and key in network:
                value *= network[key]["cpt"][(label, observed)]
        weights[label] = value
    total = sum(weights.values())
    return sorted(((label, value / total) for label, value in weights.items()), key=lambda item: -item[1])


def rounded(value, digits=6):
    return round(float(value), digits)


def export_distribution(network, labels):
    return {
        "prior": {label: rounded(network["Disease"]["cpt"][(label,)]) for label in labels},
        "cpt": {
            feature: {label: rounded(network[feature]["cpt"][(label, 1)]) for label in labels}
            for feature in network if feature != "Disease"
        },
    }


def pick_cases(test_rows, bn, tree, labels):
    """从测试集挑少量有解释力的病例：典型、非典型、易混、树错贝叶斯对。"""
    scored = []
    for row in test_rows:
        bpost = posterior(bn, row["x"])
        pred = predict(tree, row["x"])
        positives = sum(row["x"][code] for code in [f for f, _, _ in FEATURES5])
        scored.append((row, bpost, pred, positives))

    used = set()
    picked = []

    def add_case(row, bpost, pred, positives, title, tag):
        used.add(row["id"])
        picked.append({
            "id": row["id"],
            "title": title,
            "tag": tag,
            "age": row["x"]["age"],
            "sex": row["x"]["sex"],
            "x": row["x"],
            "label": row["label"],
            "positives": positives,
            "bnTop": bpost[0][0],
            "bnP": rounded(bpost[0][1]),
            "treeTop": pred["label"],
            "treeConf": rounded(pred["confidence"]),
        })

    def take(title, tag, predicate):
        for row, bpost, pred, positives in scored:
            if row["id"] in used or not predicate(row, bpost, pred, positives):
                continue
            add_case(row, bpost, pred, positives, title, tag)
            return True
        return False

    take("典型病例", "典型", lambda r, b, p, n: n >= 7 and b[0][1] > 0.93 and p["label"] == r["label"])
    take("非典型病例", "非典型", lambda r, b, p, n: 1 <= n <= 3 and b[0][1] > 0.6)
    take("易混病例", "易混", lambda r, b, p, n: 4 <= n <= 6 and len(b) > 1 and b[1][1] > 0.18)
    take("树错·贝叶斯对", "对照", lambda r, b, p, n: p["label"] != r["label"] and b[0][0] == r["label"] and b[0][1] > 0.75)
    take("证据不足", "缺证据", lambda r, b, p, n: 1 <= n <= 2 and b[0][1] < 0.55)
    take("决策树回退", "回退", lambda r, b, p, n: p["fallback"])
    take("贝叶斯误判", "误判", lambda r, b, p, n: b[0][0] != r["label"] and p["label"] == r["label"])

    # 若某类没命中，用剩余病例补足到 8 个，避免前端卡片过少。
    for row, bpost, pred, positives in scored:
        if len(picked) >= 8:
            break
        if row["id"] in used:
            continue
        used.add(row["id"])
        picked.append({
            "id": row["id"], "title": "补充病例", "tag": "补充",
            "age": row["x"]["age"], "sex": row["x"]["sex"], "x": row["x"],
            "label": row["label"], "positives": positives,
            "bnTop": bpost[0][0], "bnP": rounded(bpost[0][1]),
            "treeTop": pred["label"], "treeConf": rounded(pred["confidence"]),
        })
    return picked[:8]


def build_full_model():
    """扫描完整 train.csv，估计 10 类 × 23 个二值证据的 CPT。"""
    codes = [code for code, _, _ in FULL_FEATURES]
    totals = Counter()
    positive = Counter()
    rows = 0
    with io.open(RAW / "train.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name = row["PATHOLOGY"]
            if name not in {en for en, _, _ in FULL_DISEASES}:
                continue
            rows += 1
            totals[name] += 1
            present = set(parse_evidences(row["EVIDENCES"]))
            for code in codes:
                if code in present:
                    positive[name, code] += 1
    print(f"[full] train rows={rows} diseases={len(totals)}")

    alpha = 1.0
    labels = [k for _, _, k in FULL_DISEASES]
    en_by_key = {k: en for en, _, k in FULL_DISEASES}
    prior = {k: rounded((totals[en_by_key[k]] + alpha) / (rows + alpha * len(labels))) for k in labels}
    cpt = {
        code: {k: rounded((positive[en_by_key[k], code] + alpha) / (totals[en_by_key[k]] + 2 * alpha)) for k in labels}
        for code in codes
    }
    return labels, prior, cpt, totals


def full_predict(row_x, features, labels, prior, cpt):
    scores = {}
    for label in labels:
        score = math.log(prior[label])
        for code in features:
            p = cpt[code][label]
            score += math.log(p if row_x[code] else 1 - p)
        scores[label] = score
    peak = max(scores.values())
    weights = {label: math.exp(value - peak) for label, value in scores.items()}
    total = sum(weights.values())
    return sorted(((label, weight / total) for label, weight in weights.items()), key=lambda item: -item[1])


def evaluate_full(labels, prior, cpt):
    codes = [code for code, _, _ in FULL_FEATURES]
    en_by_key = {k: en for en, _, k in FULL_DISEASES}
    key_by_en = {en: k for en, _, k in FULL_DISEASES}
    matrix = [[0] * len(labels) for _ in labels]
    rows = 0
    candidates = []
    with io.open(RAW / "test.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name = row["PATHOLOGY"]
            if name not in key_by_en:
                continue
            rows += 1
            present = set(parse_evidences(row["EVIDENCES"]))
            x = {code: (1 if code in present else 0) for code in codes}
            dist = full_predict(x, codes, labels, prior, cpt)
            actual = key_by_en[name]
            matrix[labels.index(actual)][labels.index(dist[0][0])] += 1
            positives = sum(x.values())
            if actual == "tbc" and dist[0][0] == "tbc" and dist[0][1] > 0.9 and positives >= 6:
                candidates.append((dist[0][1], positives, x, row))
    correct = sum(matrix[i][i] for i in range(len(labels)))
    print(f"[full] test rows={rows} accuracy={correct / rows:.4f}, tb candidates={len(candidates)}")

    if not candidates:
        raise ValueError("没有满足条件的肺结核病例")
    candidates.sort(key=lambda item: (-item[1], abs(item[0] - 0.965)))
    chosen = candidates[0]
    _, positives, x, row = chosen
    dist = full_predict(x, codes, labels, prior, cpt)
    tb_case = {
        "id": f"full-{row['AGE']}y-{row['SEX']}-{positives}",
        "title": "跨数据集病例 · 肺结核",
        "age": int(round(float(row["AGE"]))),
        "sex": "男" if row["SEX"] == "M" else "女",
        "x": x,
        "label": "tbc",
        "positives": positives,
        "posterior": [[label, rounded(prob)] for label, prob in dist],
    }
    return {"accuracy": correct / rows, "matrix": matrix, "rows": rows}, tb_case


def export_tree(tree):
    """把元组键与内部浮点转成 JSON 友好结构，前端按同一逻辑遍历。"""
    def walk(node):
        out = {"label": node["label"], "n": node["n"], "counts": node["counts"]}
        if "children" in node:
            out["feature"] = node["feature"]
            out["gain"] = rounded(node["gain"], 6)
            out["children"] = {str(value): walk(child) for value, child in node["children"].items()}
        return out
    return walk(tree)


def main():
    write_course_subset()
    train, test, features, labels = load_dataset()
    feature_keys = list(features)
    label_keys = list(labels)
    print(f"[load] features={len(feature_keys)} labels={label_keys}")

    bn = estimate_network(train, feature_keys, label_keys, alpha=1.0)
    bn_eval = evaluate(test, label_keys, lambda x: posterior(bn, x)[0][0])
    print(f"[bayes] accuracy={bn_eval['accuracy']:.4f}")

    tree = build_tree(train, list(features) + ["age", "sex"], max_depth=4, min_leaf=8)
    tree_eval = evaluate(test, label_keys, lambda x: predict(tree, x)["label"])
    size = tree_size(tree)
    print(f"[tree] accuracy={tree_eval['accuracy']:.4f} size={size}")

    # 消融：深度 / 最小叶样本 / 平滑系数
    depth_sweep = []
    for depth in (2, 3, 4, 5, None):
        model = build_tree(train, list(features) + ["age", "sex"], max_depth=depth, min_leaf=8)
        acc = evaluate(test, label_keys, lambda x, m=model: predict(m, x)["label"])["accuracy"]
        size_at_depth = tree_size(model)
        depth_sweep.append({**size_at_depth, "depth": "None" if depth is None else depth, "accuracy": rounded(acc)})
    leaf_sweep = []
    for min_leaf in (1, 8, 20, 30, 60):
        model = build_tree(train, list(features) + ["age", "sex"], max_depth=4, min_leaf=min_leaf)
        acc = evaluate(test, label_keys, lambda x, m=model: predict(m, x)["label"])["accuracy"]
        size_at_leaf = tree_size(model)
        leaf_sweep.append({"minLeaf": min_leaf, **size_at_leaf, "accuracy": rounded(acc)})
    alpha_sweep = []
    for alpha in (0.1, 1.0, 5.0, 20.0):
        model = estimate_network(train, feature_keys, label_keys, alpha=alpha)
        acc = evaluate(test, label_keys, lambda x, m=model: posterior(m, x)[0][0])["accuracy"]
        alpha_sweep.append({"alpha": alpha, "accuracy": rounded(acc)})

    cases = pick_cases(test, bn, tree, label_keys)

    # 教程使用的 test-156 放在最前，便于与网站给出的结果逐项对照。
    tutorial_row = test[156]
    tutorial_post = posterior(bn, tutorial_row["x"])
    tutorial_pred = predict(tree, tutorial_row["x"])
    cases.insert(0, {
        "id": tutorial_row["id"], "title": "教程病例", "tag": "教程",
        "age": tutorial_row["x"]["age"], "sex": tutorial_row["x"]["sex"], "x": tutorial_row["x"],
        "label": tutorial_row["label"],
        "positives": sum(tutorial_row["x"][code] for code, _, _ in FEATURES5),
        "bnTop": tutorial_post[0][0], "bnP": rounded(tutorial_post[0][1]),
        "treeTop": tutorial_pred["label"], "treeConf": rounded(tutorial_pred["confidence"]),
    })
    cases = cases[:6]
    print(f"[cases] {[c['title'] for c in cases]}")

    full_labels, full_prior, full_cpt, full_totals = build_full_model()
    full_eval, tb_case = evaluate_full(full_labels, full_prior, full_cpt)

    specific_rules = [
        {
            "conditions": [[feature, value] for feature, value in rule["conditions"]],
            "label": rule["label"], "n": rule["n"], "confidence": rounded(rule["confidence"]),
            "dist": rule["counts"],
        }
        for rule in rules(tree)
    ]

    model = {
        "meta": {
            "title": "DDXPlus 知识表达工作台",
            "generated": "scripts/build_data.py",
            "seed": SEED,
            "trainRows": len(train),
            "testRows": len(test),
            "notice": "仅用于教学，不构成医疗建议或临床决策依据。",
        },
        "features": [{"code": k, "zh": n, "type": t} for k, n, t in FEATURES5],
        "diseases": [{"en": en, "zh": n, "key": k} for en, n, k in DISEASES5],
        "prior": {label: rounded(bn["Disease"]["cpt"][(label,)]) for label in label_keys},
        "cpt": {feature: {label: rounded(bn[feature]["cpt"][(label, 1)]) for label in label_keys} for feature in feature_keys},
        "counts": {
            "total": {label: sum(1 for row in train if row["label"] == label) for label in label_keys},
            "positive": {
                feature: {label: sum(1 for row in train if row["label"] == label and row["x"][feature] == 1) for label in label_keys}
                for feature in feature_keys
            },
            "rows": len(train),
        },
        "tree": export_tree(tree),
        "treeMeta": {"maxDepth": 4, "minLeaf": 8, **size},
        "rules": specific_rules,
        "cases": cases,
        "metrics": {
            "bayes": bn_eval,
            "tree": tree_eval,
            "depthSweep": depth_sweep,
            "leafSweep": leaf_sweep,
            "alphaSweep": alpha_sweep,
        },
        "full": {
            "features": [{"code": k, "zh": n, "type": t} for k, n, t in FULL_FEATURES],
            "diseases": [{"en": en, "zh": n, "key": k} for en, n, k in FULL_DISEASES],
            "prior": full_prior,
            "cpt": full_cpt,
            "metrics": full_eval,
            "counts": {k: full_totals[en] for k, en in [(k, en) for en, _, k in FULL_DISEASES]},
            "tbCase": tb_case,
        },
    }

    DATA.mkdir(exist_ok=True)
    out = DATA / "model.json"
    with io.open(out, "w", encoding="utf-8") as handle:
        json.dump(model, handle, ensure_ascii=False, separators=(",", ":"))
    print(f"[export] {out} ({out.stat().st_size / 1024:.0f} KB)")
    web = ROOT / "web" / "model.js"
    if web.parent.exists():
        with io.open(web, "w", encoding="utf-8") as handle:
            handle.write("/* 由 scripts/build_data.py 生成，勿手工编辑 */\nwindow.MODEL = ")
            json.dump(model, handle, ensure_ascii=False, separators=(",", ":"))
            handle.write(";\n")
        print(f"[export] {web}")


if __name__ == "__main__":
    main()
