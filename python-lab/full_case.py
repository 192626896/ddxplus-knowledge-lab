"""复现完整 DDXPlus 数据集上的跨病种病例：37 岁男性肺结核。

模型由 scripts/build_data.py 扫描 30 万条训练记录估计；本脚本读取导出结果，
打印先验、似然贡献与后验，便于在报告中逐项核对。
"""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_model():
    return json.loads((ROOT / "data" / "model.json").read_text(encoding="utf-8"))


def pct(value):
    if value >= 0.99995:
        return ">99.99%"
    if value < 0.0001:
        return "<0.01%"
    return f"{value * 100:.2f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=8, help="展示的似然贡献条数")
    args = parser.parse_args()
    model = load_model()["full"]
    case = model["tbCase"]
    diseases = {item["key"]: item["zh"] for item in model["diseases"]}
    features = {item["code"]: item["zh"] for item in model["features"]}
    prior, cpt = model["prior"], model["cpt"]

    print(f"跨数据集病例：{case['age']} 岁 · {case['sex']} · {case['positives']} 项阳性")
    print(f"真实诊断：{diseases[case['label']]}（标签未参与推理）")
    print("\n阳性证据与似然 P(证据=是 | 疾病)")
    header = "".join(f"{diseases[d]:>10s}" for d in ["tbc", "pneu", "bron", "urti"])
    print(f"{'证据':<12s}{header}")
    for code, value in case["x"].items():
        if value != 1:
            continue
        def cell(value):
            return f"{'<0.1%':>9s}" if value < 0.001 else f"{value * 100:8.1f}%"
        row = "".join(cell(cpt[code][d]) for d in ["tbc", "pneu", "bron", "urti"])
        print(f"{features[code]:<12s}{row}")

    # 只统计阳性证据：看它把肺结核相对其他九类推高了多少。
    contributions = []
    for code, value in case["x"].items():
        if value != 1:
            continue
        p = cpt[code]["tbc"]
        avg = sum(cpt[code][d] for d in diseases if d != "tbc") / (len(diseases) - 1)
        contributions.append((math.log(p / max(avg, 1e-12)), features[code], p, p / max(avg, 1e-12)))
    contributions.sort(reverse=True)
    print(f"\n把肺结核推得最高的 {args.top} 项阳性证据")
    for score, name, likelihood, ratio in contributions[:args.top]:
        shown = ">999×" if ratio > 999 else f"{ratio:.2f}×"
        print(f"  {name:<12s}似然 {likelihood * 100:6.1f}%   似然比 {shown:>7s}    log {score:+.2f}")

    print("\n后验分布")
    for key, probability in case["posterior"]:
        bar = "█" * round(probability * 30)
        print(f"  {diseases[key]:<10s}{bar:<30s}{pct(probability):>8s}")

    metrics = model["metrics"]
    print(f"\n完整测试集（{metrics['rows']} 例 / 10 类）准确率：{metrics['accuracy']:.2%}")
    print("注：DDXPlus 为合成数据，类别比例接近均匀，不能当作真实人群发病率。")


if __name__ == "__main__":
    main()
