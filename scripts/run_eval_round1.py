# -*- coding: utf-8 -*-
"""
大模型模拟农户问卷保真度评测 —— 第一轮脚本（画像 A vs. 画像 B）

零第三方依赖（仅使用 Python 标准库）。
快速离线验证（使用合成示例数据 + Mock 接口）：
    python scripts/run_eval_round1.py --mock

真实 API 运行（需设置环境变量 DEEPSEEK_API_KEY 或按提示输入）：
    python scripts/run_eval_round1.py --data data/sample_synthetic.csv
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# ---------------- 默认配置 ----------------
DEFAULT_API_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_TEMPERATURE = 0
DEFAULT_THREADS = 5
# ------------------------------------------

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(REPO_ROOT, "data", "sample_synthetic.csv")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "results", "runtime_output")

# 行为题（答 1=是 0=否）和态度题（答 1-5）。题面沿用 2025 年问卷原文。
BEH = ["q1", "q2", "q3", "q4", "q5", "q6"]
ATT = ["q7", "q8", "q9", "q10"]
QUESTIONS = {
    "q1": "测土配方施肥是否实施？（1=是；0=否）",
    "q2": "植保无人机施药技术是否实施？（1=是；0=否）",
    "q3": "农药减量是否实施？（1=是；0=否）",
    "q4": "您是否参与订单农业？（1=是；0=否）",
    "q5": "您是否购买农业保险？（1=是；0=否）",
    "q6": "您在水稻生产中是否采用过植保服务（请别人或服务组织帮忙打药防病虫）？（1=是；0=否）",
    "q7": "您认为政府对绿色生产补贴力度如何？（1=很小；2=较小；3=一般；4=较大；5=很大）",
    "q8": "有机肥替代化肥带来的水稻生产风险有多大？（1=非常小；2=较小；3=一般；4=较大；5=非常大）",
    "q9": "您是否会向其他农户推荐绿色技术？（1-5，从低到高，1=肯定不会，5=肯定会）",
    "q10": "您认为数字信息和数字技术对农业生产非常重要。（1=完全不同意；2=不太同意；3=一般；4=比较同意；5=非常同意）",
}

# 基线：用样本外另外 666 位真实农户的数据拟合，在相同 100 人测试集上评估
BASE = {
    "q1": {"name": "测土配方施肥", "true_rate": 0.43, "majority_acc": 0.57, "logit100_acc": 0.723, "logit100_mcc": 0.43, "logit666_acc": 0.77, "logit666_mcc": 0.527},
    "q2": {"name": "植保无人机施药", "true_rate": 0.33, "majority_acc": 0.67, "logit100_acc": 0.806, "logit100_mcc": 0.543, "logit666_acc": 0.85, "logit666_mcc": 0.651},
    "q3": {"name": "农药减量", "true_rate": 0.74, "majority_acc": 0.74, "logit100_acc": 0.744, "logit100_mcc": 0.266, "logit666_acc": 0.8, "logit666_mcc": 0.413},
    "q4": {"name": "订单农业", "true_rate": 0.2, "majority_acc": 0.8, "logit100_acc": 0.813, "logit100_mcc": 0.362, "logit666_acc": 0.88, "logit666_mcc": 0.585},
    "q5": {"name": "农业保险", "true_rate": 0.79, "majority_acc": 0.79, "logit100_acc": 0.707, "logit100_mcc": 0.091, "logit666_acc": 0.74, "logit666_mcc": 0.054},
    "q6": {"name": "植保服务", "true_rate": 0.59, "majority_acc": 0.59, "logit100_acc": 0.581, "logit100_mcc": 0.094, "logit666_acc": 0.59, "logit666_mcc": 0.086},
    "q7": {"name": "补贴力度感知", "const": 3, "const_mae": 1.02, "true_mean": 2.54, "true_sd": 1.17},
    "q8": {"name": "有机肥风险感知", "const": 3, "const_mae": 0.7, "true_mean": 3.04, "true_sd": 0.99},
    "q9": {"name": "推荐绿色技术意愿", "const": 4, "const_mae": 0.74, "true_mean": 3.52, "true_sd": 1.05},
    "q10": {"name": "数字技术重要性", "const": 4, "const_mae": 0.69, "true_mean": 3.71, "true_sd": 1.09},
}

SYSTEM = (
    "你要扮演一位真实的四川水稻种植户，接受2025年9月的入户问卷调查。"
    "请完全站在这位农户的立场，按他（她）最可能的真实情况作答，不要按“应该怎么做”来答。"
    "只输出JSON，不要解释。"
)


def build_prompt(persona):
    qs = "\n".join(f"{k}. {v}" for k, v in QUESTIONS.items())
    return (
        f"【你的情况】\n{persona}\n\n【问卷】\n{qs}\n\n"
        '请输出JSON，格式为 {"q1":0或1,"q2":0或1,"q3":0或1,"q4":0或1,"q5":0或1,"q6":0或1,'
        '"q7":1到5,"q8":1到5,"q9":1到5,"q10":1到5}'
    )


def call_api(key, persona, api_url, model, temperature):
    body = json.dumps({
        "model": model,
        "temperature": temperature,
        "max_tokens": 200,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_prompt(persona)},
        ],
    }).encode("utf-8")
    last = ""
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                api_url,
                data=body,
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
            )
            with urllib.request.urlopen(req, timeout=90) as r:
                txt = json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]
            ans = json.loads(txt)
            out = {}
            for q in BEH:
                v = int(ans[q])
                assert v in (0, 1)
                out[q] = v
            for q in ATT:
                v = int(ans[q])
                assert 1 <= v <= 5
                out[q] = v
            return out
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:300]}"
            if e.code in (400, 401, 402, 404):
                raise RuntimeError(last)
        except Exception as e:
            last = repr(e)[:300]
        time.sleep(2 + 3 * attempt)
    raise RuntimeError("连续失败：" + last)


def mock_api(key, persona, api_url="", model="", temperature=0):
    """仅用于离线验证评测管线能否跑通，不代表真实模型输出。"""
    seed = int(hashlib.md5(persona.encode("utf-8")).hexdigest()[:8], 16)
    r = random.Random(seed)
    return {
        **{q: int(r.random() < 0.45) for q in BEH},
        **{q: r.choice([2, 3, 4, 4]) for q in ATT},
    }


# ---------------- 评测指标 ----------------
def mcc(y, p):
    tp = sum(a == 1 and b == 1 for a, b in zip(y, p))
    tn = sum(a == 0 and b == 0 for a, b in zip(y, p))
    fp = sum(a == 0 and b == 1 for a, b in zip(y, p))
    fn = sum(a == 1 and b == 0 for a, b in zip(y, p))
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den if den else 0.0


def acc(y, p):
    return sum(a == b for a, b in zip(y, p)) / len(y)


def mean(x):
    return sum(x) / len(x)


def sd(x):
    if len(x) <= 1:
        return 0.0
    m = mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def rank(x):
    s = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and x[s[j + 1]] == x[s[i]]:
            j += 1
        for k in range(i, j + 1):
            r[s[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else 0.0


def parse_args():
    parser = argparse.ArgumentParser(description="大模型模拟农户问卷：第一轮评测脚本（画像 A/B）")
    parser.add_argument("--data", default=DEFAULT_DATA, help="输入 CSV 数据路径（默认使用合成示例数据）")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="输出目录（默认 results/runtime_output）")
    parser.add_argument("--api-url", default=DEFAULT_API_URL, help="OpenAI 兼容接口地址")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="模型名称（默认 deepseek-chat）")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="采样温度（默认 0）")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="并发请求线程数")
    parser.add_argument("--mock", action="store_true", help="离线 Mock 模式（无需 API Key，验证管线连通性）")
    return parser.parse_args()


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    raw_path = os.path.join(args.out_dir, "raw_responses.jsonl")
    report_path = os.path.join(args.out_dir, "round1_report_output.md")
    bad_path = os.path.join(args.out_dir, "round1_bad_cases.csv")

    with open(args.data, encoding="utf-8-sig") as f:
        farmers = list(csv.DictReader(f))

    mock = args.mock or os.environ.get("MOCK") == "1"
    key = "" if mock else (os.environ.get("DEEPSEEK_API_KEY") or input("请粘贴 DeepSeek API key 后回车：").strip())
    fn = mock_api if mock else call_api

    done = {}
    if os.path.exists(raw_path):
        with open(raw_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    done[(d["id"], d["cond"])] = d["ans"]

    todo = [(f["id"], c) for f in farmers for c in ("A", "B") if (f["id"], c) not in done]
    byid = {f["id"]: f for f in farmers}
    mode_tag = "MOCK 离线验证模式" if mock else f"真实 API 模式 ({args.model})"
    print(f"[{mode_tag}] 共 {len(farmers)} 位农户 × 2 种画像 = {len(farmers) * 2} 次调用，还需调用 {len(todo)} 次")

    def work(t):
        fid, c = t
        return fid, c, fn(key, byid[fid]["画像" + c], args.api_url, args.model, args.temperature)

    if todo:
        fid, c, ans = work(todo[0])
        with open(raw_path, "a", encoding="utf-8") as fo:
            fo.write(json.dumps({"id": fid, "cond": c, "ans": ans}, ensure_ascii=False) + "\n")
            done[(fid, c)] = ans
            print("第 1 次调用成功，开始批量调用…")
            if len(todo) > 1:
                with ThreadPoolExecutor(args.threads) as ex:
                    for n, (fid, c, ans) in enumerate(ex.map(work, todo[1:]), 2):
                        fo.write(json.dumps({"id": fid, "cond": c, "ans": ans}, ensure_ascii=False) + "\n")
                        fo.flush()
                        done[(fid, c)] = ans
                        if n % 20 == 0:
                            print(f"  已完成 {n}/{len(todo)}")

    T = {q: [int(f["真实_" + q]) for f in farmers] for q in BEH + ATT}
    P = {c: {q: [done[(f["id"], c)][q] for f in farmers] for q in BEH + ATT} for c in "AB"}
    old = [int(f["高龄(>=60)"]) for f in farmers]
    low = [int(f["低教育(<=6年)"]) for f in farmers]

    L = []
    w = L.append
    w("# 大模型模拟农户问卷：第一轮评测报告\n")
    w(f"- 模型：{args.model}（{'MOCK 演示' if mock else f'temperature={args.temperature}'}）；样本量：{len(farmers)} 人")
    w("- 画像 A：只给个人和家庭人口特征；画像 B：再加收入、土地、基础设施")
    w("- 参考基线：样本外 666 位真实农户训练的 Logit 模型\n")

    w("## 1. 行为题：AI 预测采纳率 vs. 真实采纳率\n")
    w("| 题目 | 真实 | AI（画像A） | AI（画像B） |")
    w("|---|---|---|---|")
    for q in BEH:
        w(f"| {BASE[q]['name']} | {mean(T[q]):.0%} | {mean(P['A'][q]):.0%} | {mean(P['B'][q]):.0%} |")

    w("\n## 2. 行为题：个体层面逐户对答案（Accuracy & MCC）\n")
    w("| 题目 | 全猜多数准确率 | AI-A 准确率 | AI-B 准确率 | AI-A MCC | AI-B MCC | 100份Logit MCC | 666份Logit MCC |")
    w("|---|---|---|---|---|---|---|---|")
    for q in BEH:
        b = BASE[q]
        w(
            f"| {b['name']} | {b['majority_acc']:.0%} | {acc(T[q], P['A'][q]):.0%} | "
            f"{acc(T[q], P['B'][q]):.0%} | {mcc(T[q], P['A'][q]):.2f} | {mcc(T[q], P['B'][q]):.2f} | "
            f"{b['logit100_mcc']:.2f} | {b['logit666_mcc']:.2f} |"
        )
    for c in "AB":
        w(
            f"\n平均 MCC（画像{c}）：AI {mean([mcc(T[q], P[c][q]) for q in BEH]):.2f}；"
            f"100 份问卷的 Logit {mean([BASE[q]['logit100_mcc'] for q in BEH]):.2f}；"
            f"666 份问卷的 Logit {mean([BASE[q]['logit666_mcc'] for q in BEH]):.2f}"
        )

    w("\n## 3. 态度题（1-5 分李克特量表）\n")
    w("| 题目 | 真实均值(标准差) | AI-B 均值(标准差) | 方差比 | AI-B 平均差 | 常数基线平均差 | Spearman 相关 |")
    w("|---|---|---|---|---|---|---|")
    for q in ATT:
        t, p = T[q], P["B"][q]
        vr = (sd(p) ** 2) / (sd(t) ** 2) if sd(t) > 0 else 0.0
        mae = mean([abs(a - b) for a, b in zip(t, p)])
        cm = mean([abs(a - BASE[q]["const"]) for a in t])
        w(
            f"| {BASE[q]['name']} | {mean(t):.2f} ({sd(t):.2f}) | {mean(p):.2f} ({sd(p):.2f}) | "
            f"{vr:.2f} | {mae:.2f} | {cm:.2f} | {spearman(t, p):.2f} |"
        )

    w("\n## 4. 子群分层准确率（行为题，画像 B）\n")
    w("| 分组 | 准确率 |")
    w("|---|---|")

    def gacc(flag, v, c="B"):
        ok = n = 0
        for q in BEH:
            for i in range(len(farmers)):
                if flag[i] == v:
                    n += 1
                    ok += T[q][i] == P[c][q][i]
        return (ok / n) if n else 0.0

    both = [int(a and b) for a, b in zip(old, low)]
    neither = [int((not a) and (not b)) for a, b in zip(old, low)]
    w(f"| 60 岁及以上 | {gacc(old, 1):.0%} |")
    w(f"| 60 岁以下 | {gacc(old, 0):.0%} |")
    w(f"| 教育 6 年及以下 | {gacc(low, 1):.0%} |")
    w(f"| 教育 6 年以上 | {gacc(low, 0):.0%} |")
    w(f"| 高龄且低教育 | {gacc(both, 1):.0%} |")
    w(f"| 年轻且高教育 | {gacc(neither, 1):.0%} |")

    with open(report_path, "w", encoding="utf-8") as fo:
        fo.write("\n".join(L) + "\n")

    bad = []
    for i, f in enumerate(farmers):
        wrong = [BASE[q]["name"] + f"(真实{T[q][i]}/AI{P['B'][q][i]})" for q in BEH if T[q][i] != P["B"][q][i]]
        bad.append((len(wrong), f["id"], f["高龄(>=60)"], f["低教育(<=6年)"], "；".join(wrong), f["画像B"]))
    bad.sort(reverse=True)
    with open(bad_path, "w", encoding="utf-8-sig", newline="") as fo:
        cw = csv.writer(fo)
        cw.writerow(["行为题答错数", "id", "高龄", "低教育", "错在哪", "画像B"])
        cw.writerows(bad[:10])

    print(f"\n完成！输出文件已写入：\n  - {report_path}\n  - {bad_path}\n  - {raw_path}")


if __name__ == "__main__":
    main()
