"""ch09 · 自动化评估流水线:eval_runs 表 + 两轮趋势对比。

两轮来源(课程定稿:复用既有评估产物 + 新跑一轮):
  --import-existing data/ch04/reports/rag_eval.json
      把 ch04 评估产物里的 hybrid_rerank 指标(Recall@5/MRR@5/Faithfulness/拒答率)
      作为第一轮落 eval_runs,不重跑、不花钱;
  --run
      新跑一轮:240 可答题算 Recall@5/MRR@5(实跑检索,期望段落匹配口径与 ch04 一致),
      60 道 D_absent 题**用 ch09 新闸判拒答**(evidence_confidence < 校准阈值),
      这是对置信度闸的直接评估。生成段 faithfulness 默认不跑(真生成+裁判计费),
      趋势表标「未测」;
  --with-faithfulness
      配合 --run:对当轮可答题(A/B/C/E,与 ch04 忠实度口径一致,D 桶只看拒答)
      用本轮 Top-K 证据真生成回答并调裁判(JUDGE_* 评估通道,与 eval_rag 同款),
      算当轮 faithfulness=1-编造率 落进趋势 JSON。飞轮写回知识库后建议开着跑:
      脏知识可能让检索段变好而生成段劣化,只有忠实度看得见。
      老轮次不回补——metrics 里 None 渲染为「未测」,不编造数字。

用法:
  python -m scripts.eval_flywheel --import-existing data/ch04/reports/rag_eval.json --run
  python -m scripts.eval_flywheel --run --with-faithfulness
产物:data/ch09/reports/eval_trend.txt / .json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.confidence import compute_evidence_confidence  # noqa: E402
from app.eval import judge as judge_module  # noqa: E402
from app.eval.metrics import mrr_at_k, recall_at_k  # noqa: E402
from app.repositories import review_queue as review_queue_repository  # noqa: E402
from scripts._common import load_settings, session_factory_from  # noqa: E402
from scripts.eval_rag import _chat_model, _messages  # noqa: E402

K = 5
WORKERS = 8
GEN_WORKERS = 4
GRADED_BUCKETS = ("A_policy", "B_model", "C_colloquial", "E_multi")


def import_existing(path: Path) -> dict:
    """从 ch04 rag_eval.json 提取 hybrid_rerank 指标作第一轮(不重跑)。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    hr = data["retrieval"]["hybrid_rerank"]
    faith = (data.get("generation", {}).get("faithfulness", {}) or {}).get("hybrid_rerank", {})
    refusal = ((data.get("generation", {}).get("refusal", {}) or {}).get("D_absent", {}) or {}).get("hybrid_rerank", {})
    fabricated_rate = faith.get("fabricated_rate")
    metrics = {
        "recall_at_5": round(float(hr["recall"]), 4),
        "mrr_at_5": round(float(hr["mrr"]), 4),
        "faithfulness": round(1.0 - fabricated_rate, 4) if fabricated_rate is not None else None,
        "refusal_rate": round(float(refusal.get("rate", 0.0)), 4) or None,
        "note": "ch04 基线(生成段裁判口径),导入自 rag_eval.json",
    }
    return {"triggered_by": "手动", "dataset_size": int(data["meta"]["questions"]), "metrics": metrics}


def _evidence_texts(hits: list[dict]) -> list[str]:
    """检索命中 → 裁判输入证据文本(口径与 eval_rag 一致)。"""
    return [f"{hit.get('section_path')}：{hit.get('question')} {hit.get('answer')}".strip() for hit in hits]


def _default_model_fns(settings) -> tuple:
    """评估生成段与裁判同走 JUDGE_* 通道(与 eval_rag 同款),temperature=0 去抖。"""
    return (_messages(_chat_model(settings, settings.judge_model)),
            _messages(_chat_model(settings, settings.judge_model)))


def run_one_round(questions: list[dict], settings, session_factory, *,
                  with_faithfulness: bool = False, model_fns=None) -> dict:
    """新跑一轮:检索段(Recall/MRR,同 ch04 口径) + D 桶置信度闸拒答率。

    with_faithfulness=True 时对可答题(A/B/C/E,与 ch04 忠实度口径一致,D 桶只看拒答)
    用本轮 Top-K 证据真生成回答并调裁判,算当轮 faithfulness=1-编造率落进 metrics;
    全部裁判调用失败(judged=0)时保持 None,不拿旧值充数。
    model_fns=(answerer, judge_fn) 供单测注入 mock;缺省走 JUDGE_* 通道(真上游)。
    """
    import threading

    results: dict[str, dict] = {}
    lock = threading.Lock()

    def _one(item: dict):
        from app.kb import retrieval as kb_retrieval
        try:
            hits = kb_retrieval.search_knowledge(
                session_factory, settings, item["query"],
                strategy=settings.retrieval_strategy, top_k=K)
            conf = compute_evidence_confidence(hits)
            return item, [h.get("section_path", "") for h in hits], conf.score, None, _evidence_texts(hits)
        except Exception as exc:
            return item, [], 0.0, f"{item['id']}: {type(exc).__name__}", []

    errors: list[str] = []
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(_one, q) for q in questions]
        for future in as_completed(futures):
            item, paths, conf_score, error, ev = future.result()
            with lock:
                done += 1
                if done % 30 == 0:
                    print(f"  进度 {done}/{len(questions)}")
                if error:
                    errors.append(error)
                results[item["id"]] = {"bucket": item["bucket"],
                                       "expect": item.get("expect_section") or [],
                                       "paths": paths, "conf": conf_score, "ev": ev,
                                       "should_refuse": bool(item.get("should_refuse"))}

    faithfulness = None
    faith_detail = None
    gen_errors: list[str] = []
    if with_faithfulness:
        answerer, judge_fn = model_fns if model_fns is not None else _default_model_fns(settings)
        counts = {"judged": 0, "fabricated": 0, "call_failed": 0}

        def _judge_one(item: dict):
            try:
                answer = judge_module._answer_with(
                    answerer, judge_module.RAG_ANSWER_SYSTEM, item["query"], results[item["id"]]["ev"])
                verdict = judge_module.judge(
                    judge_fn, item["query"], item.get("expect_points") or [],
                    results[item["id"]]["ev"], answer)
            except Exception as exc:
                with lock:
                    counts["call_failed"] += 1
                    gen_errors.append(f"{item['id']}: {type(exc).__name__}")
                return
            with lock:
                if verdict is None:
                    counts["call_failed"] += 1
                else:
                    counts["judged"] += 1
                    if not verdict["faithful"]:
                        counts["fabricated"] += 1

        graded_items = [q for q in questions if not q.get("should_refuse")]
        with ThreadPoolExecutor(max_workers=GEN_WORKERS) as pool:
            futures = [pool.submit(_judge_one, q) for q in graded_items]
            for future in as_completed(futures):
                future.result()

        if counts["judged"]:
            faithfulness = round(1.0 - counts["fabricated"] / counts["judged"], 4)
        faith_detail = dict(counts)

    graded = [r for r in results.values() if not r["should_refuse"]]
    neg = [r for r in results.values() if r["should_refuse"]]
    recall_scores = [recall_at_k(r["paths"], [[alt for alt in group] for group in r["expect"]], K)
                     for r in graded]
    mrr_scores = [mrr_at_k(r["paths"], [[alt for alt in group] for group in r["expect"]], K)
                  for r in graded]
    threshold = settings.evidence_confidence_threshold
    refused = sum(1 for r in neg if r["conf"] < threshold)
    note = f"ch09 新跑:检索段 {settings.retrieval_strategy},拒答=evidence_confidence<{threshold}(置信度闸)"
    if with_faithfulness:
        note += ";生成段真生成+裁判算当轮忠实度(1-编造率,D 桶不判)"
    metrics = {
        "recall_at_5": round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else None,
        "mrr_at_5": round(sum(mrr_scores) / len(mrr_scores), 4) if mrr_scores else None,
        "faithfulness": faithfulness,
        "refusal_rate": round(refused / len(neg), 4) if neg else None,
        "refusal_threshold": threshold,
        "note": note,
    }
    if faith_detail is not None:
        metrics["faithfulness_detail"] = faith_detail
    return {"triggered_by": "手动", "dataset_size": len(questions), "metrics": metrics,
            "errors": errors + gen_errors}


def trend(runs: list[dict]) -> dict:
    """两轮逐指标对比(最新在后)。"""
    if len(runs) < 2:
        return {"comparable": False, "message": f"仅 {len(runs)} 轮,无法对比"}
    first, second = runs[0], runs[1]
    deltas = {}
    for key in ("recall_at_5", "mrr_at_5", "faithfulness", "refusal_rate"):
        a, b = first["metrics"].get(key), second["metrics"].get(key)
        deltas[key] = {"first": a, "second": b,
                       "delta": round(b - a, 4) if (a is not None and b is not None) else None}
    return {"comparable": True, "deltas": deltas}


def _fmt_metric(value) -> str:
    """指标渲染:None 如实标「未测」,有值原样显示——不编造数字。"""
    return "未测" if value is None else str(value)


def render(rows: list[dict], trend_report: dict) -> str:
    lines = ["ch09 · 自动化评估流水线 · 两轮趋势", ""]
    for run in rows:
        lines.append(f"轮 {run['id']} | {run['triggered_by']} | n={run['dataset_size']} | {run['created_at']}")
        for key, value in run["metrics"].items():
            lines.append(f"    {key:<16} {_fmt_metric(value)}")
        lines.append("")
    if trend_report.get("comparable"):
        lines.append("趋势对比(轮 N-1 → 轮 N):")
        for key, d in trend_report["deltas"].items():
            arrow = "→"
            lines.append(f"    {key:<16} {_fmt_metric(d['first'])} {arrow} {_fmt_metric(d['second'])}"
                         f"  (Δ {_fmt_metric(d['delta'])})")
    else:
        lines.append(trend_report.get("message", ""))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="ch09 评估流水线")
    parser.add_argument("--import-existing", default=None, help="ch04 rag_eval.json(第一轮)")
    parser.add_argument("--run", action="store_true", help="新跑一轮(检索段+置信度闸拒答)")
    parser.add_argument("--with-faithfulness", action="store_true",
                        help="配合 --run:当轮可答题真生成+裁判算 Faithfulness(真上游计费,飞轮写回后建议开启)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default="data/ch09/reports")
    args = parser.parse_args()

    settings = load_settings()
    session_factory = session_factory_from(settings)
    runs = []

    if args.import_existing:
        run = import_existing(ROOT / args.import_existing)
        with session_factory() as session:
            row = review_queue_repository.insert_eval_run(session, **run)
            session.commit()
            run_row = {"id": row.id, **run, "created_at": row.created_at.isoformat() if row.created_at else ""}
        runs.append(run_row)
        print(f"已导入既有产物为第 {row.id} 轮: {run['metrics']}")

    if args.run:
        questions = json.loads((ROOT / "data/ch04/eval_questions.json").read_text(encoding="utf-8"))
        if args.limit:
            questions = questions[: args.limit]
        print(f"新跑一轮:{len(questions)} 题,阈值={settings.evidence_confidence_threshold},"
              f"faithfulness={'开(真生成+裁判)' if args.with_faithfulness else '关(标未测)'}")
        run = run_one_round(questions, settings, session_factory,
                            with_faithfulness=args.with_faithfulness)
        errors = run.pop("errors", None)
        with session_factory() as session:
            row = review_queue_repository.insert_eval_run(session, **run)
            session.commit()
            run_row = {"id": row.id, **run, "created_at": row.created_at.isoformat() if row.created_at else ""}
        runs.append(run_row)
        print(f"新轮已落表(第 {row.id} 轮): {run['metrics']}")
        if errors:
            print(f"异常 {len(errors)} 条(计 0 分): {errors[:5]}")

    # 趋势:无论本轮动作,读全表(也许本轮只补跑了一段)
    with session_factory() as session:
        all_runs = review_queue_repository.list_eval_runs(session, limit=20)
        rows = [{"id": r.id, "triggered_by": r.triggered_by, "dataset_size": r.dataset_size,
                 "metrics": r.metrics,
                 "created_at": r.created_at.isoformat() if r.created_at else ""}
                for r in sorted(all_runs, key=lambda x: x.id)]

    trend_report = trend(rows)
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_trend.json").write_text(
        json.dumps({"runs": rows, "trend": trend_report}, ensure_ascii=False, indent=2), encoding="utf-8")
    text = render(rows, trend_report)
    (out_dir / "eval_trend.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\n产物:{out_dir / 'eval_trend.txt'} / .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
