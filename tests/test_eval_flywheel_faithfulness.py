"""ch09 · 评估流水线 --with-faithfulness 开关单测（mock judge / mock 检索，不碰真上游）。

开启：对当轮可答题（A/B/C/E，与 ch04 忠实度口径一致，D 桶只看拒答）真生成+裁判，
算当轮 faithfulness=1-编造率 落 metrics 并经 main() 写进趋势 JSON；
关闭：faithfulness 保持 None 且不构造任何模型（零上游成本）；
渲染：None 如实标「未测」，有值原样显示——不编造数字。
"""

import json

from app.database import build_engine, build_session_factory
from app.models import Base
from app.repositories import review_queue as review_queue_repository
from scripts import eval_flywheel

SQLITE_URL = "sqlite+pysqlite:///:memory:"

QUESTIONS = [
    {"id": "A1", "bucket": "A_policy", "query": "退货政策是什么样的",
     "expect_section": [["退货政策"]], "expect_points": ["7 天无理由"], "should_refuse": False},
    {"id": "A2", "bucket": "B_model", "query": "退款多久到账",
     "expect_section": [["如何申请退款"]], "expect_points": ["原路退回"], "should_refuse": False},
    {"id": "D1", "bucket": "D_absent", "query": "猫粮保质期到具体哪一天",
     "expect_section": [], "expect_points": [], "should_refuse": True},
]

HITS = [{"section_path": "退货政策", "question": "退货", "answer": "7 天无理由", "score": 0.9}]

FAITHFUL = {"covered_points": ["7 天无理由"], "faithful": True, "fabricated_points": [], "reason": "有据"}


class FakeResponse:
    def __init__(self, content):
        self.content = content


class SettingsStub:
    """run_one_round 只用这两个字段；模型构造在测试里被注入/断言不调用。"""

    retrieval_strategy = "hybrid_rerank"
    evidence_confidence_threshold = 0.138


def fake_search(factory, settings, query, strategy=None, top_k=None):
    """库内题召回 HITS，库外题（D 桶）空召回 → 置信度 0 < 阈值 → 拒答。"""
    return [] if query.startswith("猫粮") else HITS


def make_answerer(calls):
    def answerer(messages, temperature=0.0):
        calls.append("answer")
        return FakeResponse("7 天无理由[1]")
    return answerer


def make_judge_fn(payloads):
    """真 judge() 解析路径：按调用次序回 JSON（耗尽后复用最后一个）。"""
    state = {"n": 0}

    def judge_fn(messages, temperature=0.0):
        payload = payloads[min(state["n"], len(payloads) - 1)]
        state["n"] += 1
        return FakeResponse(json.dumps(payload, ensure_ascii=False))

    return judge_fn


# ---------------------------------------------------------------------------
# run_one_round 开关逻辑
# ---------------------------------------------------------------------------

def test_flag_off_keeps_none_and_never_touches_upstream(session_factory, monkeypatch):
    monkeypatch.setattr("app.kb.retrieval.search_knowledge", fake_search)

    def _boom(settings):
        raise AssertionError("关闭开关不应构造任何评估模型（零上游成本）")

    monkeypatch.setattr(eval_flywheel, "_default_model_fns", _boom)

    run = eval_flywheel.run_one_round(QUESTIONS, SettingsStub(), session_factory, with_faithfulness=False)

    metrics = run["metrics"]
    assert metrics["faithfulness"] is None
    assert "faithfulness_detail" not in metrics
    assert metrics["refusal_rate"] == 1.0, "检索段/拒答段行为不受开关影响"


def test_flag_on_judges_graded_only_and_writes_faithfulness(session_factory, monkeypatch):
    monkeypatch.setattr("app.kb.retrieval.search_knowledge", fake_search)
    calls = []
    evidence_seen = []

    def fake_judge(model_fn, query, points, evidence, answer):
        evidence_seen.append(evidence)
        faithful = query != QUESTIONS[0]["query"]  # A1 判编造，A2 判忠实（按 query 定，规避线程序）
        return {"covered_points": [], "faithful": faithful,
                "fabricated_points": [] if faithful else ["凭空数值"], "reason": "判据"}

    monkeypatch.setattr(eval_flywheel.judge_module, "judge", fake_judge)
    model_fns = (make_answerer(calls), lambda messages, temperature=0.0: FakeResponse(""))

    run = eval_flywheel.run_one_round(QUESTIONS, SettingsStub(), session_factory,
                                      with_faithfulness=True, model_fns=model_fns)

    metrics = run["metrics"]
    assert metrics["faithfulness"] == 0.5  # 1 - 1/2
    assert metrics["faithfulness_detail"] == {"judged": 2, "fabricated": 1, "call_failed": 0}
    assert calls.count("answer") == 2, "D 桶只看拒答，不生成不裁判"
    assert evidence_seen[0][0].startswith("退货政策"), "裁判证据来自本轮检索命中（脏知识写回也能被看见）"


def test_flag_on_all_judge_failures_keeps_none(session_factory, monkeypatch):
    monkeypatch.setattr("app.kb.retrieval.search_knowledge", fake_search)
    monkeypatch.setattr(eval_flywheel.judge_module, "judge", lambda *args, **kwargs: None)
    model_fns = (make_answerer([]), lambda messages, temperature=0.0: FakeResponse(""))

    run = eval_flywheel.run_one_round(QUESTIONS, SettingsStub(), session_factory,
                                      with_faithfulness=True, model_fns=model_fns)

    assert run["metrics"]["faithfulness"] is None, "judged=0 时不拿旧值充数"
    assert run["metrics"]["faithfulness_detail"] == {"judged": 0, "fabricated": 0, "call_failed": 2}


def test_flag_on_answerer_crash_counts_as_call_failed(session_factory, monkeypatch):
    monkeypatch.setattr("app.kb.retrieval.search_knowledge", fake_search)

    def broken_answerer(messages, temperature=0.0):
        raise RuntimeError("boom")

    model_fns = (broken_answerer, lambda messages, temperature=0.0: FakeResponse(""))

    run = eval_flywheel.run_one_round(QUESTIONS, SettingsStub(), session_factory,
                                      with_faithfulness=True, model_fns=model_fns)

    assert run["metrics"]["faithfulness"] is None
    assert run["metrics"]["faithfulness_detail"]["call_failed"] == 2
    assert run["errors"], "生成异常进 errors 汇报，不静默吞掉"


# ---------------------------------------------------------------------------
# main() 落盘：趋势 JSON
# ---------------------------------------------------------------------------

def _setup_main(tmp_path, monkeypatch, session_factory):
    questions_path = tmp_path / "data" / "ch04" / "eval_questions.json"
    questions_path.parent.mkdir(parents=True)
    questions_path.write_text(json.dumps(QUESTIONS, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(eval_flywheel, "ROOT", tmp_path)
    monkeypatch.setattr(eval_flywheel, "load_settings", lambda: SettingsStub())
    monkeypatch.setattr(eval_flywheel, "session_factory_from", lambda settings: session_factory)
    monkeypatch.setattr("app.kb.retrieval.search_knowledge", fake_search)


def _seed_baseline(session_factory):
    with session_factory() as session:
        review_queue_repository.insert_eval_run(
            session, triggered_by="手动", dataset_size=300,
            metrics={"recall_at_5": 0.8542, "mrr_at_5": 0.7349, "faithfulness": 0.9918,
                     "refusal_rate": 1.0, "note": "ch04 基线(生成段裁判口径)"})
        session.commit()


def test_main_with_flag_writes_faithfulness_into_trend_json(tmp_path, monkeypatch, session_factory):
    _setup_main(tmp_path, monkeypatch, session_factory)
    _seed_baseline(session_factory)
    monkeypatch.setattr(eval_flywheel, "_default_model_fns", lambda settings: (
        make_answerer([]), make_judge_fn([FAITHFUL, FAITHFUL])))
    monkeypatch.setattr("sys.argv", ["eval_flywheel", "--run", "--with-faithfulness"])

    assert eval_flywheel.main() == 0

    report = json.loads(
        (tmp_path / "data" / "ch09" / "reports" / "eval_trend.json").read_text(encoding="utf-8"))
    metrics = report["runs"][-1]["metrics"]
    assert metrics["faithfulness"] == 1.0
    assert metrics["faithfulness_detail"]["judged"] == 2
    assert report["trend"]["deltas"]["faithfulness"] == {"first": 0.9918, "second": 1.0, "delta": 0.0082}


def test_main_without_flag_keeps_none_in_trend_json(tmp_path, monkeypatch, session_factory):
    _setup_main(tmp_path, monkeypatch, session_factory)

    def _boom(settings):
        raise AssertionError("不开开关不应构造任何评估模型")

    monkeypatch.setattr(eval_flywheel, "_default_model_fns", _boom)
    monkeypatch.setattr("sys.argv", ["eval_flywheel", "--run"])

    assert eval_flywheel.main() == 0

    report = json.loads(
        (tmp_path / "data" / "ch09" / "reports" / "eval_trend.json").read_text(encoding="utf-8"))
    assert report["runs"][-1]["metrics"]["faithfulness"] is None
    assert "faithfulness_detail" not in report["runs"][-1]["metrics"]


# ---------------------------------------------------------------------------
# render：None → 「未测」，有值原样（不编造数字）
# ---------------------------------------------------------------------------

def test_render_marks_untested_faithfulness():
    rows = [{"id": 2, "triggered_by": "手动", "dataset_size": 3, "created_at": "2026-12-01T00:00:00",
             "metrics": {"recall_at_5": 0.9, "faithfulness": None, "refusal_rate": 1.0}}]
    text = eval_flywheel.render(rows, {"comparable": False, "message": "仅 1 轮,无法对比"})
    assert "faithfulness" in text and "未测" in text
    assert "None" not in text, "None 不允许直接漏到人读报告里"
    assert "0.9" in text


def test_render_shows_measured_faithfulness():
    rows = [{"id": 3, "triggered_by": "手动", "dataset_size": 3, "created_at": "2026-12-01T00:00:00",
             "metrics": {"recall_at_5": 0.9, "faithfulness": 0.9876, "refusal_rate": 1.0}}]
    text = eval_flywheel.render(rows, {"comparable": False, "message": ""})
    assert "0.9876" in text
    assert "未测" not in text


def test_render_trend_delta_with_untested_second_round():
    trend = {"comparable": True,
             "deltas": {"faithfulness": {"first": 0.9918, "second": None, "delta": None}}}
    text = eval_flywheel.render([], trend)
    assert "0.9918 → 未测" in text
    assert "(Δ 未测)" in text
