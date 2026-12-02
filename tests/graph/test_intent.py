"""ch06 · 八类意图分类器:structured output + 置信度 + 异常/越界回退。"""
import asyncio

from app.graph import intent


class FakeStructuredModel:
    def __init__(self, label: str, confidence: float = 0.9):
        self.label = label
        self.confidence = confidence

    async def ainvoke(self, messages):
        return intent.IntentLabel(intent=self.label, confidence=self.confidence)


class FakeChatModel:
    def __init__(self, label: str, confidence: float = 0.9):
        self.label = label
        self.confidence = confidence

    def with_structured_output(self, schema, method=None):
        return FakeStructuredModel(self.label, self.confidence)


class RaisingChatModel:
    """模拟上游不可用(如欠费 402):构建结构化输出即抛异常。"""

    def with_structured_output(self, schema, method=None):
        raise RuntimeError("upstream 402")


def test_classify_policy_question_guard_downgrades_to_knowledge(settings):
    """政策咨询护栏:「退货政策是什么」是了解规则,LLM 误判退款退货时确定性改判商品咨询。"""
    out = asyncio.run(
        intent.classify("退货政策是什么", settings, lambda s: FakeChatModel("退款退货", 0.83))
    )
    assert out == {"intent": "商品咨询", "confidence": 0.83, "guard": "policy_question"}


def test_classify_real_refund_demand_not_guarded(settings):
    """真办理诉求(含订单号、无咨询词)不降级:缺单号时仍走 interrupt 弹选单卡。"""
    out = asyncio.run(
        intent.classify("订单1001给我退款", settings, lambda s: FakeChatModel("退款退货", 0.95))
    )
    assert out == {"intent": "退款退货", "confidence": 0.95}


def test_classify_after_sales_policy_question_not_guarded(settings):
    """护栏只管退款退货:售后判成售后时保持原样(refund_flow 无单号旁路已兜,不弹卡)。"""
    out = asyncio.run(
        intent.classify("商品坏了怎么维修", settings, lambda s: FakeChatModel("售后", 0.9))
    )
    assert out == {"intent": "售后", "confidence": 0.9}


def test_classify_guard_applies_even_with_order_number(settings):
    """咨询词优先:「订单1001的退货政策是什么」是问规则不是办退款,照样降级。"""
    out = asyncio.run(
        intent.classify(
            "订单1001的退货政策是什么", settings, lambda s: FakeChatModel("退款退货", 0.9)
        )
    )
    assert out["intent"] == "商品咨询" and out.get("guard") == "policy_question"


def test_classify_passes_history_for_coreference(settings):
    """多轮消歧:history 非空时拼进 HumanMessage(「那这个呢」才有上下文可判)。"""
    seen: dict = {}

    class Capturing(FakeStructuredModel):
        async def ainvoke(self, messages):
            seen["content"] = messages[-1].content
            return intent.IntentLabel(intent="订单", confidence=0.9)

    class CapturingChat(FakeChatModel):
        def with_structured_output(self, schema, method=None):
            return Capturing(self.label)

    asyncio.run(
        intent.classify(
            "那这个呢",
            settings,
            lambda s: CapturingChat("订单"),
            history="用户:订单1001到哪了\n客服:已发货",
        )
    )
    assert "订单1001到哪了" in seen["content"]
    assert "那这个呢" in seen["content"]


def test_classify_out_of_range_label_falls_back_to_other(settings):
    """Literal 八类是硬约束:越界标签过不了 pydantic 校验 → 回退「其他」。"""
    out = asyncio.run(intent.classify("你好", settings, lambda s: FakeChatModel("火星语")))
    assert out == {"intent": "其他", "confidence": 0.0}


def test_classify_upstream_failure_falls_back_to_other(settings):
    out = asyncio.run(intent.classify("查订单", settings, lambda s: RaisingChatModel()))
    assert out == {"intent": "其他", "confidence": 0.0}
