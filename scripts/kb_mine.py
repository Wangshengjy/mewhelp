"""uv run python -m scripts.kb_mine [--batch-size N] —— 历史客服对话分批喂 CHAT 模型抽问答对。

每批 ≤N 个会话拼进一个 prompt（默认 20；会话多、抽出的问答对多时单次输出会撞
max_tokens 截断 JSON，报「挖掘模型输出不是合法 JSON」时调小重跑）；模型输出并列
标量数组 questions[]/answers[]（嵌套对象数组会使上游 502），长度不一致按较短截断
并记 warning。结果写 qa_extraction_staging(status=extracted)，等待 kb_dedup 去重
+ 人工审核。
"""

from __future__ import annotations

import argparse

from scripts._common import load_settings, print_header, session_factory_from
from app.kb.pipeline import mine_conversations


def main() -> int:
    parser = argparse.ArgumentParser(description="历史对话挖知识（分批喂 CHAT 模型抽问答对）")
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=20, help="每批会话数（默认 20，输出被截断时调小）")
    args = parser.parse_args()

    print_header("历史对话挖知识 kb_mine")
    settings = load_settings()
    session_factory = session_factory_from(settings)
    result = mine_conversations(session_factory, settings, batch_size=args.batch_size)
    if not result.get("ok"):
        print(f"[error] {result.get('message')}")
        return 1
    print(f"批次号 batch_no={result.get('batch_no')}（去重时可用 --batch 指定）")
    print(result["message"])
    print("下一步：uv run python -m scripts.kb_dedup")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
