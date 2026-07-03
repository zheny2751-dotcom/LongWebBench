#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import json
import math
import time
import base64
import argparse
from pathlib import Path
from typing import List, Tuple, Iterable, Optional
from multiprocessing import Process

from PIL import Image

# 新增：OpenAI SDK（兼容 OpenAI / 兼容模式网关）
from openai import OpenAI


# ----------------------------
# Utilities
# ----------------------------
def encode_image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def safe_mkdirs(*paths: str):
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def _as_dict(obj):
    """
    尽量把 OpenAI SDK 的返回对象转为 dict（兼容不同版本）。
    """
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    try:
        return dict(obj)
    except Exception:
        return {}


def do_one_request_openai(
    payload: dict,
    api_base: str,
    api_key: str,
    timeout: int = 1200,
    stream: bool = False,
    stream_include_usage: bool = True,
    stream_print_chunks: bool = False,
) -> Tuple[Optional[dict], str, str]:
    """
    使用 OpenAI SDK 发起请求，支持流式。
    返回: (response_dict_or_none, status, full_text)
    """
    last_finish_reason = ""
    client = OpenAI(
        api_key=api_key,
        base_url=api_base.rstrip("/"),
    )

    start_time = time.time()
    try:
        if not stream:
            # 非流式（SDK 内部直接请求）
            completion = client.chat.completions.create(timeout=timeout, **payload)
            elapsed = time.time() - start_time
            resp_dict = _as_dict(completion)

            # 统一抽取文本（兼容不同对象形态）
            full_text = ""
            try:
                full_text = completion.choices[0].message.content or ""
            except Exception:
                # fallback：从 dict 中取
                full_text = (
                    (resp_dict.get("choices") or [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    or ""
                )

            print(f"请求成功，耗时{elapsed:.2f}秒")
            return resp_dict, "ok", full_text

        # ----------------------------
        # 流式
        # ----------------------------
        # 重要：stream=True；并请求 usage（若网关/模型支持）
        completion = client.chat.completions.create(
            timeout=timeout,
            stream=True,
            stream_options={"include_usage": bool(stream_include_usage)},
            **payload,
        )

        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        usage_obj = None

        if stream_print_chunks:
            print("AI(stream): ", end="", flush=True)

        for chunk in completion:
            # chunk.choices[0].delta.content 是增量文本
            try:
                if chunk.choices:
                    delta = chunk.choices[0].delta
                    piece = getattr(delta, "content", None) or ""
                    if piece:
                        content_parts.append(piece)
                        if stream_print_chunks:
                            print(piece, end="", flush=True)
                            # ---------- reasoning ----------
                    
                    r_piece = ""
                    if hasattr(delta, "reasoning"):
                        r_piece = delta.reasoning or ""
                    elif isinstance(delta, dict):
                        r_piece = delta.get("reasoning") or ""

                    if r_piece:
                        reasoning_parts.append(r_piece)

                     # ⭐ NEW: try to read finish_reason from THIS chunk
                    fr = getattr(chunk.choices[0], "finish_reason", None)
                    if fr is not None:
                        last_finish_reason = fr
                # usage 通常在最后一个 chunk 上出现（include_usage=True 时）
                if getattr(chunk, "usage", None) is not None:
                    usage_obj = chunk.usage
            except Exception as e:
                # 某些兼容网关返回结构略有差异，尽量不中断
                print(e)

        full_text = "".join(content_parts)
        reasoning_text = "".join(reasoning_parts)
        elapsed = time.time() - start_time

        if stream_print_chunks:
            print("", flush=True)

        # usage 转 dict（若有）
        usage_dict = _as_dict(usage_obj) if usage_obj is not None else None

        # 组装一个“类似非流式”的 response dict，兼容你原有保存逻辑
        resp_dict = {
            "id": f"stream_{int(time.time() * 1000)}",
            "object": "chat.completion",
            "model": payload.get("model", ""),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": full_text},
                    "finish_reason": last_finish_reason,
                    "reasoning_content": reasoning_text
                }
            ],
        }
        if usage_dict:
            resp_dict["usage"] = usage_dict

        print(f"请求成功(流式)，耗时{elapsed:.2f}秒")
        if usage_dict:
            # 可选：打印用量（与你给的示例一致）
            print("--- 请求用量 ---")
            if "prompt_tokens" in usage_dict:
                print(f"输入 Tokens: {usage_dict.get('prompt_tokens')}")
            if "completion_tokens" in usage_dict:
                print(f"输出 Tokens: {usage_dict.get('completion_tokens')}")
            if "total_tokens" in usage_dict:
                print(f"总计 Tokens: {usage_dict.get('total_tokens')}")

        return resp_dict, "ok", full_text

    except Exception as e:
        print(f"请求异常: {e}")
        return None, f"fail:{e}", ""


# ----------------------------
# Core per-item request
# ----------------------------
def build_prompt() -> str:
    return """You are a senior frontend engineer tasked with building high-fidelity, fully interactive mock pages for Goal-Oriented Web Tasks.

Inputs:

1) Webpage screenshot segments:
   - The input consists of multiple screenshot segments, all taken from the same long webpage.
   - These segments are provided in top-to-bottom order.
   - Each segment covers a continuous vertical region of the webpage.
   - Adjacent segments may partially overlap; overlapping regions are provided only to help infer alignment and continuity.

2) A task specification JSON:
   - Describes all tasks that must be supported on the webpage.

3) (Optional) benchmark_account:
   - May be present in the task JSON.

4) (Mandatory) The pixel height of the original long webpage screenshot under a 1920×1080 viewport, in pixels, denoted as:
   FINAL_TARGET_SCROLL_HEIGHT_PX

Your Objective:

- Generate a single HTML file (inline CSS + inline JavaScript) that reproduces the structure, modules, and visual layout of the webpage shown in the screenshots as faithfully as possible, and that forms a long, vertically scrollable page.
- All tasks defined in the task JSON must be fully implemented, including their interactions and verifiable success signals.
- No external resources or network requests are allowed (no CDN, no third-party libraries).
- The initial page render must be deterministic and reproducible.

Auth Logic Conditional Rules (Mandatory):

- Only if the task JSON contains authentication-related tasks:
  - Implement local simulated authentication: registration / login / logout.
- Otherwise:
  - Do not implement any authentication logic (no login/register UI, no auth state machine), to avoid deviating from the screenshot content.

If authentication is required (local simulated auth), all of the following conditions must be met:

- All accounts and password validation must be hard-coded in the HTML source.
- Do not use localStorage or any other storage mechanism to validate credentials.

Registration flow:
- Check for duplicate usernames and emails.
- Both success and failure cases must provide clear, observable UI feedback (text or toast).

Login flow:
- Validate username or email (either one is sufficient) plus password.
- After successful login:
  - Display the username.
  - Hide login and registration buttons.
  - Show a logout button.

Logout flow:
- Clear the session.
- Restore the unauthenticated UI state.

Selectors:
- All critical buttons and input fields must have stable selectors (id or data-testid).

Long Webpage Structure and Layout Reconstruction (Mandatory):

- Single-page constraint:
  - All screenshot segments must be treated as parts of one single continuous webpage.
  - Conceptually stitch all segments together into one complete vertical page.
  - Do not interpret different segments as different webpages or independent pages.

- Overlap handling:
  - Use overlapping regions only for alignment and continuity inference.
  - Any content appearing in overlapping regions must be generated only once in the final HTML.
  - Do not duplicate global elements (such as header, navigation bar, or footer) due to segmentation.

- Reconstruct all major structural modules visible in the screenshots, including but not limited to:
  - Top navigation (header / nav)
  - Sidebar (if present)
  - Main content area
  - Right sidebar (if present)
  - Footer (if present)

- The order of modules, information density, and overall layout should closely match the screenshots.

- Page height must be formed naturally through real structural content (lists, cards, paragraphs, recommendation sections, tables, etc.):
  - Do not artificially increase height using large empty divs.
  - Large image-like areas in the screenshots may be implemented as fixed-size placeholder containers matching the screenshot dimensions, but such placeholders must correspond to explicit business modules (e.g., banner, image-text card section, recommendation slot, chart area).

- If dropdowns or selectors are present:
  - The default value must be empty.
  - A reasonable set of selectable options must be provided.

Length Constraint (Strict, based on original screenshot height):

- FINAL_TARGET_SCROLL_HEIGHT_PX = {FINAL_TARGET_SCROLL_HEIGHT_PX}
- The generated page’s document.body.scrollHeight must satisfy:
  0.9 × FINAL_TARGET_SCROLL_HEIGHT_PX ≤ scrollHeight ≤ 1.1 × FINAL_TARGET_SCROLL_HEIGHT_PX
- Do not approximate length using “number of screens” or viewport multiples.
- The page height must satisfy the constraint at initial HTML render time.
- Do not rely on runtime logic to dynamically add or remove content to adjust height.

Interaction Implementation (Must cover all tasks):

- Fully implement all interaction types involved in the tasks, including but not limited to:
  - Sorting / filtering / searching
  - Pagination / load more
  - Expand / collapse
  - Clicking list items to enter detail views

- Each task’s success_criteria must correspond to a clear, observable feedback signal on the page, such as:
  - Text content changes
  - Count or state changes
  - Module visibility changes
  - Explicit feedback messages (toast or inline text)

Stable Selectors (Mandatory):

- All task-related interactive elements must have stable selectors:
  - Use id or data-testid.
- For repeatable list items or cards:
  - Use attributes such as data-item-id, data-qid, etc.
  - These must support stable targeting for entering detail views or triggering state changes.

Default Value Constraints:

- All components must start with empty or unselected default values.
- For dropdowns, checkboxes, or other inputs requiring options:
  - Provide options as defined in the task JSON.
  - Task-related options should not be selected by default.
  - Prefer not to place task options as the first selectable option, to allow explicit user selection.

Output Requirements (Strict):

- Output only the complete HTML source code.
- Do not use Markdown.
- Do not include any explanatory text outside the code.
- Do not include any random logic.
- All data must be embedded directly within JavaScript arrays or objects inside the HTML.


"""


def build_payload(
    model: str,
    content: list,
    temperature: float,
    top_p: float,
    max_tokens: int,
    use_openai_max_completion_tokens: bool,
) -> dict:
    """
    Some gateways使用 `max_completion_tokens`，有些用 `max_tokens`。
    用开关统一一下，避免 400。
    """
    if model == "claude-sonnet-4-5-20250929" or model == "claude-opus-4-5-20251101":
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "temperature": temperature,
        }
    else:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "temperature": temperature,
            "top_p": top_p,
        }

    if use_openai_max_completion_tokens:
        payload["max_completion_tokens"] = max_tokens
    else:
        payload["max_tokens"] = max_tokens

    return payload


def process_one(
    input_row: dict,
    worker_id: int,
    args: argparse.Namespace,
    output_file: str,
    index_file: str,
    error_idxs: List[int],
    idx: int,
):
    # 构造 prompt
    prompt_text = build_prompt().format(FINAL_TARGET_SCROLL_HEIGHT_PX=input_row["height"])
    user_prompt = f"""
    请基于以下截图和任务json文件生成html源码：
    """
    base_path = Path(args.image_root).parent / "tasks_instruct" 
    filename_raw = input_row["path"]
    json_text_path = os.path.join(base_path,filename_raw+".txt")
    json_text = Path(json_text_path).read_text(encoding="utf-8")

    # 组装 content
    content = [{"type": "text", "text": prompt_text+user_prompt+json_text}]

    for i, x in enumerate(input_row["tiles"], start=1):
        img_path = os.path.join(args.image_root, input_row["path"], x)
        img_b64 = encode_image_to_base64(img_path)

        content.append(
            {
                "type": "text",
                "text": (
                    f"[SEGMENT {i}/{len(input_row['tiles'])}] "
                    "The following image is ONE vertical segment of the SAME single long webpage. "
                    "Adjacent segments may partially overlap (overlap is for alignment only; do NOT duplicate overlapped content).\n"
                ),
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_b64}"},
            }
        )

    payload = build_payload(
        model=args.model_name,
        content=content,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_completion_tokens,
        use_openai_max_completion_tokens=args.use_openai_max_completion_tokens,
    )

    _id = str(Path(input_row["filename"]).stem)
    print(f"[Worker {worker_id}] {_id} 开始请求")

    # 关键改动：用 OpenAI SDK（可流式）
    response, status, full_text = do_one_request_openai(
        payload,
        api_base=args.api_base,
        api_key=args.api_key,
        timeout=args.timeout,
        stream=args.stream,
        stream_include_usage=args.stream_include_usage,
        stream_print_chunks=args.stream_print_chunks,
    )

    if status == "ok" and response:
        # 解析模型返回（统一用 full_text）
        message_content = (full_text or "").strip()

        result = dict(input_row)
        result["mllm_generate"] = message_content
        result["generate_prompt"] = prompt_text

        # 写结果行
        with open(output_file, "a", encoding="utf-8") as fout:
            fout.write(json.dumps(result, ensure_ascii=False) + "\n")

        # 更新 index
        with open(index_file, "w") as fidx:
            fidx.write(str(idx + 1))

        # 另存代码
        code_dir = os.path.join(args.json_output_dir, "html_codes")
        safe_mkdirs(code_dir)
        code_path = os.path.join(code_dir, f"{_id}.html")
        Path(code_path).write_text(message_content, encoding="utf-8")

        # 保存 response（结构化）
        response_dir = os.path.join(args.json_output_dir, "responses")
        safe_mkdirs(response_dir)
        response_path = os.path.join(response_dir, f"{_id}.txt")
        Path(response_path).write_text(json.dumps(response, ensure_ascii=False), encoding="utf-8")

        print(f"[Worker {worker_id}] Processed index: {idx}")
    else:
        print(f"[Worker {worker_id}] 请求失败，不写入jsonl，加入重试队列 idx={idx}, reason={status}")
        if error_idxs is not None:
            error_idxs.append(idx)


# ----------------------------
# Worker & Orchestration
# ----------------------------
def worker_fn(
    worker_id: int,
    inputs: List[dict],
    start_idx: int,
    end_idx: int,
    args: argparse.Namespace,
    index_prefix: str,
    output_prefix: str,
):
    index_file = f"{index_prefix}_{worker_id}.txt"
    output_file = f"{output_prefix}_{worker_id}.jsonl"

    # 断点续跑
    if os.path.exists(index_file):
        try:
            with open(index_file, "r") as f:
                persisted_idx = f.read().strip()
                if persisted_idx.isdigit():
                    start_idx = int(persisted_idx)
        except Exception:
            pass

    error_idxs: List[int] = []

    for idx in range(start_idx, end_idx):
        process_one(
            inputs[idx],
            worker_id,
            args,
            output_file,
            index_file,
            error_idxs,
            idx,
        )

    if args.repeat_try:
        repeat_times = 0
        while repeat_times < args.max_repeat_times and error_idxs:
            new_error_idxs: List[int] = []
            for idx in error_idxs:
                process_one(
                    inputs[idx],
                    worker_id,
                    args,
                    output_file,
                    index_file,
                    new_error_idxs,
                    idx,
                )
            error_idxs = new_error_idxs
            repeat_times += 1


def run_multiprocess(inputs: List[dict], args: argparse.Namespace, need_dir_round: str, json_out_round: str):
    total = len(inputs)
    if total == 0:
        print("无输入数据，跳过本轮。")
        return

    chunk_size = math.ceil(total / args.num_workers)

    processes: List[Process] = []
    for i in range(args.num_workers):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, total)
        if start >= end:
            break
        p = Process(
            target=worker_fn,
            args=(
                i,
                inputs,
                start,
                end,
                args,
                os.path.join(need_dir_round, "data_index_worker"),
                os.path.join(need_dir_round, "generate_worker"),
            ),
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()


def read_json_lines(file: str) -> int:
    with open(file, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def merge_res_to_json(folder_path: str, output_file: str):
    with open(output_file, "w", encoding="utf-8") as outfile:
        for filename in os.listdir(folder_path):
            if filename.endswith(".jsonl") and not filename.startswith("merged"):
                file_path = os.path.join(folder_path, filename)
                with open(file_path, "r", encoding="utf-8") as infile:
                    for line in infile:
                        if line.strip():
                            outfile.write(line)


def filter_exist(input_file: str, merged_file: str, output_file: str, key_field: str = "filename"):
    remove_keys = set()
    if os.path.exists(merged_file):
        with open(merged_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    remove_keys.add(obj.get(key_field))

    with open(input_file, "r", encoding="utf-8") as fa, open(output_file, "w", encoding="utf-8") as out:
        for line in fa:
            if line.strip():
                obj = json.loads(line)
                if obj.get(key_field) not in remove_keys:
                    out.write(json.dumps(obj, ensure_ascii=False) + "\n")


def merge_jsonl_files(file_list: List[str], output_file: str):
    merged_count = 0
    with open(output_file, "w", encoding="utf-8") as out:
        for file in file_list:
            if not os.path.exists(file):
                continue
            with open(file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        out.write(line)
                        merged_count += 1
    print(f"合并完成！共写入 {merged_count} 条记录 -> {output_file}")


# ----------------------------
# CLI & Main
# ----------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multiprocess image-to-code batch runner with argparse & test-limit support."
    )
    # API & model（保持不变）
    parser.add_argument("--api-base", type=str, default="xxxx", help="Gateway base URL")
    parser.add_argument("--api-key", type=str, default=os.environ.get("API_KEY", ""), help="API key (or set env API_KEY)")
    parser.add_argument("--model-name", type=str, default="gpt-5-2025-08-07")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-p", type=float, default=1)
    parser.add_argument("--max-completion-tokens", type=int, default=32000)
    parser.add_argument("--timeout", type=int, default=1200, help="HTTP timeout seconds")
    parser.add_argument(
        "--use_openai_max_completion_tokens",
        action="store_true",
        help="If set, use 'max_completion_tokens' instead of 'max_tokens' in payload",
    )

    # 新增：流式相关参数（不影响你原有参数用法）
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Enable OpenAI SDK streaming mode (chat.completions stream=True).",
    )
    parser.add_argument(
        "--stream-include-usage",
        action="store_true",
        help="If set, request stream_options include_usage=True (if supported by gateway).",
    )
    parser.add_argument(
        "--stream-print-chunks",
        action="store_true",
        help="If set, print streamed tokens to stdout while receiving (may interleave across workers).",
    )

    # Paths & IO（保持不变）
    parser.add_argument("--input-file", type=str, required=True, default="metadata-with-en.jsonl", help="Input JSONL (each line a JSON object)")
    parser.add_argument("--image-root", type=str, required=True, default="/workspace/code_data/fig_to_code/images_render-human/images_render-human", help="Root dir of images")
    parser.add_argument("--need-dir", type=str, required=True, default="./static_res/", help="Working dir for each loop round (e.g., ./static_res/MODEL/ )")
    parser.add_argument("--json-output-dir", type=str, required=True, help="Output dir for merged/final JSONs")

    # Parallel & loop（保持不变）
    parser.add_argument("--num-workers", type=int, default=10)
    parser.add_argument("--repeat-try", action="store_true", help="Enable retry within worker loop")
    parser.add_argument("--max-repeat-times", type=int, default=1)
    parser.add_argument("--loop-until-ratio", type=float, default=0.0, help="Stop if remaining ratio < this value")
    parser.add_argument("--loop-max-times", type=int, default=3)
    parser.add_argument("--continue-from-loop", type=int, default=1, help="Resume from which loop (1 = from start)")

    # Testing（保持不变）
    parser.add_argument("--test-limit", type=int, default=0, help="If >0, only run the first N records of INPUT_FILE")

    return parser.parse_args()


def load_inputs(input_file: str, test_limit: int = 0) -> List[dict]:
    with open(input_file, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f if line.strip()]
    if test_limit and test_limit > 0:
        data = data[:test_limit]
    return data


def main():
    args = parse_args()
    if not args.api_key:
        raise SystemExit("缺少 API Key。请使用 --api-key 或设置环境变量 API_KEY。")

    # 目录准备
    safe_mkdirs(args.need_dir, args.json_output_dir)

    # 加载输入
    all_inputs = load_inputs(args.input_file, args.test_limit)
    TOTAL = len(all_inputs)
    if TOTAL == 0:
        raise SystemExit("输入为空，退出。")

    print(f"当前数据量为 {TOTAL} 条（test-limit={args.test_limit}），准备并行处理。")

    # 初始化循环控制
    loop_times = args.continue_from_loop if args.continue_from_loop > 1 else 1

    current_input_file = args.input_file
    while loop_times <= args.loop_max_times:
        print(f"第 {loop_times} 次循环，模型：{args.model_name}")

        need_dir_round = os.path.join(args.need_dir, str(loop_times))
        json_out_round = os.path.join(args.json_output_dir, str(loop_times))
        safe_mkdirs(need_dir_round, json_out_round)

        if loop_times > 1:
            current_input_file = os.path.join(args.json_output_dir, str(loop_times - 1), "remained.jsonl")

        inputs = load_inputs(current_input_file, 0 if loop_times > 1 else args.test_limit)
        cur_total = len(inputs)
        if cur_total == 0:
            print("本轮没有可处理数据，结束。")
            break

        remain_ratio = cur_total / TOTAL
        print(f"当前剩余数据量 {cur_total}，剩余比例 {remain_ratio:.4f}")
        if remain_ratio < args.loop_until_ratio:
            print(f"剩余比例 {remain_ratio:.4f} < {args.loop_until_ratio}，停止循环。")
            break

        run_multiprocess(inputs, args, need_dir_round, json_out_round)

        merged_path = os.path.join(json_out_round, "merged.jsonl")
        merge_res_to_json(need_dir_round, merged_path)

        remained_path = os.path.join(json_out_round, "remained.jsonl")
        filter_exist(current_input_file, merged_path, remained_path)

        loop_times += 1

        if args.test_limit > 0:
            break

    final_list = [os.path.join(args.json_output_dir, str(i), "merged.jsonl") for i in range(1, loop_times)]
    final_out = os.path.join(args.json_output_dir, "final_merged.jsonl")
    merge_jsonl_files(final_list, final_out)
    print(f"汇总完成：{final_out}")


if __name__ == "__main__":
    main()
