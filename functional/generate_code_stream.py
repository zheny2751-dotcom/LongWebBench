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
import requests
from PIL import Image

# OpenAI-compatible SDK (for streaming)
try:
    from openai import OpenAI
except Exception:
    OpenAI = None


# ----------------------------
# Utilities
# ----------------------------
def encode_image_to_base64(image_path: str) -> str:
    with open(image_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


def safe_mkdirs(*paths: str):
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def _safe_json(obj) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        return str(obj)


# ----------------------------
# HTTP (non-stream) request
# ----------------------------
def do_one_request_http(
    payload: dict,
    api_base: str,
    api_key: str,
    timeout: int = 1200
) -> Tuple[Optional[dict], str]:
    """
    Simple POST wrapper. Return (json, 'ok') or (None, 'fail:xxx')
    """
    url = f"{api_base.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    start_time = time.time()
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        elapsed = time.time() - start_time
        if resp.status_code == 200:
            print(f"请求成功，耗时{elapsed:.2f}秒")
            return resp.json(), "ok"
        else:
            msg = f"code {resp.status_code} - {resp.text}"
            print(f"请求失败: {msg}")
            return None, f"fail:{msg}"
    except Exception as e:
        print(f"请求异常: {e}")
        return None, f"fail:{e}"


# ----------------------------
# SDK streaming request
# ----------------------------
def do_one_request_stream(
    payload: dict,
    api_base: str,
    api_key: str,
    timeout: int = 1200,
    stream_print: bool = False,
    include_usage: bool = True,
    worker_id: Optional[int] = None,
) -> Tuple[Optional[dict], str]:
    """
    Use OpenAI Python SDK in OpenAI-compatible mode, stream=True.
    Return a response dict shaped like HTTP response:
      {
        "choices":[{"message":{"content": full_text}}],
        "usage": {...}  # if available
      }
    """
    last_finish_reason =""
    if OpenAI is None:
        return None, "fail:openai_sdk_not_installed"

    # Note: timeout handling differs across SDK versions. We keep it best-effort.
    try:
        client = OpenAI(api_key=api_key, base_url=api_base.rstrip("/"))
    except Exception as e:
        return None, f"fail:init_client:{e}"

    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    usage_obj = None

    # Build SDK kwargs from payload
    # payload is already OpenAI-compatible: {"model","messages","temperature","top_p", "max_tokens"/"max_completion_tokens"}
    kwargs = dict(payload)
    kwargs["stream"] = True
    if include_usage:
        kwargs["stream_options"] = {"include_usage": True}

    # Best-effort: apply timeout if SDK supports it (varies by version)
    # We will not fail if unsupported.
    try:
        completion = client.chat.completions.create(**kwargs, timeout=timeout)
    except TypeError:
        # Older SDK: no timeout kw in create
        try:
            completion = client.chat.completions.create(**kwargs)
        except Exception as e:
            return None, f"fail:stream_create:{e}"
    except Exception as e:
        return None, f"fail:stream_create:{e}"

    # Stream read
    start_time = time.time()
    try:
        prefix = f"[Worker {worker_id}] " if worker_id is not None else ""
        if stream_print:
            print(f"{prefix}AI(stream): ", end="", flush=True)

        for chunk in completion:
            # choices content
            try:
                if getattr(chunk, "choices", None):
                    delta = chunk.choices[0].delta
                    piece = getattr(delta, "content", None) or ""
                    if piece:
                        if stream_print:
                            print(piece, end="", flush=True)
                        content_parts.append(piece)

                    r_piece = ""
                    if hasattr(delta, "reasoning"):
                        r_piece = delta.reasoning or ""
                    elif isinstance(delta, dict):
                        r_piece = delta.get("reasoning") or ""

                    if r_piece:
                        reasoning_parts.append(r_piece)

                # usage (typically arrives in a chunk where chunk.usage is not None)
                if getattr(chunk, "usage", None) is not None:
                    usage_obj = chunk.usage
                 # ⭐ NEW: try to read finish_reason from THIS chunk
                fr = getattr(chunk.choices[0], "finish_reason", None)
                if fr is not None:
                    last_finish_reason = fr
            except Exception:
                # Ignore chunk parse issues, continue streaming
                continue

        elapsed = time.time() - start_time
        if stream_print:
            print("")  # newline after streaming text
        print(f"{prefix}请求成功(流式)，耗时{elapsed:.2f}秒")

        full_text = "".join(content_parts)
        reasoning_text = "".join(reasoning_parts)
        resp = {
            "choices": [
                {"message": {"content": full_text},
            "reasoning_content": reasoning_text,
            "finish_reason":last_finish_reason
            }
            ],

        }

        # Normalize usage if present
        if usage_obj is not None:
            try:
                # usage_obj may be pydantic-like; try to convert
                if hasattr(usage_obj, "model_dump"):
                    resp["usage"] = usage_obj.model_dump()
                elif isinstance(usage_obj, dict):
                    resp["usage"] = usage_obj
                else:
                    # best-effort attribute extraction
                    resp["usage"] = {
                        "prompt_tokens": getattr(usage_obj, "prompt_tokens", None),
                        "completion_tokens": getattr(usage_obj, "completion_tokens", None),
                        "total_tokens": getattr(usage_obj, "total_tokens", None),
                    }
            except Exception:
                pass

        return resp, "ok"
    except Exception as e:
        return None, f"fail:stream_iter:{e}"


def do_one_request(
    payload: dict,
    api_base: str,
    api_key: str,
    timeout: int = 1200,
    stream: bool = False,
    stream_print: bool = False,
    stream_include_usage: bool = True,
    worker_id: Optional[int] = None,
) -> Tuple[Optional[dict], str]:
    """
    Unified entry. If stream=True -> SDK streaming, else -> HTTP.
    """
    if stream:
        return do_one_request_stream(
            payload=payload,
            api_base=api_base,
            api_key=api_key,
            timeout=timeout,
            stream_print=stream_print,
            include_usage=stream_include_usage,
            worker_id=worker_id,
        )
    return do_one_request_http(payload=payload, api_base=api_base, api_key=api_key, timeout=timeout)


# ----------------------------
# Core per-item request
# ----------------------------
def build_prompt() -> str:
    return """You are a senior frontend engineer tasked with building high-fidelity, fully interactive mock pages for Goal-Oriented Long Web Tasks.

Inputs

1. A full-page long webpage screenshot  
   - The generated webpage should match the reference image as closely as possible in structure and appearance.  
   - The total page length must be consistent with the reference.

2. A task specification JSON  
   - Contains descriptions of all tasks that must be supported by the webpage.

3. (Optional) benchmark_account  
   - May be present in the task JSON.

4. (Required) Original long webpage height under a 1920×1080 viewport, in pixels:  
   FINAL_TARGET_SCROLL_HEIGHT_PX

Your Objective

- Generate a single HTML file (inline CSS + inline JavaScript).
- Reproduce the structure, modules, and visual layout of the screenshot as faithfully as possible.
- The page must be a long, vertically scrollable webpage.
- All tasks defined in the task JSON must be fully implemented, including their interactions and verifiable success signals.
- No external resources or network requests are allowed:
  - No CDN
  - No third-party libraries
- The initial page render must be deterministic and reproducible.

Auth Logic Rules (Mandatory)

When to implement auth
- Only implement authentication logic if and only if the task JSON includes auth-related tasks.
- If auth tasks are not present:
  - Do not implement any login / registration UI
  - Do not implement any auth state logic

If auth is required, all conditions below must be satisfied

- All accounts and passwords must be hard-coded in the HTML source
- Do not use localStorage or any external storage for credential validation

Registration
- Check for duplicate usernames and emails
- Both success and failure must provide clear, observable UI feedback
  - e.g., inline messages or toast notifications

Login
- Validate (username or email — one is sufficient) + password
- After successful login:
  - Display the username
  - Hide login / register buttons
  - Show a logout button

Logout
- Clear the session
- Restore the unauthenticated UI state

Selectors
- All critical buttons and input fields must have stable selectors
  - id or data-testid

Page Structure & Layout Fidelity (Mandatory)

- Reconstruct all major structural modules visible in the screenshot, including but not limited to:
  - Header / navigation bar
  - Sidebar (if present)
  - Main content area
  - Right sidebar (if present)
  - Footer (if present)
- Module order, information density, and hierarchy should closely match the screenshot.
- Page height must be achieved through real structural content, such as:
  - Lists
  - Cards
  - Text blocks
  - Tables
  - Recommendation sections
- Do not artificially pad height using large empty div elements.
- Large image-like regions in the screenshot may be implemented as fixed-size placeholders, but:
  - They must correspond to real business modules (e.g., banner, featured section, chart area).
- For dropdowns / selectors:
  - Default value must be empty
  - Provide reasonable selectable options

Length Constraint (Strict)

- FINAL_TARGET_SCROLL_HEIGHT_PX is the reference height.
- The generated page must satisfy:

  0.9 × FINAL_TARGET_SCROLL_HEIGHT_PX ≤ document.body.scrollHeight ≤ 1.1 × FINAL_TARGET_SCROLL_HEIGHT_PX

- Do not approximate length by “number of screens” or viewport multiples.
- Page height must already satisfy the constraint on initial render.
- Do not dynamically add or remove content at runtime to adjust height.

Interaction Implementation (Mandatory)

- Fully implement all interaction types required by the task JSON, including but not limited to:
  - Sorting / filtering / searching
  - Pagination / load more
  - Expand / collapse
  - Clicking list items to enter detail views
- Every task’s success_criteria must correspond to a clear, observable signal, such as:
  - Text changes
  - Counter or state changes
  - Module visibility changes
  - Explicit feedback messages (toast or inline)

Stable Selectors (Mandatory)

- All task-related interactive elements must have stable selectors:
  - id or data-testid
- For repeatable items (lists, cards):
  - Use attributes such as data-item-id, data-qid, etc.
  - This must support stable targeting for detail navigation or state changes

Default Value Rules

- All components must start with empty or unselected default values
- For dropdowns, checkboxes, or similar inputs:
  - Provide options defined in the task JSON
  - Task-related options should not be the default
  - Prefer not to place task options as the first selectable item

Output Requirements (Strict)

- Output only the complete HTML source code
- No Markdown
- No explanations or comments outside the code
- No randomness
- All data must be embedded directly in JavaScript arrays or objects within the HTML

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
    if model == "claude-sonnet-4-5-20250929":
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
    img_path = os.path.join(args.image_root, input_row["filename"])
    img = Image.open(img_path)
    width, height = img.size

    # 构造 prompt
    prompt_text = build_prompt().format(FINAL_TARGET_SCROLL_HEIGHT_PX=height)
    user_prompt = f"""
    请基于以下截图和任务json文件生成html源码：
    """

    base_path = Path(args.image_root).parent / "tasks_instruct" 
    filename_raw = input_row["filename"]
    json_text_path = os.path.join(base_path,filename_raw).replace(".jpg",".txt")
    json_text = Path(json_text_path).read_text(encoding="utf-8")
    print(prompt_text)
    print(user_prompt)
    print(json_text)

    # 组装内容
    content = [{"type": "text", "text": prompt_text+user_prompt+json_text}]


    img_b64 = encode_image_to_base64(img_path)
    content.append({
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{img_b64}"}
    })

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

    response, status = do_one_request(
        payload,
        api_base=args.api_base,
        api_key=args.api_key,
        timeout=args.timeout,
        stream=args.stream,
        stream_print=args.stream_print,
        stream_include_usage=args.stream_include_usage,
        worker_id=worker_id,
    )

    if args.debug_print_response:
        print(f"[Worker {worker_id}] raw_response={_safe_json(response)}")

    if status == "ok" and response:
        message_content = response.get("choices", [{}])[0].get("message", {}).get("content", "")
        result = dict(input_row)
        result["mllm_generate"] = (message_content or "").strip()
        result["generate_prompt"] = prompt_text

        # 若有 usage，顺便落盘（便于后续统计）
        if args.stream and isinstance(response.get("usage"), dict):
            result["usage"] = response["usage"]

        # 写结果行
        with open(output_file, 'a', encoding='utf-8') as fout:
            fout.write(json.dumps(result, ensure_ascii=False) + '\n')

        # 更新 index
        with open(index_file, 'w') as fidx:
            fidx.write(str(idx + 1))

        # 另存代码
        code_dir = os.path.join(args.json_output_dir, "html_codes")
        safe_mkdirs(code_dir)
        code_path = os.path.join(code_dir, f"{_id}.html")
        Path(code_path).write_text(message_content, encoding="utf-8")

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
            with open(index_file, 'r') as f:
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
    with open(file, 'r', encoding='utf-8') as f:
        return sum(1 for _ in f)


def merge_res_to_json(folder_path: str, output_file: str):
    with open(output_file, 'w', encoding='utf-8') as outfile:
        for filename in os.listdir(folder_path):
            if filename.endswith(".jsonl") and not filename.startswith('merged'):
                file_path = os.path.join(folder_path, filename)
                with open(file_path, 'r', encoding='utf-8') as infile:
                    for line in infile:
                        if line.strip():
                            outfile.write(line)


def filter_exist(input_file: str, merged_file: str, output_file: str, key_field: str = "filename"):
    remove_keys = set()
    if os.path.exists(merged_file):
        with open(merged_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    remove_keys.add(obj.get(key_field))

    with open(input_file, 'r', encoding='utf-8') as fa, open(output_file, 'w', encoding='utf-8') as out:
        for line in fa:
            if line.strip():
                obj = json.loads(line)
                if obj.get(key_field) not in remove_keys:
                    out.write(json.dumps(obj, ensure_ascii=False) + '\n')


def merge_jsonl_files(file_list: List[str], output_file: str):
    merged_count = 0
    with open(output_file, 'w', encoding='utf-8') as out:
        for file in file_list:
            if not os.path.exists(file):
                continue
            with open(file, 'r', encoding='utf-8') as f:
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
    # API & model
    parser.add_argument("--api-base", type=str, default="xxx", help="Gateway base URL")
    parser.add_argument("--api-key", type=str, default=os.environ.get("API_KEY", ""), help="API key (or set env API_KEY)")
    parser.add_argument("--model-name", type=str, default="gpt-5-2025-08-07")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-p", type=float, default=1)
    parser.add_argument("--max-completion-tokens", type=int, default=32000)
    parser.add_argument("--timeout", type=int, default=12000, help="HTTP timeout seconds")
    parser.add_argument("--use_openai_max_completion_tokens", action="store_true",
                        help="If set, use 'max_completion_tokens' instead of 'max_tokens' in payload")

    # NEW: streaming controls (do not change existing args usage)
    parser.add_argument("--stream", action="store_true",
                        help="Enable streaming via OpenAI SDK (OpenAI-compatible endpoints).")
    parser.add_argument("--stream-print", action="store_true",
                        help="Print streamed tokens to stdout (not recommended with multi-process; output may interleave).")
    parser.add_argument("--stream-include-usage", action="store_true",
                        help="Request usage in stream_options; if available, saved into result['usage'].")

    # NEW: debug print
    parser.add_argument("--debug-print-response", action="store_true",
                        help="Print raw response object for debugging.")

    # Paths & IO
    parser.add_argument("--input-file", type=str, required=True, default="metadata-with-en.jsonl",
                        help="Input JSONL (each line a JSON object)")
    parser.add_argument("--image-root", type=str, required=True,
                        default="/workspace/code_data/fig_to_code/images_render-human/images_render-human",
                        help="Root dir of images")
    parser.add_argument("--need-dir", type=str, required=True, default="./static_res/",
                        help="Working dir for each loop round (e.g., ./static_res/MODEL/ )")
    parser.add_argument("--json-output-dir", type=str, required=True, help="Output dir for merged/final JSONs")

    # Parallel & loop
    parser.add_argument("--num-workers", type=int, default=10)
    parser.add_argument("--repeat-try", action="store_true", help="Enable retry within worker loop")
    parser.add_argument("--max-repeat-times", type=int, default=1)
    parser.add_argument("--loop-until-ratio", type=float, default=0.0, help="Stop if remaining ratio < this value")
    parser.add_argument("--loop-max-times", type=int, default=3)
    parser.add_argument("--continue-from-loop", type=int, default=1, help="Resume from which loop (1 = from start)")

    # Testing
    parser.add_argument("--test-limit", type=int, default=0, help="If >0, only run the first N records of INPUT_FILE")

    return parser.parse_args()


def load_inputs(input_file: str, test_limit: int = 0) -> List[dict]:
    with open(input_file, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f if line.strip()]
    if test_limit and test_limit > 0:
        data = data[:test_limit]
    return data


def main():
    args = parse_args()

    if args.stream and OpenAI is None:
        raise SystemExit("你启用了 --stream，但环境缺少 openai SDK：请先 pip install openai")

    if not args.api_key:
        raise SystemExit("缺少 API Key。请使用 --api-key 或设置环境变量 API_KEY。")

    safe_mkdirs(args.need_dir, args.json_output_dir)

    all_inputs = load_inputs(args.input_file, args.test_limit)
    TOTAL = len(all_inputs)
    if TOTAL == 0:
        raise SystemExit("输入为空，退出。")

    print(f"当前数据量为 {TOTAL} 条（test-limit={args.test_limit}），准备并行处理。")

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

    final_list = [
        os.path.join(args.json_output_dir, str(i), "merged.jsonl")
        for i in range(1, loop_times)
    ]
    final_out = os.path.join(args.json_output_dir, "final_merged.jsonl")
    merge_jsonl_files(final_list, final_out)
    print(f"汇总完成：{final_out}")


if __name__ == "__main__":
    main()