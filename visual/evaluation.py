#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch evaluate image similarity from TWO folders (GT vs GEN) via LLM.

用法示例：
python image_pair_eval_from_dirs.py \
  --api-key "$API_KEY" \
  --model-name "gpt-5-2025-08-07" \
  --gt-dir /path/to/ground_truth_imgs \
  --gen-dir /path/to/ai_generated_imgs \
  --need-dir ./eval_work \
  --json-output-dir ./eval_out \
  --repeat-try --max-repeat-times 1 \
  --temperature 0 --top-p 0.95 --max-completion-tokens 4096

- Worker 级断点：每个 worker 会写 need-dir/{loop}/data_index_worker_{id}.txt，支持同一轮断点续跑。
- Loop 级断点：--continue-from-loop N 会优先读取 json-output-dir/{N-1}/remained.jsonl 作为输入继续；
  若 remained 不存在，则扫描 1..N-1 的 merged.jsonl 推导已完成 pair_id，从全量 pairs 里过滤出剩余继续跑。
"""

import os
import re
import json
import math
import time
import base64
import argparse
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from multiprocessing import Process
import requests
from PIL import Image

# ----------------------------
# Default scoring prompt（可用 --prompt 或 --prompt-file 覆盖）
# ----------------------------
DEFAULT_PROMPT = (
    """
You are a Web Visual Fidelity Evaluator.

Your task is to compare two full-length vertical webpage screenshots and assess how well an AI-generated webpage (Image B) matches the original webpage (Image A) in terms of visual appearance, page layout structure, and page scale consistency.

This is a relative consistency comparison task.
All judgments must be made strictly based on the comparison of Image B against Image A.

You only evaluate visual and layout fidelity.
Do not evaluate usability, readability quality, aesthetic preference, business logic, or any interactive behavior.

--------------------------------------------------
[Input]
- Image A: Original full-length webpage screenshot (reference page / Ground Truth)
  - Page height (pixels): __REF_PAGE_HEIGHT_PX__
- Image B: Webpage screenshot rendered from AI-generated code (prediction page)
  - Page height (pixels): __PRED_PAGE_HEIGHT_PX__

--------------------------------------------------
[General Evaluation Principles]
- All judgments must be strictly based on visually observable information in the screenshots
- All scores must reflect the degree of consistency between Image B and Image A, not the standalone quality of Image B
- Differences in textual content or the use of placeholder text are acceptable as long as the overall layout and structure are preserved
- Ignore hover, focus, animation, or other interactive states not visible in static screenshots
- Do not subjectively balance, normalize, or adjust scores; scoring must strictly follow the criteria

--------------------------------------------------
[Special Rules for Images and Icons — MUST FOLLOW]
- Image and icon assets from the original webpage were not provided to the model
- Do not evaluate the semantic content, design style, or visual details of images or icons
- Do not penalize differences in icon style or image content
- Only evaluate the structural role of images and icons, including:
  - Whether they appear in the correct locations
  - Whether placeholder size and aspect ratio are reasonable
  - Whether their layout relationship with surrounding text, cards, or sections matches the reference page
- If images or icons are missing, misplaced, or have severely incorrect size or aspect ratio, penalties should still apply

--------------------------------------------------
[Scoring Requirements]
You must assign an integer score from 0 to 10 (integers only, no decimals) for each of the following five dimensions.

Scoring must be:
- Strict
- Stable
- Reproducible

Each score must be accompanied by a clear, concrete, and verifiable rationale that directly justifies the assigned value. Vague explanations are not allowed.

--------------------------------------------------
Dimension 1: Page Scale and Scroll Consistency  
(page_scale_and_length, 0–10)

Evaluation criteria:
- Use the provided page heights as the primary quantitative reference to judge whether overall page height is similar
- Whether there is obvious truncation, repetition, missing content, or abnormal vertical stretching
- Whether the vertical ordering of major content blocks matches the reference page
- Whether large content blocks are missing or unnecessarily added, resulting in significant height deviation

Scoring reference:
10 = Page height and vertical structure almost perfectly match (height deviation ≤5%)
9  = Page height and content ordering are highly consistent, with only negligible proportional differences
8  = Overall page length matches the reference, with only minor local compression or stretching
7  = Overall length is similar, but multiple local proportions appear unnatural
6  = Page height broadly matches the reference, but some sections are clearly mis-scaled
5  = Main page framework matches the reference, but noticeable missing or extra content blocks exist
4  = Scroll length differs clearly, but overall page structure remains recognizable
3  = Multiple section ordering or height errors relative to the reference
2  = Severe page length mismatch; only a rough structural outline remains
1  = Long-page characteristics relative to the reference are largely lost
0  = Not meaningfully comparable as the same page

--------------------------------------------------
Dimension 2: Global Layout Structure Consistency  
(global_layout, 0–10)

Evaluation criteria:
- Whether single-column or multi-column layout structure matches the reference page
- Whether top navigation, sidebars, main content area, and footer exist and are placed reasonably
- Whether left-right and top-bottom spatial relationships are consistent with the reference page

Scoring reference:
10 = Global layout structure almost perfectly matches the reference page
9  = Layout matches with only pixel-level width differences
8  = Column structure matches with minor alignment deviations
7  = Layout is mostly correct with small positional offsets
6  = Core layout is preserved, but secondary regions deviate
5  = Layout intent is similar to the reference, but column or region logic is loose
4  = Clear layout errors relative to the reference (e.g., misplaced sidebar)
3  = Weak structural correspondence
2  = Layout structure severely deviates from the reference
1  = Layout is almost entirely different
0  = No comparable layout structure exists

--------------------------------------------------
Dimension 3: Section-Level Structure and Hierarchy  
(section_hierarchy, 0–10)

Evaluation criteria:
- Whether the number of sections and their grouping correspond to the reference page
- Whether hierarchical relationships (title → subtitle → list/card) are preserved
- Whether section boundaries, separators, and grouping logic match the reference page

Scoring reference:
10 = All sections and their hierarchical relationships closely match the reference page
9  = Nearly all sections are correct with very clear hierarchy
8  = Sections are complete with only minor hierarchy deviations
7  = Most sections are correct, with small merges or splits
6  = Major sections are present, but hierarchy is unstable
5  = Moderate section completeness; structure is partially blurred
4  = Multiple sections are missing or newly added relative to the reference
3  = Hierarchy is confused but still recognizable
2  = Only fragmentary section structure remains
1  = Section hierarchy is largely collapsed
0  = Section structure is unrecognizable

--------------------------------------------------
Dimension 4: Local Visual Styling Consistency  
(visual_styling, 0–10)

Evaluation criteria:
- Whether font hierarchy and relative font sizes match the reference page
- Whether spacing, alignment, padding, and margins match the reference page
- Whether visual elements such as cards, background blocks, dividers, colors, and shadows match the reference page

Scoring reference:
10 = Local visual styling matches the reference page at a high level across all aspects
9  = Visual styling is highly consistent, with only detail-level differences
8  = Overall visual styling matches the reference; differences do not affect stylistic alignment
7  = Visual styling is generally close, but spacing or alignment appears simplified or rigid
6  = Visual styling broadly follows the reference, but multiple styling details deviate
5  = Core visual styling elements are present, but consistency with the reference is noticeably reduced
4  = Obvious visual styling deviations relative to the reference page
3  = Large visual styling differences relative to the reference, though layout remains interpretable
2  = Severe visual styling mismatch relative to the reference page
1  = Minimal visual styling correspondence with the reference page
0  = Visual styling is entirely inconsistent with the reference page

--------------------------------------------------
Dimension 5: Information Density and Section Pacing Consistency  
(information_density, 0–10)

Evaluation criteria:
- Whether overall information density matches the reference page
- Whether the density and spacing of lists, cards, and paragraphs match the reference page
- Whether long-page section pacing and vertical rhythm match the reference page

Scoring reference:
10 = Information density and section pacing closely match the reference page
9  = Information density is highly consistent, with only very minor local differences
8  = Overall information density matches the reference; small differences do not affect pacing alignment
7  = Information density is generally similar, but section pacing is slightly altered
6  = Noticeable local information density differences relative to the reference
5  = Information density alignment is unstable, reducing overall pacing consistency
4  = Clear information density mismatch relative to the reference, disrupting pacing correspondence
3  = Information density differences fragment pacing correspondence
2  = Severe information density mismatch relative to the reference
1  = Information density and pacing correspondence with the reference are largely lost
0  = Information density and section pacing are entirely inconsistent with the reference page

--------------------------------------------------
[Diagnostic Requirements]
Identify up to five of the most critical sources of inconsistency, prioritizing:
- Page scale and scroll issues
- Layout or structural inconsistencies
- Missing, extra, or clearly misaligned sections

If important sections are missing or newly added, they must be explicitly listed.

--------------------------------------------------
[Output Requirements — MUST BE STRICTLY FOLLOWED]
You must output one and only one JSON object.
Do not include any additional explanations, comments, Markdown, or natural language text.

Output format:
{
  "dimension_scores": {
    "page_scale_and_length": {
      "score": 0,
      "rationale": "Concrete justification based on page height deviation, scroll length, and vertical structural alignment with the reference page"
    },
    "global_layout": {
      "score": 0,
      "rationale": "Concrete justification based on global layout structure and spatial correspondence with the reference page"
    },
    "section_hierarchy": {
      "score": 0,
      "rationale": "Concrete justification based on section count, hierarchy, and grouping consistency relative to the reference page"
    },
    "visual_styling": {
      "score": 0,
      "rationale": "Concrete justification based on local visual styling consistency relative to the reference page"
    },
    "information_density": {
      "score": 0,
      "rationale": "Concrete justification based on information density and section pacing consistency relative to the reference page"
    }
  },
  "major_mismatches": [
    "..."
  ],
  "missing_or_extra_sections": [
    "..."
  ],
  "brief_judgement": "One-sentence summary of overall visual fidelity of the generated page relative to the reference page"
}

    """
)

RATING_RE = re.compile(r"Rating:\s*\[\[(\d{1,3})\]\]", re.IGNORECASE)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}

# ----------------------------
# Utilities
# ----------------------------
def encode_image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def guess_mime_type(p: str) -> str:
    ext = Path(p).suffix.lower()
    if ext in [".jpg", ".jpeg"]:
        return "image/jpeg"
    if ext in [".webp"]:
        return "image/webp"
    if ext in [".bmp"]:
        return "image/bmp"
    if ext in [".gif"]:
        return "image/gif"
    return "image/png"

def do_one_request(payload: dict, api_base: str, api_key: str, timeout: int = 1200) -> Tuple[Optional[dict], str]:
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

def safe_mkdirs(*paths: str):
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)

def load_prompt(args: argparse.Namespace) -> str:
    if args.prompt:
        return args.prompt
    if args.prompt_file and os.path.exists(args.prompt_file):
        return Path(args.prompt_file).read_text(encoding="utf-8").strip()
    return DEFAULT_PROMPT

def normalize_key(p: Path) -> str:
    """
    归一化键：文件“主干名”小写 + 去掉常见后缀。
    例：`Chart_001_gt.png`、`chart_001-PRED.JPG` -> `chart_001`
    """
    s = p.stem.lower()
    for suf in [
        "_gt", "-gt", "_ref", "-ref", "_reference", "-reference",
        "_gen", "-gen", "_pred", "-pred", "_candidate", "-candidate"
    ]:
        if s.endswith(suf):
            s = s[: -len(suf)]
    s = s.replace(" ", "")
    return s

def scan_folder(root: Path) -> Dict[str, str]:
    mp: Dict[str, str] = {}
    for fp in root.rglob("*"):
        if fp.is_file() and fp.suffix.lower() in IMG_EXTS:
            key = normalize_key(fp)
            # 若冲突，保留较短相对路径的（更可能是去重后的主文件）
            if key not in mp:
                mp[key] = str(fp.resolve())
            else:
                if len(str(fp)) < len(mp[key]):
                    mp[key] = str(fp.resolve())
    return mp

def build_pairs_from_dirs(gt_dir: str, gen_dir: str) -> Tuple[List[dict], List[str], List[str]]:
    gt_map = scan_folder(Path(gt_dir))
    gen_map = scan_folder(Path(gen_dir))
    keys_inter = sorted(set(gt_map.keys()) & set(gen_map.keys()))
    inputs = [{"pair_id": k, "reference": gt_map[k], "candidate": gen_map[k]} for k in keys_inter]

    miss_gt = sorted(set(gen_map.keys()) - set(gt_map.keys()))
    miss_gen = sorted(set(gt_map.keys()) - set(gen_map.keys()))
    return inputs, miss_gt, miss_gen

def parse_llm_output(text: str) -> Tuple[str, Optional[int]]:
    if text is None:
        return "", None
    rating = None
    m = RATING_RE.search(text)
    if m:
        try:
            rating = int(m.group(1))
        except Exception:
            rating = None
    explanation = RATING_RE.sub("", text).strip()
    return explanation, rating

# ----------------------------
# Resume helpers (continue-from-loop)
# ----------------------------
def load_jsonl_as_list(path: str) -> List[dict]:
    """Load JSONL file into list[dict]."""
    rows: List[dict] = []
    if not path or (not os.path.exists(path)):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def collect_done_keys_from_merged(merged_paths: List[str]) -> set:
    """Collect pair_id from merged.jsonl files."""
    done = set()
    for mp in merged_paths:
        if not os.path.exists(mp):
            continue
        with open(mp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    pid = obj.get("pair_id")
                    if pid:
                        done.add(pid)
                except Exception:
                    continue
    return done

# ----------------------------
# Build payload
# ----------------------------
def build_payload(
    model: str,
    content: list,
    temperature: float,
    top_p: float,
    max_tokens: int,
    use_openai_max_completion_tokens: bool,
) -> dict:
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

def make_dual_image_content(prompt_text: str, ref_path: str, cand_path: str) -> list:
    ref_mime = guess_mime_type(ref_path)
    cand_mime = guess_mime_type(cand_path)
    ref_b64 = encode_image_to_base64(ref_path)
    cand_b64 = encode_image_to_base64(cand_path)
    return [
        {"type": "text", "text": prompt_text},
        {"type": "text", "text": "Reference image (ground truth):"},
        {"type": "image_url", "image_url": {"url": f"data:{ref_mime};base64,{ref_b64}"}},
        {"type": "text", "text": "Candidate image (AI generated):"},
        {"type": "image_url", "image_url": {"url": f"data:{cand_mime};base64,{cand_b64}"}},
    ]

# ----------------------------
# Core per-item request
# ----------------------------
def process_one(
    input_row: dict,
    worker_id: int,
    args: argparse.Namespace,
    output_file: str,
    index_file: str,
    error_idxs: List[int],
    idx: int,
    prompt_text: str,
):
    pair_id = input_row.get("pair_id", str(idx))
    ref_path = input_row["reference"]
    cand_path = input_row["candidate"]

    # print(ref_path)
    # print(cand_path)
    ref_img = Image.open(ref_path)
    _, ref_height = ref_img.size
    
    can_img = Image.open(cand_path)
    can_width, can_height = can_img.size

    if can_width!=1920:
        can_height = int(can_height*(1920/can_width))

    prompt_text = prompt_text.replace("__REF_PAGE_HEIGHT_PX__", str(ref_height))
    prompt_text = prompt_text.replace("__PRED_PAGE_HEIGHT_PX__", str(can_height))


    # print(prompt_text)

    # os._exit()

    if not (os.path.exists(ref_path) and os.path.exists(cand_path)):
        print(f"[Worker {worker_id}] 文件缺失：ref={ref_path} cand={cand_path}，加入重试 idx={idx}")
        if error_idxs is not None:
            error_idxs.append(idx)
        return

    content = make_dual_image_content(prompt_text, ref_path, cand_path)
    payload = build_payload(
        model=args.model_name,
        content=content,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_completion_tokens,
        use_openai_max_completion_tokens=args.use_openai_max_completion_tokens,
    )

    print(f"[Worker {worker_id}] pair_id={pair_id} 开始请求")
    response, status = do_one_request(payload, api_base=args.api_base, api_key=args.api_key, timeout=args.timeout)

    if status == "ok" and response:
        message_content = response.get("choices", [{}])[0].get("message", {}).get("content", "").strip("```json").strip("```")

        response_dir = os.path.join(args.json_output_dir, "responses")
        safe_mkdirs(response_dir)
        response_path = os.path.join(response_dir, f"{pair_id}.txt")
        Path(response_path).write_text(json.dumps(response, ensure_ascii=False), encoding="utf-8")

        try:
            ratings = json.loads(message_content)

            response_dir = os.path.join(args.json_output_dir, "jsons")
            safe_mkdirs(response_dir)
            response_path = os.path.join(response_dir, f"{pair_id}.json")
            with open(response_path, "w", encoding="utf-8") as f:
                json.dump(ratings, f, ensure_ascii=False, indent=4)

            result = dict(input_row)
            result.update({
                "eval_prompt": prompt_text,
                "llm_raw_output": (message_content or "").strip(),
                "rating": ratings,
                "model_name": args.model_name,
            })
        except Exception as e:
            print(e)

            response_dir = os.path.join(args.json_output_dir, "jsons")
            safe_mkdirs(response_dir)
            response_path = os.path.join(response_dir, f"{pair_id}.json")
            Path(response_path).write_text(message_content, encoding="utf-8")

            result = dict(input_row)
            result.update({
                "eval_prompt": prompt_text,
                "llm_raw_output": (message_content or "").strip(),
                "model_name": args.model_name,
            })

        with open(output_file, "a", encoding="utf-8") as fout:
            fout.write(json.dumps(result, ensure_ascii=False) + "\n")

        with open(index_file, "w", encoding="utf-8") as fidx:
            fidx.write(str(idx + 1))
    else:
        print(f"[Worker {worker_id}] 请求失败，加入重试 idx={idx}, reason={status}")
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
    prompt_text: str,
):
    index_file = f"{index_prefix}_{worker_id}.txt"
    output_file = f"{output_prefix}_{worker_id}.jsonl"

    # 断点续跑（worker 级）
    if os.path.exists(index_file):
        try:
            with open(index_file, "r", encoding="utf-8") as f:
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
            prompt_text,
        )

    if args.repeat_try:
        repeat_times = 0
        while repeat_times < args.max_repeat_times and error_idxs:
            print(f"[Worker {worker_id}] 重试第 {repeat_times+1} 轮，失败样本数={len(error_idxs)}")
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
                    prompt_text,
                )
            error_idxs = new_error_idxs
            repeat_times += 1

def run_multiprocess(
    inputs: List[dict],
    args: argparse.Namespace,
    need_dir_round: str,
    json_out_round: str,
    prompt_text: str,
):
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
                os.path.join(json_out_round, "eval_worker"),
                prompt_text,
            ),
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

def merge_res_to_json(folder_path: str, output_file: str):
    with open(output_file, "w", encoding="utf-8") as outfile:
        for filename in os.listdir(folder_path):
            if filename.endswith(".jsonl") and not filename.startswith("merged"):
                file_path = os.path.join(folder_path, filename)
                with open(file_path, "r", encoding="utf-8") as infile:
                    for line in infile:
                        if line.strip():
                            outfile.write(line)
    print(f"合并完成 -> {output_file}")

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
    print(f"总合并完成！共写入 {merged_count} 条记录 -> {output_file}")

# ----------------------------
# CLI & Main
# ----------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate similarity for image PAIRS sourced from two folders (GT vs GEN) via LLM."
    )
    # API & model
    parser.add_argument("--api-base", type=str, default="xxx", help="Gateway base URL")
    parser.add_argument("--api-key", type=str, default=os.environ.get("API_KEY", ""), help="API key (or set env API_KEY)")
    parser.add_argument("--model-name", type=str, default="gpt-5-2025-08-07")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-completion-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=int, default=1200, help="HTTP timeout seconds")
    parser.add_argument("--use_openai_max_completion_tokens", action="store_true",
                        help="If set, use 'max_completion_tokens' instead of 'max_tokens' in payload")

    # Prompt
    parser.add_argument("--prompt", type=str, default="", help="Override prompt by CLI string")
    parser.add_argument("--prompt-file", type=str, default="", help="Override prompt by file path")

    # Folders (核心输入)
    parser.add_argument("--gt-dir", type=str, required=True, help="Folder of ground-truth images")
    parser.add_argument("--gen-dir", type=str, required=True, help="Folder of AI-generated images")

    # Paths & IO
    parser.add_argument("--need-dir", type=str, required=True, help="Working dir for each loop round (e.g., ./eval_res/MODEL/ )")
    parser.add_argument("--json-output-dir", type=str, required=True, help="Output dir for merged/final JSONs")

    # Parallel & loop
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--repeat-try", action="store_true", help="Enable retry within worker loop")
    parser.add_argument("--max-repeat-times", type=int, default=1)
    parser.add_argument("--loop-until-ratio", type=float, default=0, help="Stop if remaining ratio < this value")
    parser.add_argument("--loop-max-times", type=int, default=1)
    parser.add_argument("--continue-from-loop", type=int, default=1, help="Resume from which loop (1 = from start)")

    # Testing
    parser.add_argument("--test-limit", type=int, default=0, help="If >0, only run the first N pairs")

    return parser.parse_args()

def main():
    args = parse_args()

    if not args.api_key:
        raise SystemExit("缺少 API Key。请使用 --api-key 或设置环境变量 API_KEY。")

    prompt_text = load_prompt(args)

    # 1) 从两个目录构建配对
    inputs, miss_gt, miss_gen = build_pairs_from_dirs(args.gt_dir, args.gen_dir)
    if args.test_limit and args.test_limit > 0:
        inputs = inputs[: args.test_limit]

    TOTAL = len(inputs)
    if TOTAL == 0:
        print("未在两个目录中发现可配对的图片，退出。")
        safe_mkdirs(args.need_dir)
        Path(os.path.join(args.need_dir, "missing_in_gt.txt")).write_text("\n".join(miss_gt), encoding="utf-8")
        Path(os.path.join(args.need_dir, "missing_in_gen.txt")).write_text("\n".join(miss_gen), encoding="utf-8")
        return

    print(f"共配对到 {TOTAL} 对图片。未在GT中的键数：{len(miss_gt)}；未在GEN中的键数：{len(miss_gen)}")
    safe_mkdirs(args.need_dir, args.json_output_dir)

    # 2) 循环（增强 continue-from-loop：从上一轮 remained 或历史 merged 推导）
    start_loop = args.continue_from_loop if args.continue_from_loop and args.continue_from_loop > 1 else 1
    loop_times = start_loop
    original_total = TOTAL

    cur_inputs = inputs

    if start_loop > 1:
        prev_loop = start_loop - 1

        # 优先：读取上一轮的 remained.jsonl
        prev_remained_path = os.path.join(args.json_output_dir, str(prev_loop), "remained.jsonl")
        prev_remained = load_jsonl_as_list(prev_remained_path)

        if prev_remained:
            cur_inputs = prev_remained
            print(f"[Resume] 从上一轮 remained 恢复：loop={start_loop}，输入数={len(cur_inputs)}，来源={prev_remained_path}")
        else:
            # 兜底：用 1..prev_loop 的 merged.jsonl 推导已完成 pair_id，然后从全量 inputs 里过滤
            merged_paths = [
                os.path.join(args.json_output_dir, str(i), "merged.jsonl")
                for i in range(1, prev_loop + 1)
            ]
            done_keys = collect_done_keys_from_merged(merged_paths)
            if done_keys:
                cur_inputs = [r for r in inputs if r.get("pair_id") not in done_keys]
                print(f"[Resume] 通过历史 merged 推导恢复：loop={start_loop}，已完成={len(done_keys)}，剩余输入数={len(cur_inputs)}")
            else:
                cur_inputs = inputs
                print(f"[Resume] 未找到上一轮 remained 或历史 merged，退化为全量输入，从 loop={start_loop} 开始写输出。")

    print(f"{len(cur_inputs)}")
    # os._exit()
    while loop_times <= args.loop_max_times:
        print(f"第 {loop_times} 次循环，模型：{args.model_name}")

        need_dir_round = os.path.join(args.need_dir, str(loop_times))
        json_out_round = os.path.join(args.json_output_dir, str(loop_times))
        safe_mkdirs(need_dir_round, json_out_round)

        cur_total = len(cur_inputs)
        if cur_total == 0:
            print("本轮没有可处理数据，结束。")
            break

        remain_ratio = cur_total / original_total
        print(f"当前剩余数据量 {cur_total}，剩余比例 {remain_ratio:.4f}")
        if remain_ratio < args.loop_until_ratio:
            print(f"剩余比例 {remain_ratio:.4f} < {args.loop_until_ratio}，停止循环。")
            break

        # 3) 并行评测
        run_multiprocess(cur_inputs, args, need_dir_round, json_out_round, prompt_text)

        # 4) 合并输出
        merged_path = os.path.join(json_out_round, "merged.jsonl")
        merge_res_to_json(json_out_round, merged_path)

        # 5) 基于 pair_id 去重，形成 remained
        done_keys = set()
        with open(merged_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    done_keys.add(obj.get("pair_id"))
                except Exception:
                    continue

        remained = [r for r in cur_inputs if r.get("pair_id") not in done_keys]
        Path(os.path.join(json_out_round, "remained.jsonl")).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in remained),
            encoding="utf-8"
        )

        loop_times += 1
        cur_inputs = remained

        if args.test_limit > 0:
            break

    # 6) 汇总所有轮次 merged.jsonl -> final_merged.jsonl（默认：汇总从第 1 轮到本次结束的所有轮）
    final_list = [
        os.path.join(args.json_output_dir, str(i), "merged.jsonl")
        for i in range(1, loop_times)
    ]
    final_out = os.path.join(args.json_output_dir, "final_merged.jsonl")
    merge_jsonl_files(final_list, final_out)
    print(f"汇总完成：{final_out}")

    # 额外输出未配对列表，便于检查
    Path(os.path.join(args.json_output_dir, "missing_in_gt.txt")).write_text("\n".join(miss_gt), encoding="utf-8")
    Path(os.path.join(args.json_output_dir, "missing_in_gen.txt")).write_text("\n".join(miss_gen), encoding="utf-8")

if __name__ == "__main__":
    main()
