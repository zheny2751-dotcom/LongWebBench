# -*- coding: utf-8 -*-
import requests
import base64
import time
import json
import subprocess
import psutil
import os
import hashlib
import sys
import random
from tqdm import tqdm
from multiprocessing import Process, Queue
import re
import openai
from openai import OpenAI
import shutil
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from queue import Empty as QueueEmpty
from dataclasses import dataclass
from typing import Tuple, Optional, List, Dict, Any

# =========================================================
# ===================== 配置对象 ===========================
# =========================================================
@dataclass(frozen=True)
class RunnerConfig:
    input_type: str                 # "agent"
    output_image_dir: str           # 截图保存路径
    input_dir: str                  # HTML 文件夹路径
    json_task_dir: str              # 存放 task txt/json 的文件夹路径
    model_name: str                 # 模型名称
    bug_dir: str                    # 错误日志路径
    webenv_path: str                # webenv.py 路径

    num_port: int = 20
    port_base: int = 8000
    api_base: str = ""
    api_key: str = ""
    default_timeout: int = 30
    model_timeout: int = 3000
    max_completion_tokens: int = 4096

# =========================================================
# ===================== 全局与工具 =========================
# =========================================================

SESSION = requests.Session()
SESSION.trust_env = False
client: Optional[OpenAI] = None

# 全局变量默认值
IMAGE_DIR: str = "./images"
BUG_DIR: str = "./buglogs"
WEBENV: str = "./webenv.py"
MODEL_NAME: str = "gpt-4o"
MODEL_MAX_TOKENS: int = 4000
MODEL_TIMEOUT: int = 600

def load_config_or_exit() -> Tuple[RunnerConfig, Any]:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="path to config.json")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"[ERROR] config not found: {args.config}")
        sys.exit(1)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    return RunnerConfig(
        input_type=str(cfg.get("input_type", "agent")),
        output_image_dir=cfg["output_image_dir"],
        input_dir=cfg["input_dir"],
        json_task_dir=cfg["json_task_dir"], 
        model_name=cfg["model_name"],
        bug_dir=cfg["bug_dir"],
        webenv_path=cfg["webenv_path"],
        num_port=int(cfg.get("num_port", 1)),
        port_base=int(cfg.get("port_base", 8000)),
        api_base=cfg.get("api_base", ""),
        api_key=cfg.get("api_key", ""),
    ), args

def _bind_config_aliases(CONFIG: RunnerConfig, CLIENT: OpenAI):
    globals()["client"] = CLIENT
    openai.api_base = CONFIG.api_base
    openai.api_key = CONFIG.api_key
    
    globals()["IMAGE_DIR"] = CONFIG.output_image_dir
    globals()["BUG_DIR"] = CONFIG.bug_dir
    globals()["WEBENV"] = CONFIG.webenv_path
    globals()["MODEL_NAME"] = CONFIG.model_name
    globals()["MODEL_MAX_TOKENS"] = CONFIG.max_completion_tokens
    globals()["MODEL_TIMEOUT"] = CONFIG.model_timeout

# --- HTTP / LLM 基础工具 ---

def http_get(url, timeout=None, **kw):
    return SESSION.get(url, timeout=timeout or 30, **kw)

def http_post(url, timeout=None, **kw):
    return SESSION.post(url, timeout=timeout or 30, **kw)

def safe_llm_call(messages, max_tokens=None, timeout=None, max_retries=3):
    """
    执行LLM调用，包含超时控制和自动重试机制。
    如果返回内容为空、发生超时或抛出异常，会自动重试。
    """
    if max_tokens is None: max_tokens = MODEL_MAX_TOKENS
    if timeout is None: timeout = MODEL_TIMEOUT
    print(f"[LLM CALL] Messages Len: {len(messages)}, Max Tokens: {max_tokens}, Timeout: {timeout}s")
    def _call():
        return client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            max_completion_tokens=max_tokens,
        )

    for attempt in range(max_retries + 1):
        try:
            # 使用线程池来强制执行超时控制
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(_call)
                # 等待结果，如果超时会抛出 FuturesTimeout
                resp = fut.result(timeout=timeout)
                
                content = (resp.choices[0].message.content or "").strip()
                
                # 如果内容有效，直接返回
                if content:
                    return content
                else:
                    # 虽然调用成功但返回内容为空，视为失败，触发重试
                    print(f"[WARN] LLM returned empty content. Retrying ({attempt + 1}/{max_retries})...")

        except FuturesTimeout:
            print(f"[WARN] LLM Timeout ({timeout}s). Retrying ({attempt + 1}/{max_retries})...")
        except Exception as e:
            # 捕获 API 报错或其他异常
            print(f"[WARN] LLM Error: {e}. Retrying ({attempt + 1}/{max_retries})...")

        # 如果不是最后一次尝试，稍微等待一下（指数避退或固定等待，这里用简单固定等待）
        if attempt < max_retries:
            time.sleep(2)

    # 所有重试都失败，返回空字符串
    print(f"[ERROR] LLM failed after {max_retries} retries.")
    return ""

def kill_process_on_port(port):
    for proc in psutil.process_iter(['pid', 'name']):
        try:
            for conn in proc.connections(kind='inet'):
                if conn.laddr.port == port:
                    proc.kill()
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue

def wait_server_up(url, timeout=40):
    start = time.time()
    while time.time() - start < timeout:
        try:
            if http_get(url, timeout=1).status_code == 200:
                return True
        except:
            time.sleep(0.5)
    raise TimeoutError("Server not up")

def get_current_img_b64(port):
    return http_get(f"http://localhost:{port}/observe_sized").json()["image_b64"]

def save_image(img_b64, path):
    if img_b64:
        with open(path, "wb") as f:
            f.write(base64.b64decode(img_b64))

# --- 核心解析工具 ---

def clean_text(text):
    return ''.join(c if c.isalnum() or c in ('-_') else '_' for c in text.strip())

def parse_action_cmd(text):
    boxes = re.findall(r'\\boxed\{([^}]*)\}', text or "")
    if not boxes:
        boxes = [text]
    
    actions = []
    for box in boxes:
        # --- [新增] 解析 scroll 指令 ---
        # 匹配格式: scroll[123]
        m_scroll = re.search(r'scroll\[(\d+)\]', box)
        if m_scroll:
            actions.append({"action": "scroll", "id": m_scroll.group(1)})
            continue

        m_click = re.search(r'click\[(\d+)\]', box)
        if m_click:
            actions.append({"action": "click", "id": m_click.group(1)})
            continue
            
        m_type = re.search(r'(?:enter|type|input)\[(\d+)\]\[(.*?)\]', box)
        if m_type:
            actions.append({"action": "input", "id": m_type.group(1), "input_val": m_type.group(2)})
            continue
        
        m_sel = re.search(r'select\[(\d+)\]\[(.*?)\]', box)
        if m_sel:
            actions.append({"action": "select", "id": m_sel.group(1), "value": m_sel.group(2)})
            continue

    return actions

def check_yes_no(text):
    text = text.lower()
    if "\\boxed{成功}" in text or "\\boxed{success}" in text or "\\boxed{yes}" in text:
        return True
    if "\\boxed{失败}" in text or "\\boxed{fail}" in text or "\\boxed{no}" in text:
        return False
    if "成功" in text or "success" in text: return True
    return False

# =========================================================
# ===================== 业务逻辑 ===========================
# =========================================================
import json

def load_task_data(json_path: str):
    """
    读取 txt(json内容) 并过滤出需要的 Steps。
    特殊处理：将 compare 类型的 target_description 拼接到下一个有效 action 的 description 中。
    """
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f) 
    except Exception as e:
        print(f"[ERROR] JSON load failed {json_path}: {e}")
        return []

    raw_tasks = data.get("tasks", [])
    valid_tasks = []
    
    target_actions = {"click", "type", "select", "scroll"} 

    for t in raw_tasks:
        filtered_steps = []
        # 定义缓冲区，用于存储连续的 compare 描述
        compare_buffer = [] 

        for s in t.get("steps", []):
            act = s.get("action", "").lower()
            # 获取描述，防止为 None
            raw_desc = s.get("target_description") or "" 

            if act == "compare":
                # 如果是 compare，存入缓冲区，跳过当前 step 的生成
                if raw_desc:
                    compare_buffer.append(raw_desc)
            
            elif act in target_actions:
                # 如果是目标动作，准备生成 step
                final_desc = raw_desc
                
                # 检查是否有之前累积的 compare 描述
                if compare_buffer:
                    # 将所有 compare 描述用空格连接，拼接到当前描述前面
                    # 格式示例: "Compare Price A Compare Price B Click Buy Button"
                    combined_compare_text = " ".join(compare_buffer)
                    final_desc = f"{combined_compare_text} {raw_desc}"
                    
                    # !!! 重要：拼接完成后清空缓冲区，以免影响后续步骤 !!!
                    compare_buffer = [] 

                filtered_steps.append({
                    "action": act,
                    "target_description": final_desc.strip(), # 去除首尾可能的空格
                    "value": s.get("value", "")
                })
        
        if filtered_steps:
            valid_tasks.append({
                "task_id": t.get("task_id", "unknown"),
                "task_name": t.get("task_name", ""),
                "steps": filtered_steps
            })
            
    return valid_tasks


def agent_predict_action(step_info: dict, domtree: str, img_b64: str) -> Tuple[List[dict], str]:
    """第一步：Agent 决定操作"""
    action_type = step_info['action']
    desc = step_info['target_description']
    val = step_info.get('value', '')
    
    prompt = f"""
你是一个GUI测试Agent，你的目标是检查一个网页是否可执行某个操作序列。当前任务是执行一个特定的操作序列，其中可能包含一个或多个操作步骤。
【目标步骤】
类型: {action_type}
描述: {desc}
{f"输入值/选项: {val}" if val else ""}

请注意！如果描述要求进行完整的登入或注册操作，而并没有给出默认用户名及密码，请使用
{{
    "username": "test_user_001",
    "email": "test_user_001@example.com",
    "password": "P@ssw0rd!001"
}}

请仔细观察截图和DOM Tree，找到对应元素的 numeric ID。
有很多描述的操作在DOM Tree中并不明显, 你需要结合截图信息进行判断。但如果很明确地认为描述中的元素在页面上并不存在，请直接输出 \\boxed{{FAIL}} 并说明原因。并不需要一定执行什么操作。
输出格式：请务必使用 latex 的 \\boxed{{}} 包裹指令。
- 点击: \\boxed{{click[id]}}
- 输入: \\boxed{{enter[id][{val if val else '内容'}]}}
- 选择: \\boxed{{select[id][{val if val else '选项'}]}}
- 滚动: \\boxed{{scroll[id]}} (注： 将页面滚动到对应元素位置)
如需执行多个指令，请依次输出多个 \\boxed{{}}。

如果找不到元素或无法操作，请输出 \\boxed{{FAIL}} 并说明原因。

DOM信息:
{domtree}
"""
    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}}
        ]}
    ]
    
    resp_text = safe_llm_call(messages, max_tokens=3000)
    
    if "FAIL" in resp_text:
        return [], resp_text
        
    actions = parse_action_cmd(resp_text)
    return actions, resp_text

def agent_verify_action(step_info: dict, before_img: str, after_img: str, before_dom: str, after_dom: str) -> Tuple[bool, str]:
    """第二步：Agent 验证操作结果"""
    desc = step_info['target_description']
    
#     prompt = f"""
# 你是一个验证Agent。我刚刚尝试执行了一个操作序列，请你判断页面是否发生了预期的变化。

# 【尝试执行的操作】
# 描述: {desc}
# 类型: {step_info['action']}
# 值: {step_info.get('value', 'N/A')}

# 请对比操作前后的截图。
# 如果操作成功（例如：输入框有了文字、页面跳转了、下拉框变了、或者出现了新元素），请输出 \\boxed{{成功}}。
# 如果没有任何变化或者变化不符合描述，请输出 \\boxed{{失败}}。例如，描述中说点击右侧按钮，但实际上点击了左侧按钮，或者页面没有任何反应。

# 简要说明理由。
# """

    prompt = f"""
你是一个验证Agent。我刚刚尝试执行了一个操作序列，请你判断页面是否发生了预期的变化。

【尝试执行的操作】
描述: {desc}
类型: {step_info['action']}
值: {step_info.get('value', 'N/A')}

请对比操作前后的截图。
如果操作成功（例如：输入框有了文字、页面跳转了、下拉框变了、或者出现了新元素），请输出 \\boxed{{成功}}。
如果没有任何变化或者变化不符合描述，请输出 \\boxed{{失败}}。例如，描述中说点击右侧按钮，但实际上点击了左侧按钮，或者页面没有任何反应。

请特别注意！！！如果操作类型为“scroll”，即使页面没有任何变化，也需要请仔细阅读操作描述并观察页面是否滚动到了要求的位置。因为可能出现要求滚动位置为原位导致页面无变化的情况，这种时候要判断操作成功。
简要说明理由。
"""
    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "text", "text": "【操作前截图】:"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{before_img}"}},
            {"type": "text", "text": "【操作后截图】:"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{after_img}"}}
        ]}
    ]
    
    resp_text = safe_llm_call(messages, max_tokens=3000)
    is_success = check_yes_no(resp_text)
    return is_success, resp_text

def execute_action_on_env(port, actions):
    """在 webenv 中执行动作"""
    if not actions: return False
    
    try:
        # 获取 id2xpath 是必须的，因为 scroll 接口也需要它
        dt_info = http_get(f"http://localhost:{port}/dom_tree_with_id").json()
        id2xpath = dt_info["id2xpath"]
    except Exception as e:
        print(f"[EXEC PREPARE ERROR] {e}")
        return False

    for act in actions:
        try:
            aid = act['id']
            
            # --- [新增] 执行 scroll 动作 ---
            if act['action'] == 'scroll':
                print(f"Executing Scroll -> ID: {aid}")
                http_post(f"http://localhost:{port}/scroll", json={"id": aid, "id2xpath": id2xpath})
                
            elif act['action'] == 'click':
                http_post(f"http://localhost:{port}/click", json={"id": aid, "id2xpath": id2xpath})
            elif act['action'] == 'input':
                http_post(f"http://localhost:{port}/enter", json={"id": aid, "text": act['input_val'], "id2xpath": id2xpath})
            elif act['action'] == 'select':
                http_post(f"http://localhost:{port}/select", json={"id": aid, "value": act['value'], "id2xpath": id2xpath})
            
            time.sleep(1) # 等待页面响应（滚动或点击后可能需要加载）
        except Exception as e:
            print(f"[EXEC ERROR] {e}")
            return False
    return True

def process_single_html(html_file, json_file, port, output_dir):
    """处理单个 HTML 文件的所有 Tasks"""
    html_name = os.path.splitext(os.path.basename(html_file))[0]
    tasks = load_task_data(json_file)
    
    if not tasks:
        print(f"[SKIP] {html_name} 无有效 tasks (file: {json_file})")
        return None

    kill_process_on_port(port)
    p = subprocess.Popen(
            [sys.executable, WEBENV, html_file, '--port', str(port)]
        )
    
    html_result = {
        "html_id": html_name,
        "tasks_results": []
    }

    try:
        wait_server_up(f"http://localhost:{port}/dom_tree_with_id")
        
        # 保存目录: output_dir/html_name/
        save_base = os.path.join(output_dir, html_name)
        os.makedirs(save_base, exist_ok=True)

        for task in tasks:
            print(f"[{html_name}] Running Task {task['task_id']}")
            
            http_post(f"http://localhost:{port}/reset")
            time.sleep(1)
            
            task_log = {
                "task_id": task['task_id'],
                "steps_log": []
            }

            task_idx = task["task_id"]
            # 2. 串行执行 Steps
            for step_idx, step in enumerate(task['steps']):

                step_name = f"T{task_idx}_S{step_idx}_{step['action']}"
                
                state_before = http_get(f"http://localhost:{port}/dom_tree_with_id").json()
                dom_before = str(state_before['domtree'])
                img_before = get_current_img_b64(port)
                
                # A. Predict
                actions, raw_pred = agent_predict_action(step, str(dom_before), img_before)
                
                # [修改点] 将 dom_before 存入 record
                step_record = {
                    "step_index": step_idx,
                    "step_type": step['action'], 
                    "step_desc": step['target_description'],
                    "dom_before": dom_before,  # <--- 存入操作前的 DOM
                    "dom_after": None,         # <--- 预留操作后的 DOM
                    "prediction_raw": raw_pred,
                    "actions_parsed": actions,
                    "execution_success": False,
                    "verification_raw": None,
                    "verified_success": False
                }
                
                if not actions:
                    print(f"  -> Step {step_idx} Action Gen Failed")

                # B. Execute
                exec_ok = execute_action_on_env(port, actions)
                step_record["execution_success"] = exec_ok
                
                if not exec_ok:
                    print(f"  -> Step {step_idx} Execution Failed")

                state_after = http_get(f"http://localhost:{port}/dom_tree_with_id").json()
                dom_after = str(state_after['domtree'])
                img_after = get_current_img_b64(port)

                # [修改点] 将 dom_after 存入 record
                step_record["dom_after"] = dom_after

                save_image(img_before, os.path.join(save_base, f"{step_name}_before.png"))
                save_image(img_after, os.path.join(save_base, f"{step_name}_after.png"))

                # C. Verify
                if actions and exec_ok:
                    is_success, raw_verify = agent_verify_action(step, img_before, img_after, str(dom_before), str(dom_after))
                    step_record["verified_success"] = is_success
                    step_record["verification_raw"] = raw_verify
                else:   
                    is_success = False
                    step_record["verified_success"] = False
                    step_record["verification_raw"] = "Skipped due to previous failure."
                
                print(f"  -> Step {step_idx} Verify: {is_success}")
                task_log["steps_log"].append(step_record)
                
                # if not is_success:
                #     break

            html_result["tasks_results"].append(task_log)

        # 写入结果
        json_save_path = os.path.join(save_base, "result.json")
        with open(json_save_path, "w", encoding="utf-8") as f:
            json.dump(html_result, f, ensure_ascii=False, indent=2)
        print(f"[SAVED] Result for {html_name} saved to {json_save_path}")

    except Exception as e:
        print(f"[ERROR] {html_name} crashed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        p.terminate()
        kill_process_on_port(port)
        
    return html_result

def worker(html_files, port, config: RunnerConfig, progress_q):
    # 初始化
    global client
    client = OpenAI(api_key=config.api_key, base_url=config.api_base)
    _bind_config_aliases(config, client)
    
    for html_path in html_files:
        html_name = os.path.splitext(os.path.basename(html_path))[0]
        json_path = os.path.join(config.json_task_dir, f"{html_name}.txt")
        
        if not os.path.exists(json_path):
            print(f"[WARN] No Task File found for {html_name} (checked: {json_path})")
            progress_q.put(1)
            continue
            
        process_single_html(html_path, json_path, port, config.output_image_dir)
        progress_q.put(1)

# =========================================================
# ===================== Main ==============================
# =========================================================

def chunkify(lst, n):
    if n <= 0: return [lst]
    return [lst[i::n] for i in range(n)]

if __name__ == "__main__":
    conf, args = load_config_or_exit()
    
    if not os.path.exists(conf.input_dir):
        print("Input Dir not found")
        sys.exit(1)
        
    all_htmls = [os.path.join(conf.input_dir, f) for f in os.listdir(conf.input_dir) if f.endswith(".html")]
    
    chunks = chunkify(all_htmls, conf.num_port)
    ports = [conf.port_base + i for i in range(conf.num_port)]
    
    queue = Queue()
    procs = []
    
    print(f"Starting {len(all_htmls)} HTMLs on {conf.num_port} processes...")
    
    for chunk, port in zip(chunks, ports):
        p = Process(target=worker, args=(chunk, port, conf, queue))
        p.start()
        procs.append(p)
        time.sleep(3)
        
    pbar = tqdm(total=len(all_htmls))
    completed = 0
    while completed < len(all_htmls):
        try:
            queue.get(timeout=5)
            completed += 1
            pbar.update(1)
        except QueueEmpty:
            if not any(p.is_alive() for p in procs):
                break
                
    for p in procs:
        p.join()
        
    print("Done. Check individual result.json files in output dir.")